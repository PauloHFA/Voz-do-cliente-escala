"""Módulo LGPD: detecção e anonimização de PII em textos PT-BR antes de LLM e publicação."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import polars as pl


class UnredactedPIIError(RuntimeError):
    """Bloqueia envio a LLM quando PII bruto ainda está presente no texto."""


@dataclass
class ScrubResult:
    text_clean: str
    redacted_count: int
    entities: list[str] = field(default_factory=list)


# Padrões brasileiros de PII compilados (com fronteiras de palavra para evitar falsos positivos)
_CPF_RE = re.compile(r"\b\d{3}\.\d{3}\.\d{3}-\d{2}\b|\b(?i:cpf\s*[:#-]?\s*)\d{11}\b")
_CNPJ_RE = re.compile(r"\b\d{2}\.\d{3}\.\d{3}/\d{4}-\d{2}\b")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
# Telefone BR: exige DDD (+55 / (11) / 11 ) ou hífen explícito (98765-4321) para não confundir datas/IDs
_PHONE_RE = re.compile(
    r"(?:"
    r"(?:\+55\s*)?(?:\(\d{2}\)\s*|\b\d{2}\s+)(?:9\d{4}|\d{4})[-\s]?\d{4}\b"
    r"|"
    r"\b(?:9\d{4}|\d{4})-\d{4}\b"
    r")"
)
_CEP_RE = re.compile(r"\b(?i:cep\s*[:#-]?\s*)?\d{5}-\d{3}\b|\b(?i:cep\s*[:#-]?\s*)\d{8}\b")
# Endereço: prioriza logradouro + número ou nomes capitalizados, sem engolir o restante da frase
_ADDRESS_RE = re.compile(
    r"(?:"
    r"\b(?i:Rua|R\.|Avenida|Av\.|Alameda|Travessa|Estrada|Rodovia)\s+"
    r"[A-Za-zÀ-ÿ0-9.'-]+(?:\s+[A-Za-zÀ-ÿ0-9.'-]+){0,4},\s*(?i:n[º°o.]?\s*)?\d{1,5}\b"
    r"|"
    r"\b(?i:Rua|Avenida|Av\.|Alameda|Travessa|Rodovia)\s+"
    r"[A-ZÀ-Ý][A-Za-zÀ-ÿ.'-]+(?:\s+(?:de|da|do|dos|das|e|[A-ZÀ-Ý][A-Za-zÀ-ÿ.'-]+)){0,4}\b"
    r")"
)
_ORDER_RE = re.compile(
    r"\b(?:pedido|protocolo|chamado)\s*(?:n[º°o.]?|#|:)?\s*\d{5,14}\b",
    flags=re.IGNORECASE,
)
_NAME_TRIGGER_RE = re.compile(
    r"(\b(?i:meu nome [eé]|me chamo|sou o|sou a|fale com|falar com|att\.?,?|atenciosamente,?|assinado:?)\s+)"
    r"([A-ZÀ-Ý][a-zà-ý]+(?:\s+(?:de|da|do|dos|das|e|[A-ZÀ-Ý][a-zà-ý]+)){1,4})"
)


class PIIScrubber:
    """Removedor de dados pessoais (LGPD) com suporte opcional ao Microsoft Presidio."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = config or {}
        self._presidio_analyzer = None
        if self.config.get("enable_presidio", False):
            self._try_init_presidio()

    def _try_init_presidio(self) -> None:
        try:
            from presidio_analyzer import AnalyzerEngine  # type: ignore[import-not-found]
            from presidio_analyzer.nlp_engine import NlpEngineProvider  # type: ignore[import-not-found]

            provider = NlpEngineProvider(
                nlp_configuration={
                    "nlp_engine_name": "spacy",
                    "models": [{"lang_code": "pt", "model_name": "pt_core_news_md"}],
                }
            )
            self._presidio_analyzer = AnalyzerEngine(
                nlp_engine=provider.create_engine(),
                supported_languages=["pt"],
            )
        except Exception:
            self._presidio_analyzer = None

    def scrub_text(self, text: str | None) -> ScrubResult:
        if not text:
            return ScrubResult(text_clean="", redacted_count=0, entities=[])

        cleaned = str(text)
        entities: list[str] = []

        def _apply(pattern: re.Pattern[str], token: str, label: str) -> None:
            nonlocal cleaned
            matches = list(pattern.finditer(cleaned))
            if matches:
                entities.extend([label] * len(matches))
                cleaned = pattern.sub(token, cleaned)

        if self.config.get("redact_emails", True):
            _apply(_EMAIL_RE, "[EMAIL]", "EMAIL")
        if self.config.get("redact_cpf_cnpj", True):
            _apply(_CPF_RE, "[CPF]", "CPF")
            _apply(_CNPJ_RE, "[CNPJ]", "CNPJ")
        if self.config.get("redact_cep_addresses", True):
            _apply(_CEP_RE, "[CEP]", "CEP")
            _apply(_ADDRESS_RE, "[ENDERECO]", "ENDERECO")
        if self.config.get("redact_order_ids", True):
            _apply(_ORDER_RE, "[PEDIDO]", "PEDIDO")
        if self.config.get("redact_phones", True):
            _apply(_PHONE_RE, "[TELEFONE]", "TELEFONE")
        if self.config.get("redact_names", True):
            name_matches = list(_NAME_TRIGGER_RE.finditer(cleaned))
            if name_matches:
                entities.extend(["PESSOA"] * len(name_matches))
                cleaned = _NAME_TRIGGER_RE.sub(r"\1[PESSOA]", cleaned)

        # Camada opcional Presidio NER (quando instalado e ativado)
        if self._presidio_analyzer is not None:
            try:
                results = self._presidio_analyzer.analyze(
                    text=cleaned,
                    entities=["PERSON", "PHONE_NUMBER", "EMAIL_ADDRESS"],
                    language="pt",
                )
                for res in sorted(results, key=lambda r: r.start, reverse=True):
                    span = cleaned[res.start : res.end]
                    if not (span.startswith("[") and span.endswith("]")):
                        cleaned = cleaned[: res.start] + f"[{res.entity_type}]" + cleaned[res.end :]
                        entities.append(res.entity_type)
            except Exception:
                pass

        return ScrubResult(
            text_clean=cleaned.strip(),
            redacted_count=len(entities),
            entities=sorted(set(entities)),
        )

    def has_unredacted_pii(self, text: str) -> list[str]:
        """Verifica se ainda há padrões de PII brasileiro sem máscara antes do envio ao LLM."""
        found: list[str] = []
        if _CPF_RE.search(text):
            found.append("CPF")
        if _CNPJ_RE.search(text):
            found.append("CNPJ")
        if _EMAIL_RE.search(text):
            found.append("EMAIL")
        if _PHONE_RE.search(text):
            found.append("TELEFONE")
        if _CEP_RE.search(text):
            found.append("CEP")
        if _ADDRESS_RE.search(text):
            found.append("ENDERECO")
        if _NAME_TRIGGER_RE.search(text):
            found.append("PESSOA")
        return found

    def assert_safe_for_llm(self, text: str) -> None:
        leaked = self.has_unredacted_pii(text)
        if leaked:
            raise UnredactedPIIError(
                f"Envio bloqueado pela política LGPD: PII não anonimizado detectado ({', '.join(leaked)})."
            )

    def scrub_dataframe(self, df: pl.DataFrame, text_col: str = "text_raw") -> pl.DataFrame:
        """Aplica anonimização LGPD em lote gerando `text_clean` e contadores de redação."""
        texts = df[text_col].to_list()
        cleaned_list: list[str] = []
        counts: list[int] = []
        entity_tags: list[str] = []

        for t in texts:
            res = self.scrub_text(t)
            cleaned_list.append(res.text_clean)
            counts.append(res.redacted_count)
            entity_tags.append(",".join(res.entities))

        return df.with_columns(
            pl.Series("text_clean", cleaned_list, dtype=pl.Utf8),
            pl.Series("pii_redacted_count", counts, dtype=pl.Int64),
            pl.Series("pii_entities", entity_tags, dtype=pl.Utf8),
        )
