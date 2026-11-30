"""Classificador híbrido de Aspecto e Sentimento (ABSA) com roteamento de baixa confiança."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

import numpy as np
import polars as pl
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from voc.config import load_taxonomy
from voc.privacy.signals import compute_signal_divergence
from voc.utils.llm import LLMClient


def _normalize(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text.lower())
    clean = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", clean).strip()


class HybridABSAClassifier:
    """Classifica aspecto e sentimento em lote usando modelo leve + fallback LLM seletivo.

    Opcionalmente pode ser ajustado (`fit`) com um conjunto de ouro rotulado (TF-IDF + LogisticRegression),
    combinando o sinal supervisionado com o léxico PT-BR e detecção de sarcasmo.
    """

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        taxonomy: dict[str, Any] | None = None,
        llm_client: LLMClient | None = None,
    ) -> None:
        self.config = config or {}
        self.taxonomy = taxonomy or load_taxonomy()
        self.llm = llm_client or LLMClient()

        self.confidence_threshold = float(self.config.get("confidence_threshold", 0.72))
        self.max_llm_fallback_ratio = float(self.config.get("max_llm_fallback_ratio", 0.25))
        self.sarcasm_routes_to_llm = bool(self.config.get("sarcasm_routes_to_llm", True))
        self.backend = str(self.config.get("backend", "hybrid")).lower()

        # Pré-normaliza e compila regex com fronteira de palavra (\b) para evitar falsos positivos de substring
        self._aspect_patterns: dict[str, list[re.Pattern[str]]] = {}
        for aspect, cfg in self.taxonomy.get("aspects", {}).items():
            unique_terms = sorted({_normalize(k) for k in cfg.get("keywords", []) if _normalize(k)})
            self._aspect_patterns[aspect] = [
                re.compile(rf"\b{re.escape(term)}\b") for term in unique_terms
            ]

        lex = self.taxonomy.get("sentiment_lexicon", {})
        self._pos_patterns = [
            re.compile(rf"\b{re.escape(w)}\b")
            for w in sorted({_normalize(w) for w in lex.get("positive", []) if _normalize(w)})
        ]
        self._neg_patterns = [
            re.compile(rf"\b{re.escape(w)}\b")
            for w in sorted({_normalize(w) for w in lex.get("negative", []) if _normalize(w)})
        ]
        self._sarcasm_patterns = [
            re.compile(rf"\b{re.escape(w)}\b")
            for w in sorted({_normalize(w) for w in lex.get("sarcasm_markers", []) if _normalize(w)})
        ]
        self._praise_irony_re = re.compile(r"\b(?:parabens|otimo|excelente)\b")
        self._bad_irony_re = re.compile(r"\b(?:lixo|enrolacao|demorou|seculo|atraso|nunca)\b")

        # Modelos supervisionados opcionais (treinados via .fit() no conjunto de ouro)
        self._vectorizer: TfidfVectorizer | None = None
        self._aspect_clf: LogisticRegression | None = None
        self._sentiment_clf: LogisticRegression | None = None

    @property
    def is_fitted(self) -> bool:
        return (
            self._vectorizer is not None
            and self._aspect_clf is not None
            and self._sentiment_clf is not None
        )

    def fit(self, texts: list[str], aspects: list[str], sentiments: list[str]) -> HybridABSAClassifier:
        """Ajusta classificadores leves (TF-IDF + Regressão Logística) em dados rotulados."""
        norm_texts = [_normalize(t) for t in texts]
        self._vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=6000, min_df=2)
        X = self._vectorizer.fit_transform(norm_texts)

        self._aspect_clf = LogisticRegression(max_iter=1000, class_weight="balanced")
        self._aspect_clf.fit(X, aspects)

        self._sentiment_clf = LogisticRegression(max_iter=1000, class_weight="balanced")
        self._sentiment_clf.fit(X, sentiments)
        return self

    def detect_sarcasm_or_slang(self, norm_text: str) -> bool:
        if any(pat.search(norm_text) for pat in self._sarcasm_patterns):
            return True
        # Padrão comum em PT-BR: elogio + expressão de atraso longo ou ironia
        if self._praise_irony_re.search(norm_text) and self._bad_irony_re.search(norm_text):
            return True
        return False

    def _predict_lexicon_single(self, text: str) -> tuple[str, str, float, bool]:
        norm = _normalize(text)
        if not norm:
            return "outros", "neutro", 0.50, False

        is_sarcasm = self.detect_sarcasm_or_slang(norm)

        # Pontuação de aspectos por correspondência exata de termo (\b...\b)
        aspect_scores: dict[str, int] = {}
        for aspect, patterns in self._aspect_patterns.items():
            if not patterns:
                continue
            hits = sum(1 for pat in patterns if pat.search(norm))
            if hits > 0:
                aspect_scores[aspect] = hits

        if aspect_scores:
            ordered = sorted(aspect_scores.items(), key=lambda x: x[1], reverse=True)
            best_aspect, top_hits = ordered[0]
            second_hits = ordered[1][1] if len(ordered) > 1 else 0
            aspect_conf = 0.85 if (top_hits >= 2 and top_hits > second_hits) else (
                0.76 if top_hits > second_hits else 0.58
            )
        else:
            best_aspect = "outros"
            aspect_conf = 0.48

        # Pontuação de sentimento textual (totalmente independente da nota numérica!)
        pos_hits = sum(1 for pat in self._pos_patterns if pat.search(norm))
        neg_hits = sum(1 for pat in self._neg_patterns if pat.search(norm))

        # Inversão de negação simples ("não recomendo", "não gostei", "não funciona")
        if re.search(r"\bnao\s+(gostei|recomendo|funciona|chegou|recebi|vale|atende)", norm):
            neg_hits += 2
            pos_hits = max(0, pos_hits - 1)

        if is_sarcasm:
            sentiment = "negativo"
            sent_conf = 0.52  # baixa confiança proposital para rotear ao LLM quando ativo
        elif neg_hits > pos_hits:
            sentiment = "negativo"
            sent_conf = 0.88 if (neg_hits - pos_hits) >= 2 else 0.78
        elif pos_hits > neg_hits:
            sentiment = "positivo"
            sent_conf = 0.88 if (pos_hits - neg_hits) >= 2 else 0.78
        elif pos_hits == 0 and neg_hits == 0:
            sentiment = "neutro"
            sent_conf = 0.60
        else:
            # Sinais conflitantes na mesma frase (ex.: "produto ótimo mas atrasou")
            sentiment = "negativo"
            sent_conf = 0.55

        confidence = round(float(min(aspect_conf, sent_conf)), 4)
        return best_aspect, sentiment, confidence, is_sarcasm

    def _predict_llm_fallback(
        self, text: str, local_aspect: str, local_sentiment: str, is_sarcasm: bool
    ) -> tuple[str, str, float]:
        valid_aspects = list(self.taxonomy.get("aspects", {}).keys())
        system_prompt = (
            "Você classifica avaliações de clientes em português do Brasil (ABSA). "
            "Analise EXCLUSIVAMENTE o texto, atenção especial a sarcasmo e gírias. "
            f"Retorne JSON com: 'aspect' (um de {valid_aspects}), "
            "'sentiment' ('positivo', 'neutro' ou 'negativo') e 'confidence' (0.0 a 1.0)."
        )
        user_prompt = f"Texto anonimizado: {text[:500]}"
        fallback_payload = {
            "aspect": local_aspect,
            "sentiment": "negativo" if is_sarcasm else local_sentiment,
            "confidence": 0.86 if is_sarcasm else 0.80,
        }
        resp = self.llm.complete_json(system_prompt, user_prompt, fallback_payload=fallback_payload)
        aspect = str(resp.get("aspect") or local_aspect).strip()
        if aspect not in valid_aspects:
            aspect = local_aspect
        sentiment = str(resp.get("sentiment") or local_sentiment).strip().lower()
        if sentiment not in ("positivo", "neutro", "negativo"):
            sentiment = local_sentiment
        conf = float(resp.get("confidence") or 0.82)
        return aspect, sentiment, max(0.0, min(1.0, conf))

    def classify_dataframe(
        self,
        df: pl.DataFrame,
        text_col: str = "text_clean",
        allow_llm_fallback: bool = True,
    ) -> pl.DataFrame:
        """Executa classificação em lote + roteamento seletivo para LLM + divergência nota×texto."""
        texts = [str(t or "") for t in df[text_col].to_list()]
        n = len(texts)

        aspects: list[str] = []
        sentiments: list[str] = []
        confidences: list[float] = []
        sarcasm_flags: list[bool] = []

        if self.is_fitted and n > 0:
            norm_texts = [_normalize(t) for t in texts]
            X = self._vectorizer.transform(norm_texts)  # type: ignore[union-attr]
            asp_probs = self._aspect_clf.predict_proba(X)  # type: ignore[union-attr]
            sent_probs = self._sentiment_clf.predict_proba(X)  # type: ignore[union-attr]
            asp_classes = self._aspect_clf.classes_  # type: ignore[union-attr]
            sent_classes = self._sentiment_clf.classes_  # type: ignore[union-attr]

            for i, norm in enumerate(norm_texts):
                is_sarc = self.detect_sarcasm_or_slang(norm)
                a_idx = int(np.argmax(asp_probs[i]))
                s_idx = int(np.argmax(sent_probs[i]))
                a_conf = float(asp_probs[i][a_idx])
                s_conf = float(sent_probs[i][s_idx])
                conf = min(a_conf, s_conf)
                if is_sarc:
                    conf = min(conf, 0.55)
                aspects.append(str(asp_classes[a_idx]))
                sentiments.append(str(sent_classes[s_idx]))
                confidences.append(round(conf, 4))
                sarcasm_flags.append(is_sarc)
        else:
            for t in texts:
                a, s, c, sarc = self._predict_lexicon_single(t)
                aspects.append(a)
                sentiments.append(s)
                confidences.append(c)
                sarcasm_flags.append(sarc)

        routed = [False] * n
        use_fallback = allow_llm_fallback and self.backend == "hybrid"

        if use_fallback and n > 0:
            # Identifica candidatos elegíveis ao fallback LLM (baixa confiança ou sarcasmo)
            candidates: list[tuple[float, int]] = []
            for i in range(n):
                if not texts[i].strip():
                    continue
                needs_llm = confidences[i] < self.confidence_threshold or (
                    self.sarcasm_routes_to_llm and sarcasm_flags[i]
                )
                if needs_llm:
                    # Prioriza sarcasmo e menor confiança
                    priority = confidences[i] - (0.30 if sarcasm_flags[i] else 0.0)
                    candidates.append((priority, i))

            candidates.sort(key=lambda x: x[0])
            budget_limit = max(1, int(n * self.max_llm_fallback_ratio)) if candidates else 0
            selected_indices = [idx for _, idx in candidates[:budget_limit]]

            for idx in selected_indices:
                new_a, new_s, new_c = self._predict_llm_fallback(
                    texts[idx], aspects[idx], sentiments[idx], sarcasm_flags[idx]
                )
                aspects[idx] = new_a
                sentiments[idx] = new_s
                confidences[idx] = round(new_c, 4)
                routed[idx] = True

        result = df.with_columns(
            pl.Series("aspect", aspects, dtype=pl.Utf8),
            pl.Series("sentiment", sentiments, dtype=pl.Utf8),
            pl.Series("confidence", confidences, dtype=pl.Float64),
            pl.Series("routed_to_llm", routed, dtype=pl.Boolean),
            pl.Series("is_sarcasm_suspected", sarcasm_flags, dtype=pl.Boolean),
        )
        return compute_signal_divergence(result)
