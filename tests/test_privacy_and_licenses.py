"""Testes de conformidade LGPD (remoção de PII + bloqueio em LLM), falhas LLM e licenças."""

from __future__ import annotations

import httpx
import pytest

from voc.config import EnvSettings
from voc.ingestion.licenses import LicenseComplianceError, validate_dataset_license
from voc.privacy.pii import PIIScrubber, UnredactedPIIError
from voc.utils.llm import LLMClient


def test_pii_scrubber_masks_brazilian_entities_without_swallowing_text() -> None:
    scrubber = PIIScrubber()
    raw = (
        "Meu nome é Carlos Eduardo Silva, CPF 123.456.789-01, telefone (11) 98765-4321, "
        "email carlos.silva@exemplo.com.br, Rua das Flores, 450 e o produto veio quebrado, "
        "CEP 01310-100, pedido #99887766."
    )
    res = scrubber.scrub_text(raw)

    assert "123.456.789-01" not in res.text_clean
    assert "98765-4321" not in res.text_clean
    assert "carlos.silva@exemplo.com.br" not in res.text_clean
    assert "01310-100" not in res.text_clean
    assert "Carlos Eduardo Silva" not in res.text_clean
    assert "99887766" not in res.text_clean
    assert "[CPF]" in res.text_clean
    assert "[EMAIL]" in res.text_clean
    assert "[TELEFONE]" in res.text_clean
    assert "[PESSOA]" in res.text_clean
    assert "[ENDERECO]" in res.text_clean
    # Regressão: _ADDRESS_RE não pode engolir o restante útil da reclamação
    assert "e o produto veio quebrado" in res.text_clean
    assert res.redacted_count >= 6
    assert scrubber.has_unredacted_pii(res.text_clean) == []


def test_pii_no_false_positive_on_plain_8_digit_numbers_and_catches_cep_person() -> None:
    scrubber = PIIScrubber()
    benign = "Pedido entregue em 20240501 com código interno 87654321 sem problemas."
    res = scrubber.scrub_text(benign)
    assert res.redacted_count == 0
    assert scrubber.has_unredacted_pii(benign) == []

    # has_unredacted_pii agora cobre também CEP, ENDERECO e PESSOA
    assert "CEP" in scrubber.has_unredacted_pii("Meu CEP é 01310-100.")
    assert "PESSOA" in scrubber.has_unredacted_pii("Meu nome é Maria Clara Souza.")
    assert "ENDERECO" in scrubber.has_unredacted_pii("Entregar na Rua das Acácias, 120.")


def test_llm_client_blocks_unredacted_pii() -> None:
    llm = LLMClient(block_on_pii=True)
    with pytest.raises(UnredactedPIIError):
        llm.complete_json(
            system_prompt="Classifique.",
            user_prompt="Cliente joao@teste.com reclamou do CPF 111.222.333-44.",
            fallback_payload={"aspect": "outros"},
        )


def test_llm_client_records_failure_without_fake_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    def _raise_error(*args, **kwargs):
        raise httpx.ConnectError("Connection refused")

    env = EnvSettings(VOC_LLM_PROVIDER="ollama", VOC_LLM_MODEL="ollama/gemma4:12b")
    llm = LLMClient(env=env)
    monkeypatch.setattr(llm._get_http_client(), "post", _raise_error)

    out = llm.complete_json(
        system_prompt="Classifique.",
        user_prompt="Entrega rápida e produto ótimo.",
        fallback_payload={"aspect": "entrega"},
    )
    assert out == {"aspect": "entrega"}
    assert llm.tracker.failed_calls == 1
    assert llm.tracker.total_tokens == 0
    llm.close()


def test_license_enforcement_blocks_non_commercial_in_production() -> None:
    assert validate_dataset_license("olist", mode="portfolio")["license"] == "CC BY-NC-SA 4.0"
    assert validate_dataset_license("amazon_2023", mode="benchmark")["commercial_use_allowed"] is False

    with pytest.raises(LicenseComplianceError):
        validate_dataset_license("olist", mode="production")
    with pytest.raises(LicenseComplianceError):
        validate_dataset_license("amazon_2023", mode="production")

    assert validate_dataset_license("client_upload", mode="production")["commercial_use_allowed"] is True
    assert validate_dataset_license("consumidor_gov", mode="production")["commercial_use_allowed"] is True
