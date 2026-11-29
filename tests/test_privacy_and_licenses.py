"""Testes de conformidade LGPD (remoção de PII + bloqueio em LLM) e licenças de dados."""

from __future__ import annotations

import pytest

from voc.ingestion.licenses import LicenseComplianceError, validate_dataset_license
from voc.privacy.pii import PIIScrubber, UnredactedPIIError
from voc.utils.llm import LLMClient


def test_pii_scrubber_masks_brazilian_entities() -> None:
    scrubber = PIIScrubber()
    raw = (
        "Meu nome é Carlos Eduardo Silva, CPF 123.456.789-01, telefone (11) 98765-4321, "
        "email carlos.silva@exemplo.com.br, Rua das Flores, 450, CEP 01310-100, pedido #99887766."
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
    assert res.redacted_count >= 6
    assert scrubber.has_unredacted_pii(res.text_clean) == []


def test_llm_client_blocks_unredacted_pii() -> None:
    llm = LLMClient(block_on_pii=True)
    with pytest.raises(UnredactedPIIError):
        llm.complete_json(
            system_prompt="Classifique.",
            user_prompt="Cliente joao@teste.com reclamou do CPF 111.222.333-44.",
            fallback_payload={"aspect": "outros"},
        )


def test_license_enforcement_blocks_non_commercial_in_production() -> None:
    # Olist e Amazon 2023 permitidos em portfólio/benchmark
    assert validate_dataset_license("olist", mode="portfolio")["license"] == "CC BY-NC-SA 4.0"
    assert validate_dataset_license("amazon_2023", mode="benchmark")["commercial_use_allowed"] is False

    # Olist e Amazon 2023 BLOQUEADOS em modo produção
    with pytest.raises(LicenseComplianceError):
        validate_dataset_license("olist", mode="production")
    with pytest.raises(LicenseComplianceError):
        validate_dataset_license("amazon_2023", mode="production")

    # Dados do cliente e Consumidor.gov.br (CC BY) permitidos em produção
    assert validate_dataset_license("client_upload", mode="production")["commercial_use_allowed"] is True
    assert validate_dataset_license("consumidor_gov", mode="production")["commercial_use_allowed"] is True
