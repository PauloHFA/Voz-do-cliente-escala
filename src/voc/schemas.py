"""Schemas canônicos (Pydantic + definições de colunas Polars) para o pipeline VoC."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

SentimentLabel = Literal["positivo", "neutro", "negativo"]
ExecutionMode = Literal["portfolio", "benchmark", "production"]


CANONICAL_REVIEW_COLUMNS: list[str] = [
    "review_id",
    "source",
    "license",
    "created_at",
    "state",
    "region",
    "category",
    "company",
    "rating",
    "text_raw",
    "language",
]


class CanonicalReview(BaseModel):
    """Registro canônico independente de fonte."""

    review_id: str
    source: str
    license: str
    created_at: datetime
    state: str = "NA"
    region: str = "Desconhecida"
    category: str = "geral"
    company: str = "desconhecida"
    rating: float | None = Field(default=None, ge=1.0, le=5.0)
    text_raw: str = ""
    language: str = "pt-BR"


class ClassificationRecord(BaseModel):
    """Saída estruturada do classificador híbrido (lote + fallback LLM)."""

    aspect: str
    sentiment: SentimentLabel
    confidence: float = Field(ge=0.0, le=1.0)
    routed_to_llm: bool = False
    is_sarcasm_suspected: bool = False
    rationale: str = ""


class AlertEvent(BaseModel):
    """Alerta de disparo de tema / sentimento negativo."""

    alert_id: str
    period: str
    dimension_type: str  # "region", "category", "overall"
    dimension_value: str
    aspect: str
    current_negative_volume: int
    baseline_avg_volume: float
    pct_change: float
    zscore: float
    severity: Literal["alta", "media", "baixa"]
    headline: str
    root_cause_summary: str = ""
    sample_evidence: list[str] = Field(default_factory=list)


class CostSummary(BaseModel):
    """Telemetria de tokens e custo comparado ao baseline LLM puro."""

    sample_size: int
    llm_fallback_count: int
    llm_fallback_ratio: float
    hybrid_input_tokens: int
    hybrid_output_tokens: int
    hybrid_total_tokens: int
    hybrid_cost_usd: float
    pure_llm_total_tokens: int
    pure_llm_cost_usd: float
    token_reduction_pct: float
    cost_reduction_pct: float
    projected_1m_hybrid_tokens: int
    projected_1m_hybrid_cost_usd: float
    projected_1m_pure_llm_tokens: int
    projected_1m_pure_llm_cost_usd: float
    elapsed_seconds: float
    throughput_reviews_per_sec: float
