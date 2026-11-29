"""Conector genérico de produção para exportações proprietárias de clientes (SAC, NPS, APIs oficiais)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import polars as pl

from voc.config import map_uf_to_region
from voc.ingestion.licenses import validate_dataset_license
from voc.schemas import CANONICAL_REVIEW_COLUMNS, ExecutionMode


def ingest_client_file(
    input_path: Path,
    output_path: Path | None = None,
    *,
    id_col: str | None = None,
    text_col: str = "comentario",
    rating_col: str | None = "nota",
    date_col: str | None = "data",
    state_col: str | None = "uf",
    category_col: str | None = "categoria",
    company_name: str = "Cliente",
    language: str = "pt-BR",
    mode: ExecutionMode = "production",
) -> pl.DataFrame:
    """Ingere CSV ou Parquet proprietário do cliente no schema canônico com validação comercial."""
    license_meta = validate_dataset_license("client_upload", mode=mode)
    if not input_path.exists():
        raise FileNotFoundError(f"Arquivo do cliente não encontrado: {input_path}")

    if input_path.suffix.lower() == ".parquet":
        raw = pl.read_parquet(input_path)
    else:
        try:
            raw = pl.read_csv(input_path, infer_schema_length=5000, ignore_errors=True)
            if len(raw.columns) <= 1:
                raw = pl.read_csv(
                    input_path, separator=";", infer_schema_length=5000, ignore_errors=True
                )
        except Exception:
            raw = pl.read_csv(
                input_path,
                separator=";",
                encoding="utf8-lossy",
                infer_schema_length=5000,
                ignore_errors=True,
            )

    if text_col not in raw.columns:
        raise ValueError(
            f"Coluna de texto '{text_col}' não encontrada. Colunas disponíveis: {raw.columns}"
        )

    n = raw.height
    review_ids = (
        raw[id_col].cast(pl.Utf8)
        if (id_col and id_col in raw.columns)
        else pl.Series("review_id", [f"cli_{i:07d}" for i in range(n)])
    )
    ratings = (
        raw[rating_col].cast(pl.Float64, strict=False)
        if (rating_col and rating_col in raw.columns)
        else pl.Series("rating", [None] * n, dtype=pl.Float64)
    )
    if date_col and date_col in raw.columns:
        created_at = raw[date_col].cast(pl.Utf8).str.to_datetime(strict=False)
    else:
        created_at = pl.Series("created_at", [datetime(2024, 1, 1)] * n)

    states = (
        raw[state_col].cast(pl.Utf8).fill_null("NA")
        if (state_col and state_col in raw.columns)
        else pl.Series("state", ["NA"] * n)
    )
    categories = (
        raw[category_col].cast(pl.Utf8).fill_null("geral")
        if (category_col and category_col in raw.columns)
        else pl.Series("category", ["geral"] * n)
    )

    df = pl.DataFrame(
        {
            "review_id": review_ids,
            "source": ["client_upload"] * n,
            "license": [license_meta["license"]] * n,
            "created_at": created_at,
            "state": states,
            "category": categories,
            "company": [company_name] * n,
            "rating": ratings,
            "text_raw": raw[text_col].cast(pl.Utf8).fill_null(""),
            "language": [language] * n,
        }
    ).with_columns(
        pl.col("state").map_elements(map_uf_to_region, return_dtype=pl.Utf8).alias("region"),
        pl.col("created_at").fill_null(datetime(2024, 1, 1)),
    )

    canonical = df.select(CANONICAL_REVIEW_COLUMNS)
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        canonical.write_parquet(output_path)

    return canonical
