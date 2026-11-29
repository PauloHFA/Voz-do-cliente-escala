"""Separação explícita entre o sinal numérico da nota (rating) e o sentimento textual."""

from __future__ import annotations

import polars as pl


def rating_to_signal(rating: float | None) -> str:
    if rating is None:
        return "sem_nota"
    if rating >= 4.0:
        return "positivo"
    if rating <= 2.0:
        return "negativo"
    return "neutro"


def compute_signal_divergence(df: pl.DataFrame) -> pl.DataFrame:
    """Adiciona colunas `rating_signal`, `rating_text_mismatch` e `mismatch_type`.

    Trata nota e texto como fontes separadas (ex.: nota 5 com texto negativo).
    """
    return df.with_columns(
        pl.when(pl.col("rating").is_null())
        .then(pl.lit("sem_nota"))
        .when(pl.col("rating") >= 4.0)
        .then(pl.lit("positivo"))
        .when(pl.col("rating") <= 2.0)
        .then(pl.lit("negativo"))
        .otherwise(pl.lit("neutro"))
        .alias("rating_signal")
    ).with_columns(
        pl.when((pl.col("rating_signal") == "positivo") & (pl.col("sentiment") == "negativo"))
        .then(pl.lit("nota_alta_texto_negativo"))
        .when((pl.col("rating_signal") == "negativo") & (pl.col("sentiment") == "positivo"))
        .then(pl.lit("nota_baixa_texto_positivo"))
        .otherwise(pl.lit("alinhado"))
        .alias("mismatch_type")
    ).with_columns(
        (pl.col("mismatch_type") != "alinhado").alias("rating_text_mismatch")
    )
