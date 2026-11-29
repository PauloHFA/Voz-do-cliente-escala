"""Amostragem estratificada do conjunto de ouro (500 reviews) e cálculo de métricas de qualidade."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import polars as pl
from sklearn.metrics import cohen_kappa_score, precision_recall_fscore_support


def create_golden_sample(
    df: pl.DataFrame,
    output_csv: Path | None = None,
    n_samples: int = 500,
    seed: int = 42,
    text_col: str = "text_clean",
    prefill_from_hints: bool = False,
) -> pl.DataFrame:
    """Seleciona amostra estratificada (40% notas 1-2, 20% nota 3, 40% notas 4-5) para rotulagem."""
    valid = df.filter(pl.col(text_col).cast(pl.Utf8).str.len_chars() >= 10)
    if valid.height == 0:
        raise ValueError("Nenhum texto válido (>= 10 caracteres) disponível para amostragem.")

    low = valid.filter(pl.col("rating") <= 2.0)
    mid = valid.filter(pl.col("rating") == 3.0)
    high = valid.filter(pl.col("rating") >= 4.0)

    n_low = min(int(n_samples * 0.40), low.height)
    n_mid = min(int(n_samples * 0.20), mid.height)
    n_high = min(n_samples - n_low - n_mid, high.height)

    parts = []
    if n_low > 0:
        parts.append(low.sample(n=n_low, seed=seed))
    if n_mid > 0:
        parts.append(mid.sample(n=n_mid, seed=seed + 1))
    if n_high > 0:
        parts.append(high.sample(n=n_high, seed=seed + 2))

    sampled = (
        pl.concat(parts, how="vertical")
        if parts
        else valid.sample(n=min(n_samples, valid.height), seed=seed)
    )

    if sampled.height < min(n_samples, valid.height):
        remaining = valid.join(sampled.select("review_id"), on="review_id", how="anti")
        extra_n = min(n_samples - sampled.height, remaining.height)
        if extra_n > 0:
            sampled = pl.concat(
                [sampled, remaining.sample(n=extra_n, seed=seed + 3)], how="vertical"
            )

    has_hints = (
        prefill_from_hints
        and "_true_aspect_hint" in sampled.columns
        and "_true_sentiment_hint" in sampled.columns
    )

    if has_hints:
        sarc_expr = (
            pl.col("_is_sarcasm_hint").cast(pl.Int64)
            if "_is_sarcasm_hint" in sampled.columns
            else pl.lit(0)
        )
        template = sampled.select(
            [
                pl.col("review_id"),
                pl.col("rating"),
                pl.col(text_col).alias("text_clean"),
                pl.col("_true_aspect_hint").cast(pl.Utf8).alias("true_aspect"),
                pl.lit("").alias("true_secondary_aspects"),
                pl.col("_true_sentiment_hint").cast(pl.Utf8).alias("true_sentiment"),
                sarc_expr.alias("is_sarcasm_or_slang"),
                pl.lit("preenchido via demo").alias("notes"),
            ]
        )
    else:
        template = sampled.select(
            [
                pl.col("review_id"),
                pl.col("rating"),
                pl.col(text_col).alias("text_clean"),
                pl.lit("").alias("true_aspect"),
                pl.lit("").alias("true_secondary_aspects"),
                pl.lit("").alias("true_sentiment"),
                pl.lit(0).alias("is_sarcasm_or_slang"),
                pl.lit("").alias("notes"),
            ]
        )

    if output_csv is not None:
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        template.write_csv(output_csv)

    return template


# Alias de compatibilidade
create_stratified_golden_sample = create_golden_sample


def _safe_kappa(y_true: list[str], y_pred: list[str]) -> float:
    if len(y_true) < 2:
        return 0.0
    if len(set(y_true)) <= 1 and len(set(y_pred)) <= 1:
        return 1.0 if y_true == y_pred else 0.0
    val = float(cohen_kappa_score(y_true, y_pred))
    return 0.0 if val != val else round(val, 4)


def _classification_block(
    y_true: list[str], y_pred: list[str], labels: list[str]
) -> dict[str, Any]:
    p, r, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    wp, wr, wf1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    mp, mr, mf1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )

    per_class: list[dict[str, Any]] = []
    for idx, lbl in enumerate(labels):
        bin_true = ["1" if x == lbl else "0" for x in y_true]
        bin_pred = ["1" if x == lbl else "0" for x in y_pred]
        per_class.append(
            {
                "label": lbl,
                "precision": round(float(p[idx]), 4),
                "recall": round(float(r[idx]), 4),
                "f1": round(float(f1[idx]), 4),
                "kappa": _safe_kappa(bin_true, bin_pred),
                "support": int(sup[idx]),
            }
        )

    return {
        "kappa": _safe_kappa(y_true, y_pred),
        "weighted_precision": round(float(wp), 4),
        "weighted_recall": round(float(wr), 4),
        "weighted_f1": round(float(wf1), 4),
        "macro_precision": round(float(mp), 4),
        "macro_recall": round(float(mr), 4),
        "macro_f1": round(float(mf1), 4),
        "per_class": per_class,
    }


def evaluate_predictions(
    golden_df: pl.DataFrame,
    pred_df: pl.DataFrame,
) -> dict[str, Any]:
    """Calcula Precisão, Recall, F1 e Cohen's Kappa por aspecto, sentimento, sarcasmo e divergência."""
    joined = golden_df.join(
        pred_df.select(
            [
                "review_id",
                "aspect",
                "sentiment",
                "confidence",
                "routed_to_llm",
                "is_sarcasm_suspected",
                "rating_text_mismatch",
            ]
        ),
        on="review_id",
        how="inner",
    ).filter(
        (pl.col("true_aspect").cast(pl.Utf8).str.len_chars() > 0)
        & (pl.col("true_sentiment").cast(pl.Utf8).str.len_chars() > 0)
    )

    if joined.height == 0:
        raise ValueError(
            "Nenhuma avaliação rotulada encontrada ao cruzar conjunto de ouro com predições."
        )

    y_true_asp = joined["true_aspect"].cast(pl.Utf8).to_list()
    y_pred_asp = joined["aspect"].cast(pl.Utf8).to_list()
    y_true_sent = joined["true_sentiment"].cast(pl.Utf8).to_list()
    y_pred_sent = joined["sentiment"].cast(pl.Utf8).to_list()

    asp_labels = sorted(set(y_true_asp) | set(y_pred_asp))
    sent_labels = ["positivo", "neutro", "negativo"]

    aspect_metrics = _classification_block(y_true_asp, y_pred_asp, asp_labels)
    sentiment_metrics = _classification_block(y_true_sent, y_pred_sent, sent_labels)

    # Fatia dedicada: sarcasmo e gírias PT-BR
    sarcasm_slice: dict[str, Any] = {"count": 0}
    if "is_sarcasm_or_slang" in joined.columns:
        sarc_df = joined.filter(pl.col("is_sarcasm_or_slang").cast(pl.Int64) == 1)
        if sarc_df.height > 0:
            st = sarc_df["true_sentiment"].cast(pl.Utf8).to_list()
            sp = sarc_df["sentiment"].cast(pl.Utf8).to_list()
            sarc_sent_block = _classification_block(st, sp, sent_labels)
            sarcasm_slice = {
                "count": sarc_df.height,
                "sarcasm_detection_recall": round(
                    float(sarc_df["is_sarcasm_suspected"].mean() or 0.0), 4
                ),
                "sentiment": sarc_sent_block,
            }

    # Fatia de discordância Nota × Texto (ex.: nota 5 com texto negativo)
    mismatch_df = joined.filter(
        ((pl.col("rating") >= 4.0) & (pl.col("true_sentiment") == "negativo"))
        | ((pl.col("rating") <= 2.0) & (pl.col("true_sentiment") == "positivo"))
    )
    mismatch_slice: dict[str, Any] = {"count": mismatch_df.height}
    if mismatch_df.height > 0:
        mt = mismatch_df["true_sentiment"].cast(pl.Utf8).to_list()
        mp = mismatch_df["sentiment"].cast(pl.Utf8).to_list()
        mismatch_slice["sentiment_accuracy_on_mismatch"] = round(
            sum(1 for a, b in zip(mt, mp, strict=False) if a == b) / len(mt), 4
        )

    return {
        "total_golden_evaluated": joined.height,
        "llm_fallback_ratio": round(float(joined["routed_to_llm"].mean() or 0.0), 4),
        "rating_text_mismatch_rate": round(
            float(joined["rating_text_mismatch"].mean() or 0.0), 4
        ),
        "aspect_metrics": aspect_metrics,
        "sentiment_metrics": sentiment_metrics,
        "sarcasm_slice": sarcasm_slice,
        "rating_text_mismatch_slice": mismatch_slice,
    }
