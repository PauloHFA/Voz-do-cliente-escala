"""Benchmark de custos (10 mil avaliações -> projeção 1 milhão) e teste de volume (Amazon 2023)."""

from __future__ import annotations

import time
import tracemalloc
from pathlib import Path
from typing import Any

import polars as pl

from voc.classification.hybrid_absa import HybridABSAClassifier
from voc.config import EnvSettings, load_pipeline_config
from voc.ingestion.amazon import iter_amazon_chunks
from voc.privacy.pii import PIIScrubber
from voc.schemas import CostSummary
from voc.topics.discovery import TopicModeler
from voc.utils.llm import LLMClient


def run_cost_benchmark(
    df: pl.DataFrame,
    pipeline_config: dict[str, Any] | None = None,
    sample_size: int | None = None,
    output_md: Path | None = None,
) -> CostSummary:
    """Mede tokens, latência e custo do desenho híbrido em até 10 mil avaliações vs. LLM puro."""
    cfg = pipeline_config or load_pipeline_config()
    env = EnvSettings()
    bench_cfg = cfg.get("benchmark", {})
    n_target = int(sample_size or bench_cfg.get("sample_size", 10_000))

    if df.height == 0:
        raise ValueError("DataFrame vazio para benchmark de custo.")

    if df.height >= n_target:
        sample_df = df.sample(n=n_target, seed=42)
    else:
        sample_df = df.sample(n=n_target, with_replacement=True, seed=42)

    scrubber = PIIScrubber(cfg.get("privacy"))
    llm = LLMClient(env=env, scrubber=scrubber)
    topic_modeler = TopicModeler(config=cfg.get("topics"), llm_client=llm)
    classifier = HybridABSAClassifier(config=cfg.get("classification"), llm_client=llm)

    t0 = time.perf_counter()
    try:
        clean_df = (
            scrubber.scrub_dataframe(sample_df, text_col="text_raw")
            if "text_raw" in sample_df.columns
            else sample_df
        )
        topic_df, _ = topic_modeler.fit_transform(clean_df)
        pred_df = classifier.classify_dataframe(topic_df, allow_llm_fallback=True)
    finally:
        llm.close()
    elapsed = max(0.001, time.perf_counter() - t0)

    n = pred_df.height
    fallback_count = int(pred_df["routed_to_llm"].sum())
    fallback_ratio = fallback_count / n

    hybrid_in = llm.tracker.input_tokens
    hybrid_out = llm.tracker.output_tokens
    hybrid_total = llm.tracker.total_tokens
    hybrid_cost = llm.tracker.estimated_cost_usd

    pure_in_per_rev = int(bench_cfg.get("llm_pure_avg_input_tokens", 150))
    pure_out_per_rev = int(bench_cfg.get("llm_pure_avg_output_tokens", 100))
    pure_total = n * (pure_in_per_rev + pure_out_per_rev)
    pure_cost = (n * pure_in_per_rev / 1_000_000) * env.llm_input_cost_per_1m + (
        n * pure_out_per_rev / 1_000_000
    ) * env.llm_output_cost_per_1m

    scale_target = int(bench_cfg.get("target_scale_reviews", 1_000_000))
    scale_factor = scale_target / n
    token_reduction_pct = (1.0 - (hybrid_total / max(1, pure_total))) * 100.0
    cost_reduction_pct = (1.0 - (hybrid_cost / max(1e-9, pure_cost))) * 100.0

    summary = CostSummary(
        sample_size=n,
        llm_fallback_count=fallback_count,
        llm_fallback_ratio=round(fallback_ratio, 4),
        hybrid_input_tokens=hybrid_in,
        hybrid_output_tokens=hybrid_out,
        hybrid_total_tokens=hybrid_total,
        hybrid_cost_usd=round(hybrid_cost, 4),
        pure_llm_total_tokens=pure_total,
        pure_llm_cost_usd=round(pure_cost, 4),
        token_reduction_pct=round(token_reduction_pct, 2),
        cost_reduction_pct=round(cost_reduction_pct, 2),
        projected_1m_hybrid_tokens=int(round(hybrid_total * scale_factor)),
        projected_1m_hybrid_cost_usd=round(hybrid_cost * scale_factor, 2),
        projected_1m_pure_llm_tokens=int(round(pure_total * scale_factor)),
        projected_1m_pure_llm_cost_usd=round(pure_cost * scale_factor, 2),
        elapsed_seconds=round(elapsed, 2),
        throughput_reviews_per_sec=round(n / elapsed, 1),
    )

    if output_md is not None:
        output_md.parent.mkdir(parents=True, exist_ok=True)
        md = f"""# Relatório de Benchmark de Custo e Vazão — Voz do Cliente em Escala

> Medição realizada em **{summary.sample_size:,} avaliações** antes do planejamento orçamentário para 1 milhão de avaliações.

## Resumo Executivo

| Métrica | Pipeline Híbrido | Baseline LLM Puro (1-a-1) | Economia / Ganho |
| :--- | ---: | ---: | ---: |
| **Tokens na amostra ({summary.sample_size:,})** | {summary.hybrid_total_tokens:,} | {summary.pure_llm_total_tokens:,} | **-{summary.token_reduction_pct:.1f}%** |
| **Custo estimado na amostra (USD)** | US\\${summary.hybrid_cost_usd:.4f} | US\\${summary.pure_llm_cost_usd:.4f} | **-{summary.cost_reduction_pct:.1f}%** |
| **Projeção 1.000.000 avaliações (tokens)** | {summary.projected_1m_hybrid_tokens:,} | {summary.projected_1m_pure_llm_tokens:,} | **-{summary.token_reduction_pct:.1f}%** |
| **Projeção 1.000.000 avaliações (USD)** | US\\${summary.projected_1m_hybrid_cost_usd:,.2f} | US\\${summary.projected_1m_pure_llm_cost_usd:,.2f} | **-{summary.cost_reduction_pct:.1f}%** |

## Telemetria Operacional

- **Taxa de fallback para LLM:** `{summary.llm_fallback_ratio * 100:.2f}%` ({summary.llm_fallback_count:,} de {summary.sample_size:,} avaliações)
- **Tempo total (LGPD + Tópicos + ABSA Híbrido):** `{summary.elapsed_seconds:.2f} s`
- **Vazão média:** `{summary.throughput_reviews_per_sec:,.1f} avaliações/segundo`
- **Tarifas de referência aplicadas:** entrada US\\${env.llm_input_cost_per_1m}/1M tokens | saída US\\${env.llm_output_cost_per_1m}/1M tokens
- **Modo LLM na execução:** `{env.llm_provider}` (`{env.llm_model}`)
"""
        output_md.write_text(md, encoding="utf-8")

    return summary


def run_volume_stress_test(
    source_df: pl.DataFrame | None = None,
    jsonl_path: Path | None = None,
    pipeline_config: dict[str, Any] | None = None,
    target_rows: int = 100_000,
    chunk_size: int = 25_000,
) -> dict[str, Any]:
    """Executa teste de volume em chunks (Amazon 2023 real ou carga em streaming)."""
    cfg = pipeline_config or load_pipeline_config()
    scrubber = PIIScrubber(cfg.get("privacy"))
    classifier = HybridABSAClassifier(
        config={**cfg.get("classification", {}), "backend": "local_only"}
    )

    tracemalloc.start()
    t0 = time.perf_counter()
    processed_rows = 0
    total_pii_redacted = 0
    chunks_processed = 0

    if jsonl_path is not None and jsonl_path.exists():
        source_mode = f"amazon_2023 ({jsonl_path.name})"
        chunk_iter = iter_amazon_chunks(
            jsonl_path=jsonl_path, chunk_size=chunk_size, max_rows=target_rows, mode="benchmark"
        )
    elif source_df is not None and source_df.height > 0:
        source_mode = f"chunked_replay ({source_df['source'][0] if 'source' in source_df.columns else 'dataset'})"
        text_col = "text_raw" if "text_raw" in source_df.columns else "text_clean"
        base_small = source_df.select(["review_id", "rating", pl.col(text_col).alias("text_raw")])

        def _replay_iter():
            produced = 0
            while produced < target_rows:
                size = min(chunk_size, target_rows - produced)
                yield base_small.sample(n=size, with_replacement=True, seed=42 + produced)
                produced += size

        chunk_iter = _replay_iter()
    else:
        source_mode = "synthetic_streaming_stress"
        base_texts = [
            "Great product quality, arrived fast before deadline!",
            "Delayed delivery and broken packaging, terrible service.",
            "Price is okay but item stopped working after two days.",
            "Contact me at buyer.test@example.com about order #123456.",
        ]

        def _synth_iter():
            produced = 0
            while produced < target_rows:
                size = min(chunk_size, target_rows - produced)
                yield pl.DataFrame(
                    {
                        "review_id": [f"stress_{produced + i}" for i in range(size)],
                        "rating": [float((i % 5) + 1) for i in range(size)],
                        "text_raw": [base_texts[i % len(base_texts)] for i in range(size)],
                    }
                )
                produced += size

        chunk_iter = _synth_iter()

    for chunk in chunk_iter:
        clean = scrubber.scrub_dataframe(chunk)
        total_pii_redacted += int(clean["pii_redacted_count"].sum())
        _ = classifier.classify_dataframe(clean, allow_llm_fallback=False)
        processed_rows += clean.height
        chunks_processed += 1

    elapsed = max(0.001, time.perf_counter() - t0)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return {
        "source": source_mode,
        "processed_rows": processed_rows,
        "chunks_processed": chunks_processed,
        "chunk_size": chunk_size,
        "total_pii_redacted": total_pii_redacted,
        "elapsed_seconds": round(elapsed, 2),
        "throughput_reviews_per_sec": round(processed_rows / elapsed, 1),
        "peak_memory_mb": round(peak_bytes / (1024 * 1024), 2),
    }
