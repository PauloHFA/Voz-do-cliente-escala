"""Orquestrador ponta a ponta do pipeline Voz do Cliente em Escala."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl
from sklearn.model_selection import train_test_split

from voc.classification.hybrid_absa import HybridABSAClassifier
from voc.config import EnvSettings, get_project_root, load_pipeline_config, load_taxonomy
from voc.evaluation.benchmark import run_cost_benchmark
from voc.evaluation.golden_set import evaluate_predictions
from voc.insights.alerts import (
    detect_anomalies_and_alerts,
    extract_top_findings,
    synthesize_root_causes,
)
from voc.insights.notifier import export_alerts_markdown
from voc.privacy.pii import PIIScrubber
from voc.topics.discovery import TopicModeler
from voc.utils.llm import LLMClient


def run_full_pipeline(
    reviews_path: Path,
    output_dir: Path,
    golden_csv: Path | None = None,
    consumidor_parquet: Path | None = None,
    train_on_golden_split: bool = False,
    run_benchmark: bool = True,
    benchmark_sample_size: int | None = None,
    root: Path | None = None,
) -> dict[str, Any]:
    """Executa todas as etapas do pipeline híbrido e salva os artefatos para o painel."""
    base = root or get_project_root()
    cfg = load_pipeline_config(base)
    taxonomy = load_taxonomy(base)
    env = EnvSettings()

    output_dir.mkdir(parents=True, exist_ok=True)
    df = pl.read_parquet(reviews_path)

    # 1. Remoção obrigatória de PII (LGPD) antes de qualquer modelo/LLM ou publicação
    scrubber = PIIScrubber(cfg.get("privacy", {}))
    df_clean = scrubber.scrub_dataframe(df, text_col="text_raw")
    total_pii_redacted = int(df_clean["pii_redacted_count"].sum())

    llm = LLMClient(
        env=env,
        scrubber=scrubber,
        block_on_pii=bool(cfg.get("privacy", {}).get("block_llm_on_unredacted_pii", True)),
    )

    seed = int(cfg.get("project", {}).get("random_seed", 42))
    try:
        # 2. Descoberta de temas + nomeação taxonômica via LLM (somente 1 chamada por cluster)
        topic_modeler = TopicModeler(
            config=cfg.get("topics", {}),
            taxonomy=taxonomy,
            llm_client=llm,
            seed=seed,
        )
        df_topics, topic_summaries = topic_modeler.fit_transform(df_clean, text_col="text_clean")

        # 3. Classificação híbrida em lote (ABSA) + fallback LLM por confiança/sarcasmo
        clf = HybridABSAClassifier(
            config=cfg.get("classification", {}),
            taxonomy=taxonomy,
            llm_client=llm,
        )

        golden_df: pl.DataFrame | None = None
        if golden_csv is not None and golden_csv.exists():
            golden_df = pl.read_csv(golden_csv)
            labeled = golden_df.filter(
                (pl.col("true_aspect").cast(pl.Utf8).str.len_chars() > 0)
                & (pl.col("true_sentiment").cast(pl.Utf8).str.len_chars() > 0)
            )
            if train_on_golden_split and labeled.height >= 60:
                # Split estratificado (60% treino / 40% avaliação hold-out) para evitar viés por ordem de nota
                indices = list(range(labeled.height))
                strat_labels = [
                    f"{a}|{s}"
                    for a, s in zip(
                        labeled["true_aspect"].cast(pl.Utf8).to_list(),
                        labeled["true_sentiment"].cast(pl.Utf8).to_list(),
                        strict=True,
                    )
                ]
                try:
                    train_idx, eval_idx = train_test_split(
                        indices, test_size=0.40, random_state=seed, stratify=strat_labels
                    )
                except ValueError:
                    train_idx, eval_idx = train_test_split(
                        indices,
                        test_size=0.40,
                        random_state=seed,
                        stratify=labeled["true_sentiment"].cast(pl.Utf8).to_list(),
                    )
                train_part = labeled[train_idx]
                golden_df = labeled[eval_idx]
                clf.fit(
                    texts=train_part["text_clean"].cast(pl.Utf8).to_list(),
                    aspects=train_part["true_aspect"].cast(pl.Utf8).to_list(),
                    sentiments=train_part["true_sentiment"].cast(pl.Utf8).to_list(),
                )

        df_classified = clf.classify_dataframe(
            df_topics, text_col="text_clean", allow_llm_fallback=True
        )

        # 4. Tendências, detecção de anomalias/alertas e síntese de causa-raiz via LLM
        alerts = detect_anomalies_and_alerts(
            df_classified,
            config=cfg.get("alerts", {}),
            taxonomy=taxonomy,
        )
        alerts = synthesize_root_causes(alerts, llm_client=llm)

        consumidor_df: pl.DataFrame | None = None
        if consumidor_parquet is not None and consumidor_parquet.exists():
            consumidor_df = pl.read_parquet(consumidor_parquet)
            consumidor_df.write_parquet(output_dir / "consumidor_gov_summary.parquet")

        # 5. Extração dos 3 achados reais para o painel
        findings = extract_top_findings(
            df_classified,
            alerts=alerts,
            consumidor_df=consumidor_df,
            taxonomy=taxonomy,
        )

        # 6. Avaliação no conjunto de ouro (quando disponível e rotulado)
        eval_report: dict[str, Any] | None = None
        if golden_df is not None:
            try:
                eval_report = evaluate_predictions(golden_df, df_classified)
            except ValueError:
                eval_report = None

        # 7. Benchmark de custo (10k avaliações -> projeção 1M, incluindo etapa LGPD)
        cost_summary = None
        if run_benchmark:
            bench_md = base / "docs" / "COST_BENCHMARK.md"
            cost_summary = run_cost_benchmark(
                df,
                pipeline_config=cfg,
                sample_size=benchmark_sample_size,
                output_md=bench_md,
            )
    finally:
        llm.close()

    # 8. Persistência segura: remove `text_raw` para garantir ZERO PII nas tabelas do painel
    publish_cols = [c for c in df_classified.columns if c != "text_raw"]
    df_published = df_classified.select(publish_cols)
    df_published.write_parquet(output_dir / "reviews_enriched.parquet")

    (output_dir / "topics.json").write_text(
        json.dumps([asdict(t) for t in topic_summaries], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "alerts.json").write_text(
        json.dumps([a.model_dump() for a in alerts], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    export_alerts_markdown(
        alerts,
        output_md=output_dir / "alerts_digest.md",
        sample_bias_disclaimer=cfg.get("project", {}).get("sample_bias_disclaimer", ""),
    )
    (output_dir / "findings.json").write_text(
        json.dumps(findings, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if eval_report is not None:
        (output_dir / "evaluation_report.json").write_text(
            json.dumps(eval_report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    if cost_summary is not None:
        (output_dir / "cost_benchmark.json").write_text(
            json.dumps(cost_summary.model_dump(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    metadata = {
        "executed_at_utc": datetime.now(UTC).isoformat(),
        "total_reviews": df_published.height,
        "sources": df_published["source"].unique().to_list(),
        "licenses": df_published["license"].unique().to_list(),
        "pii_entities_redacted": total_pii_redacted,
        "topic_backend": topic_modeler.backend_used,
        "llm_provider": env.llm_provider,
        "llm_model": env.llm_model,
        "pipeline_llm_calls": llm.tracker.calls,
        "pipeline_llm_failed_calls": llm.tracker.failed_calls,
        "pipeline_total_tokens": llm.tracker.total_tokens,
        "alerts_detected": len(alerts),
        "sample_bias_disclaimer": cfg.get("project", {}).get("sample_bias_disclaimer", ""),
    }
    (output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    return {
        "metadata": metadata,
        "findings": findings,
        "alerts": [a.model_dump() for a in alerts],
        "evaluation": eval_report,
        "cost_benchmark": cost_summary.model_dump() if cost_summary else None,
    }
