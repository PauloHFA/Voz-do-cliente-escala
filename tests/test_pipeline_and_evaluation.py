"""Testes integrados do pipeline híbrido, avaliação Golden Set, Consumidor.gov e alertas."""

from __future__ import annotations

from pathlib import Path

import polars as pl

from voc.classification.hybrid_absa import HybridABSAClassifier
from voc.config import load_pipeline_config
from voc.evaluation.benchmark import run_cost_benchmark
from voc.evaluation.golden_set import create_golden_sample, evaluate_predictions
from voc.ingestion.consumidor_gov import ingest_consumidor_gov, inspect_consumidor_gov_dictionary
from voc.ingestion.demo_data import generate_demo_consumidor_gov, generate_demo_reviews
from voc.insights.alerts import detect_anomalies_and_alerts, synthesize_root_causes
from voc.pipeline import run_full_pipeline
from voc.privacy.pii import PIIScrubber


def test_rating_vs_text_divergence_and_sarcasm_routing() -> None:
    df = pl.DataFrame(
        {
            "review_id": ["r1", "r2", "r3"],
            "rating": [5.0, 1.0, 5.0],
            "text_clean": [
                "Produto veio quebrado e com defeito, qualidade péssima.",
                "Entrega super rápida, produto excelente, adorei!",
                "Parabéns pela agilidade, só demorou 40 dias pra entregar, uma maravilha sqn kkkk.",
            ],
        }
    )
    clf = HybridABSAClassifier()
    out = clf.classify_dataframe(df, allow_llm_fallback=True)
    rows = {r["review_id"]: r for r in out.iter_rows(named=True)}

    # Nota 5 com texto negativo deve ser detectado como discordância
    assert rows["r1"]["sentiment"] == "negativo"
    assert rows["r1"]["rating_text_mismatch"] is True
    assert rows["r1"]["mismatch_type"] == "nota_alta_texto_negativo"

    # Nota 1 com texto positivo deve ser detectado como discordância
    assert rows["r2"]["sentiment"] == "positivo"
    assert rows["r2"]["rating_text_mismatch"] is True
    assert rows["r2"]["mismatch_type"] == "nota_baixa_texto_positivo"

    # Sarcasmo PT-BR deve ser sinalizado, roteado para LLM e classificado como negativo
    assert rows["r3"]["is_sarcasm_suspected"] is True
    assert rows["r3"]["routed_to_llm"] is True
    assert rows["r3"]["sentiment"] == "negativo"
    assert rows["r3"]["aspect"] == "entrega"


def test_consumidor_gov_dictionary_and_ingestion(tmp_path: Path) -> None:
    csv_file = tmp_path / "consumidor_sample.csv"
    csv_file.write_text(
        "Nome Fantasia;Segmento de Mercado;UF;Grupo Problema;Problema;Nota do Consumidor;Avaliação Reclamação;Data Abertura\n"
        "Loja X;Comércio Eletrônico;SP;Entrega;Atraso na entrega;2;Resolvida;2024-03-10\n"
        "Loja X;Comércio Eletrônico;BA;Entrega;Não entrega / demora na entrega do produto;1;Não Resolvida;2024-03-12\n"
        "Loja Y;Comércio Eletrônico;RJ;Atendimento / SAC;Dificuldade de contato;3;Resolvida;2024-03-15\n",
        encoding="utf-8",
    )

    report = inspect_consumidor_gov_dictionary(csv_file)
    assert report["has_free_text_column"] is False
    assert report["expected_structured_found"]["company"] is True
    assert report["expected_structured_found"]["problem"] is True

    summary, _ = ingest_consumidor_gov(csv_file, output_path=tmp_path / "out.parquet")
    assert summary.height == 3
    aspects = set(summary["mapped_aspect"].to_list())
    assert "entrega" in aspects
    assert "atendimento" in aspects


def test_end_to_end_demo_alerts_golden_set_and_cost_reduction(tmp_path: Path) -> None:
    reviews_path = tmp_path / "demo.parquet"
    consumidor_path = tmp_path / "consumidor.parquet"
    generate_demo_reviews(n_reviews=1200, seed=42, output_path=reviews_path)
    generate_demo_consumidor_gov(output_path=consumidor_path, seed=42)

    cfg = load_pipeline_config()
    hints_df = PIIScrubber(cfg.get("privacy", {})).scrub_dataframe(
        pl.read_parquet(reviews_path.with_name("demo_with_hints.parquet"))
    )
    golden_csv = tmp_path / "golden_500.csv"
    create_golden_sample(hints_df, golden_csv, n_samples=500, prefill_from_hints=True)

    out_dir = tmp_path / "processed"
    res = run_full_pipeline(
        reviews_path=reviews_path,
        output_dir=out_dir,
        golden_csv=golden_csv,
        consumidor_parquet=consumidor_path,
        run_benchmark=False,
    )

    # Verifica que text_raw foi removido da tabela publicada (garantia LGPD)
    published = pl.read_parquet(out_dir / "reviews_enriched.parquet")
    assert "text_raw" not in published.columns
    assert published.height == 1200
    assert res["metadata"]["pii_entities_redacted"] > 0

    # Verifica detecção do disparo de entregas no Nordeste injetado na demo
    alerts = detect_anomalies_and_alerts(published, config=cfg.get("alerts", {}))
    alerts = synthesize_root_causes(alerts)
    assert any(
        a.dimension_value == "Nordeste" and a.aspect == "entrega" for a in alerts
    ), "O alerta regional de entregas no Nordeste deve ser detectado."

    # Verifica métricas do conjunto de ouro (Kappa >= 0.70 e fatia de sarcasmo)
    ev = evaluate_predictions(pl.read_csv(golden_csv), published)
    assert ev["total_golden_evaluated"] == 500
    assert ev["aspect_metrics"]["kappa"] >= 0.70
    assert ev["sentiment_metrics"]["kappa"] >= 0.70
    assert ev["sarcasm_slice"]["count"] > 0

    # Verifica benchmark de custo (meta: >= 70% redução de tokens vs LLM puro)
    bench = run_cost_benchmark(published, pipeline_config=cfg, sample_size=2000)
    assert bench.token_reduction_pct >= 70.0
    assert len(res["findings"]) == 3
