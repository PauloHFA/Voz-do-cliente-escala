"""Testes de regressão do code review e cobertura dos conectores Olist, Amazon, ZIP, Topics e Webhook."""

from __future__ import annotations

import gzip
import json
import zipfile
from datetime import datetime, timedelta
from pathlib import Path

import httpx
import polars as pl
import pytest

from voc.classification.hybrid_absa import HybridABSAClassifier
from voc.config import load_pipeline_config
from voc.evaluation.benchmark import run_cost_benchmark
from voc.evaluation.golden_set import create_golden_sample
from voc.ingestion.amazon import ingest_amazon_sample
from voc.ingestion.consumidor_gov import ingest_consumidor_gov
from voc.ingestion.demo_data import generate_demo_reviews
from voc.ingestion.olist import ingest_olist
from voc.insights.alerts import detect_anomalies_and_alerts, extract_top_findings
from voc.insights.notifier import dispatch_alerts_webhook
from voc.pipeline import run_full_pipeline
from voc.privacy.pii import PIIScrubber
from voc.schemas import AlertEvent
from voc.topics.discovery import TopicModeler


def test_absa_word_boundary_prevents_substring_false_positives() -> None:
    """'cor' não deve casar em 'correios'/'correto', nem 'sac' em 'sacola'."""
    df = pl.DataFrame(
        {
            "review_id": ["wb1", "wb2", "wb3"],
            "rating": [5.0, 2.0, 3.0],
            "text_clean": [
                "Os correios entregaram tudo correto dentro do prazo.",
                "A embalagem da sacola veio rasgada e amassada.",
                "Recebi na sacola normal.",
            ],
        }
    )
    clf = HybridABSAClassifier()
    out = clf.classify_dataframe(df, allow_llm_fallback=False)
    rows = {r["review_id"]: r for r in out.iter_rows(named=True)}

    assert rows["wb1"]["aspect"] == "entrega"
    assert rows["wb1"]["sentiment"] == "positivo"
    assert rows["wb1"]["confidence"] >= 0.76
    assert rows["wb2"]["aspect"] == "embalagem"
    assert rows["wb3"]["aspect"] == "outros"


def test_consumidor_gov_zip_extraction_and_zip_slip_blocked(tmp_path: Path) -> None:
    csv_content = (
        "Nome Fantasia;Segmento de Mercado;UF;Grupo Problema;Problema;Nota do Consumidor;Avaliação Reclamação;Data Abertura\n"
        "Loja Z;Comércio Eletrônico;SP;Entrega;Atraso na entrega;2;Resolvida;2024-04-10\n"
    )
    safe_zip = tmp_path / "safe.zip"
    with zipfile.ZipFile(safe_zip, "w") as zf:
        zf.writestr("subpasta/consumidor_2024.csv", csv_content)

    summary, report = ingest_consumidor_gov(safe_zip)
    assert summary.height == 1
    assert report["has_free_text_column"] is False

    evil_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("../../fora.csv", csv_content)

    with pytest.raises(ValueError, match="Zip Slip"):
        ingest_consumidor_gov(evil_zip)


def test_ingest_olist_full_joins(tmp_path: Path) -> None:
    (tmp_path / "olist_order_reviews_dataset.csv").write_text(
        "review_id,order_id,review_score,review_comment_title,review_comment_message,review_creation_date\n"
        "rev1,ord1,5,Ótimo,Entrega super rápida!,2018-05-01 10:00:00\n"
        "rev2,ord2,1,,Produto veio quebrado.,2018-05-02 11:00:00\n"
        "rev3,ord3,4,,,2018-05-03 12:00:00\n",
        encoding="utf-8",
    )
    (tmp_path / "olist_orders_dataset.csv").write_text(
        "order_id,customer_id\nord1,c1\nord2,c2\nord3,c3\n", encoding="utf-8"
    )
    (tmp_path / "olist_customers_dataset.csv").write_text(
        "customer_id,customer_state\nc1,SP\nc2,PE\nc3,RS\n", encoding="utf-8"
    )
    (tmp_path / "olist_order_items_dataset.csv").write_text(
        "order_id,product_id\nord1,p1\nord2,p2\n", encoding="utf-8"
    )
    (tmp_path / "olist_products_dataset.csv").write_text(
        "product_id,product_category_name\np1,eletronicos\np2,cama_mesa_banho\n", encoding="utf-8"
    )

    out_pq = tmp_path / "olist.parquet"
    df = ingest_olist(tmp_path, output_path=out_pq, only_with_text=True)
    assert out_pq.exists()
    assert df.height == 2
    rows = {r["review_id"]: r for r in df.iter_rows(named=True)}
    assert rows["rev1"]["text_raw"] == "Ótimo. Entrega super rápida!"
    assert rows["rev1"]["region"] == "Sudeste"
    assert rows["rev1"]["category"] == "eletronicos"
    assert rows["rev2"]["region"] == "Nordeste"


def test_ingest_amazon_streaming_jsonl_and_gz(tmp_path: Path) -> None:
    gz_file = tmp_path / "sample.jsonl.gz"
    lines = [
        json.dumps({"asin": "B001", "rating": 5.0, "title": "Great", "text": "Fast shipping", "timestamp": 1700000000000}),
        "{invalid json line}",
        json.dumps({"asin": "B002", "rating": 1.0, "title": "Bad", "text": "Broken item", "timestamp": 1700100000000}),
    ]
    with gzip.open(gz_file, "wt", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")

    out_pq = tmp_path / "amazon.parquet"
    written = ingest_amazon_sample(gz_file, out_pq, max_rows=10, chunk_size=1)
    assert written == 2
    df = pl.read_parquet(out_pq)
    assert df.height == 2
    assert df["source"].to_list() == ["amazon_2023", "amazon_2023"]


def test_topic_modeler_handles_small_and_empty_inputs() -> None:
    small_df = pl.DataFrame({"review_id": ["1", "2"], "text_clean": ["Entrega rápida", ""]})
    tm = TopicModeler(config={"backend": "tfidf_kmeans"})
    enriched, summaries = tm.fit_transform(small_df)
    assert enriched.height == 2
    assert len(summaries) == 1


def test_supervised_train_on_golden_split_is_stratified(tmp_path: Path) -> None:
    """Verifica que o split 60/40 estratificado avalia todas as classes (não só notas 4-5)."""
    reviews_path = tmp_path / "demo.parquet"
    generate_demo_reviews(n_reviews=600, seed=7, output_path=reviews_path)
    cfg = load_pipeline_config()
    hints_df = PIIScrubber(cfg.get("privacy", {})).scrub_dataframe(
        pl.read_parquet(reviews_path.with_name("demo_with_hints.parquet"))
    )
    golden_csv = tmp_path / "golden.csv"
    create_golden_sample(hints_df, golden_csv, n_samples=250, prefill_from_hints=True)

    res = run_full_pipeline(
        reviews_path=reviews_path,
        output_dir=tmp_path / "out",
        golden_csv=golden_csv,
        train_on_golden_split=True,
        run_benchmark=False,
    )
    ev = res["evaluation"]
    assert ev is not None
    # Hold-out 40% de 250 = 100 avaliações, cobrindo positivo e negativo
    assert ev["total_golden_evaluated"] == 100
    sent_supports = {c["label"]: c["support"] for c in ev["sentiment_metrics"]["per_class"]}
    assert sent_supports["negativo"] > 20
    assert sent_supports["positivo"] > 20
    assert ev["aspect_metrics"]["kappa"] >= 0.70


def test_overall_anomaly_and_weighted_consumidor_average() -> None:
    """Disparo difuso em várias regiões deve disparar alerta 'overall', e setor deve usar média ponderada."""
    start = datetime(2024, 1, 1)
    rows = []
    regions = ["Norte", "Nordeste", "Centro-Oeste", "Sudeste", "Sul"]
    # 5 semanas base com 1 negativo por região (= 5 total/semana); semana 6 com 4 por região (= 20 total)
    for w in range(6):
        per_reg = 1 if w < 5 else 4
        for reg in regions:
            for j in range(per_reg):
                rows.append(
                    {
                        "review_id": f"r_{w}_{reg}_{j}",
                        "created_at": start + timedelta(days=w * 7 + 1),
                        "region": reg,
                        "category": f"cat_{j % 4}",
                        "aspect": "entrega",
                        "sentiment": "negativo",
                        "rating": 1.0,
                        "mismatch_type": "alinhado",
                        "is_sarcasm_suspected": False,
                        "text_clean": "Entrega atrasou muito nesta semana.",
                    }
                )
    df = pl.DataFrame(rows)
    alerts = detect_anomalies_and_alerts(
        df,
        config={"period_freq": "W", "min_volume_threshold": 10, "pct_increase_threshold": 0.35, "zscore_threshold": 1.8},
    )
    assert any(a.dimension_type == "overall" and a.aspect == "entrega" for a in alerts)

    # Média ponderada: grupo com 990 tickets (0.90) + grupo com 10 tickets (0.10) => 0.892 (não 0.50!)
    consumidor_df = pl.DataFrame(
        {
            "mapped_aspect": ["entrega", "entrega"],
            "total_tickets": [990, 10],
            "resolved_rate": [0.90, 0.10],
        }
    )
    findings = extract_top_findings(df, alerts=alerts, consumidor_df=consumidor_df)
    assert "89.2% resolução" in findings[2]["metric"]


def test_cost_benchmark_reports_distinct_usd_reduction_and_webhook(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reviews_path = tmp_path / "demo.parquet"
    df = generate_demo_reviews(n_reviews=300, seed=42, output_path=reviews_path)
    md_path = tmp_path / "COST_BENCHMARK.md"
    summary = run_cost_benchmark(df, sample_size=300, output_md=md_path)
    assert summary.cost_reduction_pct >= 70.0
    assert f"-{summary.cost_reduction_pct:.1f}%" in md_path.read_text(encoding="utf-8")

    # Testa dispatch_alerts_webhook com cliente mockado (sem acesso à rede)
    captured: list[dict] = []

    class _FakeResp:
        status_code = 200

        def raise_for_status(self) -> None:
            return None

    def _fake_post(self, url, json=None, **kwargs):
        captured.append({"url": url, "json": json})
        return _FakeResp()

    monkeypatch.setattr(httpx.Client, "post", _fake_post)
    alerts = [
        AlertEvent(
            alert_id="A1",
            period="2024-W16",
            dimension_type="region",
            dimension_value="Nordeste",
            aspect="entrega",
            current_negative_volume=30,
            baseline_avg_volume=10.0,
            pct_change=2.0,
            zscore=4.0,
            severity="alta",
            headline="Pico crítico",
        ),
        AlertEvent(
            alert_id="A2",
            period="2024-W16",
            dimension_type="region",
            dimension_value="Sul",
            aspect="embalagem",
            current_negative_volume=11,
            baseline_avg_volume=8.0,
            pct_change=0.37,
            zscore=1.9,
            severity="baixa",
            headline="Alerta leve",
        ),
    ]
    res = dispatch_alerts_webhook(alerts, webhook_url="https://hooks.example/test", min_severity="media")
    assert res == {"sent": 1, "status_code": 200}
    assert captured[0]["json"]["alerts_count"] == 1
