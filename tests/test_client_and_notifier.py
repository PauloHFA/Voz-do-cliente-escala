"""Testes do conector proprietário de cliente (modo produção) e do notificador de alertas."""

from __future__ import annotations

from pathlib import Path

from voc.ingestion.client_csv import ingest_client_file
from voc.insights.notifier import export_alerts_markdown
from voc.schemas import AlertEvent


def test_ingest_client_csv_in_production_mode(tmp_path: Path) -> None:
    csv_file = tmp_path / "sac_cliente.csv"
    csv_file.write_text(
        "id;comentario;nota;data;uf;categoria\n"
        "T1;Entrega atrasou muito em Recife;1;2024-05-01;PE;logistica\n"
        "T2;Atendimento excelente, resolveram rápido;5;2024-05-02;SP;suporte\n",
        encoding="utf-8",
    )

    out_pq = tmp_path / "client.parquet"
    df = ingest_client_file(
        input_path=csv_file,
        output_path=out_pq,
        id_col="id",
        text_col="comentario",
        rating_col="nota",
        date_col="data",
        state_col="uf",
        category_col="categoria",
        company_name="Acme BR",
        mode="production",
    )

    assert out_pq.exists()
    assert df.height == 2
    assert set(df["source"].to_list()) == {"client_upload"}
    assert set(df["region"].to_list()) == {"Nordeste", "Sudeste"}


def test_export_alerts_markdown(tmp_path: Path) -> None:
    alert = AlertEvent(
        alert_id="ALT-001",
        period="2024-W16",
        dimension_type="region",
        dimension_value="Nordeste",
        aspect="entrega",
        current_negative_volume=45,
        baseline_avg_volume=20.0,
        pct_change=1.25,
        zscore=3.4,
        severity="alta",
        headline="Reclamações de Entrega em Nordeste subiram 125%",
        root_cause_summary="Atrasos recorrentes na transportadora regional.",
        sample_evidence=["Pedido atrasou 15 dias."],
    )
    md_path = tmp_path / "alerts_digest.md"
    export_alerts_markdown([alert], md_path, sample_bias_disclaimer="Viés de amostra.")
    content = md_path.read_text(encoding="utf-8")
    assert "ALT-001" in content
    assert "Nordeste" in content
    assert "Viés de amostra." in content
