"""Interface de linha de comando (CLI) — Voz do Cliente em Escala."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import polars as pl
import typer
from rich.console import Console
from rich.table import Table

from voc.config import EnvSettings, get_project_root, load_pipeline_config
from voc.evaluation.benchmark import run_volume_stress_test
from voc.evaluation.golden_set import create_golden_sample
from voc.ingestion.amazon import ingest_amazon_sample
from voc.ingestion.client_csv import ingest_client_file
from voc.ingestion.consumidor_gov import ingest_consumidor_gov
from voc.ingestion.demo_data import generate_demo_consumidor_gov, generate_demo_reviews
from voc.ingestion.downloader import (
    download_amazon_2023_sample,
    download_consumidor_gov_latest,
    download_olist_kaggle,
)
from voc.ingestion.olist import ingest_olist
from voc.insights.notifier import dispatch_alerts_webhook, export_alerts_markdown
from voc.pipeline import run_full_pipeline
from voc.privacy.pii import PIIScrubber
from voc.schemas import AlertEvent, ExecutionMode
from voc.utils.llm import LLMClient

app = typer.Typer(
    name="voc",
    help="Voz do Cliente em Escala — Pipeline híbrido de temas, ABSA, causas-raiz e alertas.",
    no_args_is_help=True,
)
console = Console()


@app.command("demo")
def cmd_demo(
    n_reviews: int = typer.Option(2500, help="Número de avaliações sintéticas PT-BR."),
    benchmark_size: int = typer.Option(10000, help="Tamanho da amostra para benchmark de custo."),
    volume_rows: int = typer.Option(100000, help="Linhas para teste de volume em chunks."),
) -> None:
    """Executa fluxo completo ponta a ponta em base realista PT-BR (para validação e portfólio)."""
    root = get_project_root()
    interim = root / "data" / "interim"
    golden_dir = root / "data" / "golden_set"
    processed = root / "data" / "processed"
    cfg = load_pipeline_config(root)

    console.rule("[bold cyan]1/5 Gerando base realista PT-BR + Consumidor.gov.br")
    reviews_path = interim / "demo_olist_canonical.parquet"
    consumidor_path = interim / "demo_consumidor_gov.parquet"
    generate_demo_reviews(n_reviews=n_reviews, output_path=reviews_path)
    generate_demo_consumidor_gov(output_path=consumidor_path)

    console.rule("[bold cyan]2/5 Gerando conjunto de ouro (500 avaliações estratificadas)")
    hints_path = reviews_path.with_name(reviews_path.stem + "_with_hints.parquet")
    hints_df = PIIScrubber(cfg.get("privacy", {})).scrub_dataframe(pl.read_parquet(hints_path))
    golden_csv = golden_dir / "golden_set_500.csv"
    create_golden_sample(hints_df, golden_csv, n_samples=500, prefill_from_hints=True)

    console.rule("[bold cyan]3/5 Executando pipeline híbrido + avaliação + benchmark 10k")
    result = run_full_pipeline(
        reviews_path=reviews_path,
        output_dir=processed,
        golden_csv=golden_csv,
        consumidor_parquet=consumidor_path,
        run_benchmark=True,
        benchmark_sample_size=benchmark_size,
        root=root,
    )

    console.rule("[bold cyan]4/5 Executando teste de volume em chunks (simulação escala)")
    vol_stats = run_volume_stress_test(
        source_df=pl.read_parquet(reviews_path),
        pipeline_config=cfg,
        target_rows=volume_rows,
        chunk_size=25_000,
    )
    (processed / "volume_benchmark.json").write_text(
        json.dumps(vol_stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    console.rule("[bold green]5/5 Resumo da Execução")
    meta = result["metadata"]
    ev = result.get("evaluation") or {}
    cb = result.get("cost_benchmark") or {}

    table = Table(title="Voz do Cliente em Escala — Resultado Demo")
    table.add_column("Indicador", style="bold")
    table.add_column("Valor")
    table.add_row("Avaliações processadas", f"{meta['total_reviews']:,}")
    table.add_row("Entidades PII removidas (LGPD)", f"{meta['pii_entities_redacted']:,}")
    table.add_row("Alertas detectados", str(meta["alerts_detected"]))
    if ev:
        table.add_row(
            "Kappa Aspecto / Sentimento (Golden 500)",
            f"{ev['aspect_metrics']['kappa']:.3f} / {ev['sentiment_metrics']['kappa']:.3f}",
        )
        sarc = ev.get("sarcasm_slice", {})
        if sarc.get("count", 0) > 0:
            table.add_row(
                "Fatia Sarcasmo/Gírias (F1 Sentimento)",
                f"{sarc['sentiment']['weighted_f1']:.3f} (n={sarc['count']})",
            )
    if cb:
        table.add_row(
            "Economia de tokens vs. LLM puro (10k)",
            f"{cb['token_reduction_pct']:.1f}% (US$ {cb['projected_1m_hybrid_cost_usd']:.2f} vs US$ {cb['projected_1m_pure_llm_cost_usd']:.2f} / 1M)",
        )
    table.add_row(
        f"Teste de volume ({vol_stats['processed_rows']:,} linhas)",
        f"{vol_stats['elapsed_seconds']:.2f}s ({vol_stats['throughput_reviews_per_sec']:,.0f} rev/s)",
    )
    console.print(table)
    console.print(
        "\n[bold]Próximo passo:[/bold] rode [cyan]uv run voc dashboard[/cyan] para abrir o painel Streamlit."
    )


@app.command("download-amazon")
def cmd_download_amazon(
    category: str = typer.Option("Gift_Cards", help="Categoria da Amazon Reviews 2023."),
    max_rows: int = typer.Option(100_000, help="Máximo de linhas baixadas via streaming."),
    output: Path = typer.Option(Path("data/raw/amazon/amazon_sample.jsonl")),
) -> None:
    """Baixa recorte controlado da Amazon Reviews 2023 via streaming gzip."""
    info = download_amazon_2023_sample(output_jsonl=output, category=category, max_rows=max_rows)
    console.print("[green]Recorte Amazon 2023 baixado com sucesso![/green]")
    console.print_json(json.dumps(info, ensure_ascii=False))


@app.command("download-consumidor")
def cmd_download_consumidor(
    output_dir: Path = typer.Option(Path("data/raw/consumidor_gov")),
    max_files: int = typer.Option(1, help="Quantidade de arquivos mensais mais recentes."),
) -> None:
    """Consulta a API oficial do dados.mj.gov.br e baixa CSV(s) do Consumidor.gov.br."""
    info = download_consumidor_gov_latest(output_dir=output_dir, max_files=max_files)
    console.print("[green]Consumidor.gov.br baixado com sucesso![/green]")
    console.print_json(json.dumps(info, ensure_ascii=False))


@app.command("download-olist")
def cmd_download_olist(
    output_dir: Path = typer.Option(Path("data/raw/olist")),
) -> None:
    """Baixa o dataset Olist via Kaggle CLI/API (requer ~/.kaggle/kaggle.json)."""
    info = download_olist_kaggle(output_dir=output_dir)
    console.print("[green]Olist baixado com sucesso![/green]")
    console.print_json(json.dumps(info, ensure_ascii=False))


@app.command("ingest-olist")
def cmd_ingest_olist(
    raw_dir: Path = typer.Option(Path("data/raw/olist"), help="Pasta com CSVs do Olist."),
    output: Path = typer.Option(Path("data/interim/olist_canonical.parquet")),
    mode: ExecutionMode = typer.Option("portfolio"),
    only_with_text: bool = typer.Option(True, help="Manter apenas avaliações com comentário."),
) -> None:
    """Ingere CSVs oficiais do Olist (Kaggle) para o schema canônico."""
    df = ingest_olist(raw_dir=raw_dir, output_path=output, mode=mode, only_with_text=only_with_text)
    console.print(f"[green]Olist ingerido com sucesso:[/green] {df.height:,} avaliações -> {output}")


@app.command("ingest-client")
def cmd_ingest_client(
    input_path: Path = typer.Argument(..., help="CSV ou Parquet exportado pelo cliente (SAC/NPS)."),
    output: Path = typer.Option(Path("data/interim/client_canonical.parquet")),
    text_col: str = typer.Option("comentario", help="Nome da coluna de texto livre."),
    rating_col: str | None = typer.Option("nota", help="Coluna de nota numérica (opcional)."),
    date_col: str | None = typer.Option("data", help="Coluna de data (opcional)."),
    state_col: str | None = typer.Option("uf", help="Coluna de UF (opcional)."),
    category_col: str | None = typer.Option("categoria", help="Coluna de categoria (opcional)."),
    company: str = typer.Option("Cliente", help="Nome da empresa/marca."),
) -> None:
    """Ingere dados proprietários do cliente em modo produção (comercializável)."""
    df = ingest_client_file(
        input_path=input_path,
        output_path=output,
        text_col=text_col,
        rating_col=rating_col,
        date_col=date_col,
        state_col=state_col,
        category_col=category_col,
        company_name=company,
        mode="production",
    )
    console.print(f"[green]Base do cliente ingerida:[/green] {df.height:,} registros -> {output}")


@app.command("ingest-consumidor")
def cmd_ingest_consumidor(
    input_path: Path = typer.Option(Path("data/raw/consumidor_gov")),
    output: Path = typer.Option(Path("data/interim/consumidor_gov_summary.parquet")),
    mode: ExecutionMode = typer.Option("portfolio"),
) -> None:
    """Valida dicionário de dados e ingere CSV(s) do Consumidor.gov.br."""
    summary, report = ingest_consumidor_gov(input_path=input_path, output_path=output, mode=mode)
    console.print("[bold]Relatório do Dicionário de Dados (Consumidor.gov.br):[/bold]")
    console.print_json(json.dumps(report, ensure_ascii=False))
    console.print(f"[green]Resumo setorial salvo:[/green] {summary.height:,} grupos -> {output}")


@app.command("golden-sample")
def cmd_golden_sample(
    input_parquet: Path = typer.Option(Path("data/interim/olist_canonical.parquet")),
    output_csv: Path = typer.Option(Path("data/golden_set/golden_set_500.csv")),
    n_samples: int = typer.Option(500),
) -> None:
    """Gera amostra estratificada anonimizada (500 reviews) para rotulagem manual."""
    cfg = load_pipeline_config()
    df = PIIScrubber(cfg.get("privacy", {})).scrub_dataframe(pl.read_parquet(input_parquet))
    sampled = create_golden_sample(df, output_csv=output_csv, n_samples=n_samples)
    console.print(
        f"[green]Conjunto de ouro gerado:[/green] {sampled.height} linhas -> {output_csv}\n"
        "Use `uv run voc labeler` para rotular pela interface web."
    )


@app.command("run")
def cmd_run(
    reviews_path: Path = typer.Option(Path("data/interim/olist_canonical.parquet")),
    output_dir: Path = typer.Option(Path("data/processed")),
    golden_csv: Path | None = typer.Option(Path("data/golden_set/golden_set_500.csv")),
    consumidor_parquet: Path | None = typer.Option(
        Path("data/interim/consumidor_gov_summary.parquet")
    ),
    train_on_golden_split: bool = typer.Option(False),
) -> None:
    """Executa o pipeline completo sobre uma base canônica já ingerida."""
    result = run_full_pipeline(
        reviews_path=reviews_path,
        output_dir=output_dir,
        golden_csv=golden_csv if (golden_csv and golden_csv.exists()) else None,
        consumidor_parquet=(
            consumidor_parquet if (consumidor_parquet and consumidor_parquet.exists()) else None
        ),
        train_on_golden_split=train_on_golden_split,
    )
    console.print("[green]Pipeline concluído![/green]")
    console.print_json(json.dumps(result["metadata"], ensure_ascii=False))


@app.command("benchmark-volume")
def cmd_benchmark_volume(
    jsonl_path: Path = typer.Argument(..., help="Arquivo JSONL/JSONL.GZ da Amazon Reviews 2023."),
    max_rows: int = typer.Option(250_000, help="Total de avaliações no teste de escala."),
    chunk_size: int = typer.Option(50_000),
    save_parquet: bool = typer.Option(
        False, help="Opcionalmente também salva o recorte canônico em Parquet streaming."
    ),
) -> None:
    """Mede vazão e memória em streaming sobre um recorte da Amazon Reviews 2023 (leitura única)."""
    root = get_project_root()
    cfg = load_pipeline_config(root)
    if save_parquet:
        sample_parquet = root / "data" / "interim" / "amazon_sample.parquet"
        ingest_amazon_sample(
            jsonl_path=jsonl_path,
            output_path=sample_parquet,
            max_rows=max_rows,
            chunk_size=chunk_size,
            mode="benchmark",
        )
    stats = run_volume_stress_test(
        jsonl_path=jsonl_path,
        pipeline_config=cfg,
        target_rows=max_rows,
        chunk_size=chunk_size,
    )
    out_json = root / "data" / "processed" / "volume_benchmark.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    console.print_json(json.dumps(stats, ensure_ascii=False))


@app.command("notify-alerts")
def cmd_notify_alerts(
    alerts_json: Path = typer.Option(Path("data/processed/alerts.json")),
    webhook_url: str | None = typer.Option(None, help="URL do Webhook (Slack/Teams/HTTP)."),
    min_severity: str = typer.Option("media"),
    output_md: Path = typer.Option(Path("data/processed/alerts_digest.md")),
) -> None:
    """Exporta boletim Markdown de alertas e opcionalmente dispara para Webhook."""
    raw = json.loads(alerts_json.read_text(encoding="utf-8"))
    alerts = [AlertEvent(**item) for item in raw]
    export_alerts_markdown(alerts, output_md=output_md)
    console.print(f"[green]Boletim salvo em:[/green] {output_md}")
    if webhook_url:
        res = dispatch_alerts_webhook(alerts, webhook_url=webhook_url, min_severity=min_severity)
        console.print_json(json.dumps(res, ensure_ascii=False))


@app.command("check-llm")
def cmd_check_llm() -> None:
    """Verifica a conectividade com o provedor de LLM configurado (.env)."""
    llm = LLMClient(env=EnvSettings())
    status = llm.check_connection()
    console.print_json(json.dumps(status, ensure_ascii=False))


@app.command("dashboard")
def cmd_dashboard(port: int = typer.Option(8501)) -> None:
    """Inicia o painel analítico interativo em Streamlit."""
    root = get_project_root()
    app_file = root / "app" / "dashboard.py"
    subprocess.run(
        [sys.executable, "-m", "streamlit", "run", str(app_file), "--server.port", str(port)],
        check=True,
    )


@app.command("labeler")
def cmd_labeler(port: int = typer.Option(8502)) -> None:
    """Inicia a interface interativa para rotulagem do Conjunto de Ouro (500 avaliações)."""
    root = get_project_root()
    app_file = root / "app" / "labeler.py"
    subprocess.run(
        [sys.executable, "-m", "streamlit", "run", str(app_file), "--server.port", str(port)],
        check=True,
    )


if __name__ == "__main__":
    app()
