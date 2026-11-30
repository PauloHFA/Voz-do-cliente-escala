"""Conector e validador de dicionário de dados para Consumidor.gov.br (Senacon — CC BY)."""

from __future__ import annotations

import shutil
import tempfile
import unicodedata
import zipfile
from pathlib import Path
from typing import Any

import polars as pl

from voc.config import load_taxonomy, map_uf_to_region
from voc.ingestion.licenses import validate_dataset_license
from voc.schemas import ExecutionMode


def _norm(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text.lower().strip())
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def inspect_consumidor_gov_dictionary(csv_path: Path) -> dict[str, Any]:
    """Inspeciona colunas reais do CSV do Consumidor.gov.br e confirma ausência de texto livre."""
    sep = ";"
    try:
        sample = pl.read_csv(csv_path, separator=sep, n_rows=20, ignore_errors=True)
        if len(sample.columns) <= 1:
            sep = ","
            sample = pl.read_csv(csv_path, separator=sep, n_rows=20, ignore_errors=True)
    except Exception:
        sep = ","
        sample = pl.read_csv(
            csv_path, separator=sep, n_rows=20, encoding="utf8-lossy", ignore_errors=True
        )

    norm_cols = {_norm(c): c for c in sample.columns}
    text_candidates = [
        orig
        for norm, orig in norm_cols.items()
        if any(tok in norm for tok in ("relato", "descricao", "texto", "comentario"))
    ]

    return {
        "file": str(csv_path),
        "separator": sep,
        "columns": sample.columns,
        "has_free_text_column": len(text_candidates) > 0,
        "free_text_candidates": text_candidates,
        "expected_structured_found": {
            "company": any("fantasia" in k or "empresa" in k for k in norm_cols),
            "segment": any("segmento" in k for k in norm_cols),
            "state": any(k == "uf" or "estado" in k for k in norm_cols),
            "problem": any("problema" in k for k in norm_cols),
            "rating": any("nota" in k for k in norm_cols),
            "resolved": any("avaliacao" in k or "resolvid" in k or "situacao" in k for k in norm_cols),
        },
    }


def _find_col(columns: list[str], candidates: list[str]) -> str | None:
    norm_map = {_norm(c): c for c in columns}
    for cand in candidates:
        nc = _norm(cand)
        if nc in norm_map:
            return norm_map[nc]
    for cand in candidates:
        nc = _norm(cand)
        for nk, orig in norm_map.items():
            if nc in nk:
                return orig
    return None


def map_problem_to_aspect(problem_text: str | None, taxonomy: dict[str, Any]) -> str:
    """Mapeia Grupo Problema / Problema do Consumidor.gov.br para um aspecto canônico."""
    if not problem_text:
        return "outros"
    p_norm = _norm(problem_text)
    aspects = taxonomy.get("aspects", {})
    for aspect_key, cfg in aspects.items():
        for mapped in cfg.get("consumidor_gov_mapping", []):
            if _norm(mapped) in p_norm or p_norm in _norm(mapped):
                return aspect_key
        for kw in cfg.get("keywords", []):
            if _norm(kw) in p_norm:
                return aspect_key
    return "outros"


def ingest_consumidor_gov(
    input_path: Path,
    output_path: Path | None = None,
    mode: ExecutionMode = "portfolio",
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Ingere CSV(s) ou ZIP(s) do Consumidor.gov.br e agrega indicadores setoriais por período/UF/aspecto."""
    validate_dataset_license("consumidor_gov", mode=mode)
    taxonomy = load_taxonomy()

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        raw_items = sorted(input_path.glob("*")) if input_path.is_dir() else [input_path]
        csv_files: list[Path] = []
        for item in raw_items:
            if item.suffix.lower() == ".csv":
                csv_files.append(item)
            elif item.suffix.lower() == ".zip":
                with zipfile.ZipFile(item, "r") as zf:
                    for idx, info in enumerate(zf.infolist()):
                        if info.is_dir() or not info.filename.lower().endswith(".csv"):
                            continue
                        member_path = Path(info.filename)
                        if member_path.is_absolute() or ".." in member_path.parts:
                            raise ValueError(
                                f"Entrada insegura (Zip Slip) bloqueada no arquivo ZIP: {info.filename}"
                            )
                        safe_dest = (tmp_path / f"zip_{idx}_{member_path.name}").resolve()
                        if not safe_dest.is_relative_to(tmp_path.resolve()):
                            raise ValueError(
                                f"Destino fora do diretório temporário bloqueado: {info.filename}"
                            )
                        with zf.open(info, "r") as src, safe_dest.open("wb") as dst:
                            shutil.copyfileobj(src, dst)
                        csv_files.append(safe_dest)

        if not csv_files:
            raise FileNotFoundError(
                f"Nenhum arquivo CSV ou ZIP do Consumidor.gov.br encontrado em {input_path}"
            )

        return _ingest_consumidor_csv_list(csv_files, taxonomy, output_path)


def _ingest_consumidor_csv_list(
    csv_files: list[Path],
    taxonomy: dict[str, Any],
    output_path: Path | None,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    dictionary_report = inspect_consumidor_gov_dictionary(csv_files[0])
    sep = dictionary_report["separator"]

    frames: list[pl.DataFrame] = []
    for f in csv_files:
        df_raw = pl.read_csv(
            f,
            separator=sep,
            encoding="utf8-lossy",
            ignore_errors=True,
            infer_schema_length=5000,
        )
        cols = df_raw.columns
        c_company = _find_col(cols, ["Nome Fantasia", "Empresa", "company"])
        c_segment = _find_col(cols, ["Segmento de Mercado", "Segmento", "segment"])
        c_uf = _find_col(cols, ["UF", "Estado", "state"])
        c_group = _find_col(cols, ["Grupo Problema", "problem_group"])
        c_problem = _find_col(cols, ["Problema", "problem"])
        c_rating = _find_col(cols, ["Nota do Consumidor", "Nota", "rating"])
        c_resolved = _find_col(cols, ["Avaliação Reclamação", "Resolvida", "resolved"])
        c_date = _find_col(cols, ["Data Abertura", "Ano Abertura", "period", "created_at"])

        norm_df = pl.DataFrame(
            {
                "company": df_raw[c_company].cast(pl.Utf8).fill_null("Desconhecida")
                if c_company
                else pl.Series("company", ["Desconhecida"] * df_raw.height),
                "segment": df_raw[c_segment].cast(pl.Utf8).fill_null("Geral")
                if c_segment
                else pl.Series("segment", ["Geral"] * df_raw.height),
                "state": df_raw[c_uf].cast(pl.Utf8).fill_null("NA")
                if c_uf
                else pl.Series("state", ["NA"] * df_raw.height),
                "problem_group": df_raw[c_group].cast(pl.Utf8).fill_null("Outros")
                if c_group
                else pl.Series("problem_group", ["Outros"] * df_raw.height),
                "problem": df_raw[c_problem].cast(pl.Utf8).fill_null("Outros")
                if c_problem
                else pl.Series("problem", ["Outros"] * df_raw.height),
                "rating": df_raw[c_rating].cast(pl.Float64, strict=False)
                if c_rating
                else pl.Series("rating", [None] * df_raw.height, dtype=pl.Float64),
                "resolved_raw": df_raw[c_resolved].cast(pl.Utf8).fill_null("")
                if c_resolved
                else pl.Series("resolved_raw", [""] * df_raw.height),
                "period_raw": df_raw[c_date].cast(pl.Utf8).fill_null("2024-01")
                if c_date
                else pl.Series("period_raw", ["2024-01"] * df_raw.height),
            }
        )
        frames.append(norm_df)

    full = pl.concat(frames, how="vertical_relaxed")

    full = full.with_columns(
        pl.col("state").map_elements(map_uf_to_region, return_dtype=pl.Utf8).alias("region"),
        pl.concat_str([pl.col("problem_group"), pl.col("problem")], separator=" | ")
        .map_elements(lambda s: map_problem_to_aspect(s, taxonomy), return_dtype=pl.Utf8)
        .alias("mapped_aspect"),
        pl.col("resolved_raw")
        .str.to_lowercase()
        .str.contains(r"^resolv|sim|true|^1$")
        .cast(pl.Float64)
        .alias("is_resolved"),
        pl.col("period_raw").str.slice(0, 7).alias("period"),
    )

    summary = (
        full.group_by(["period", "segment", "company", "region", "mapped_aspect", "problem_group"])
        .agg(
            pl.len().alias("total_tickets"),
            pl.col("is_resolved").mean().round(4).alias("resolved_rate"),
            pl.col("rating").mean().round(2).alias("avg_rating"),
        )
        .sort(["period", "total_tickets"], descending=[False, True])
    )

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        summary.write_parquet(output_path)

    return summary, dictionary_report
