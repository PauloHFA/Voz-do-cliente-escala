"""Conector de ingestão em streaming para Amazon Reviews 2023 (teste de escala/volume)."""

from __future__ import annotations

import gzip
import json
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import polars as pl
import pyarrow.parquet as pq

from voc.ingestion.licenses import validate_dataset_license
from voc.schemas import CANONICAL_REVIEW_COLUMNS, ExecutionMode


def iter_amazon_chunks(
    jsonl_path: Path,
    chunk_size: int = 50_000,
    max_rows: int = 250_000,
    category: str = "amazon_sample",
    mode: ExecutionMode = "benchmark",
) -> Iterator[pl.DataFrame]:
    """Lê arquivos JSONL ou JSONL.GZ da Amazon Reviews 2023 em chunks controlados."""
    license_meta = validate_dataset_license("amazon_2023", mode=mode)
    opener = gzip.open if jsonl_path.suffix == ".gz" else open

    rows: list[dict] = []
    total_read = 0

    with opener(jsonl_path, "rt", encoding="utf-8", errors="replace") as fh:
        for idx, line in enumerate(fh):
            if total_read >= max_rows:
                break
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue

            ts_ms = rec.get("timestamp")
            if isinstance(ts_ms, (int, float)) and ts_ms > 0:
                dt = datetime.fromtimestamp(ts_ms / 1000.0, tz=UTC).replace(tzinfo=None)
            else:
                dt = datetime(2023, 1, 1)

            title = str(rec.get("title") or "").strip()
            body = str(rec.get("text") or "").strip()
            full_text = f"{title}. {body}".strip(". ") if title and body else (body or title)

            rows.append(
                {
                    "review_id": f"amz_{rec.get('asin', 'unk')}_{idx}",
                    "source": "amazon_2023",
                    "license": license_meta["license"],
                    "created_at": dt,
                    "state": "US",
                    "region": "Internacional",
                    "category": category,
                    "company": "Amazon Marketplace",
                    "rating": float(rec.get("rating")) if rec.get("rating") is not None else None,
                    "text_raw": full_text,
                    "language": "en",
                }
            )
            total_read += 1

            if len(rows) >= chunk_size:
                yield pl.DataFrame(rows).select(CANONICAL_REVIEW_COLUMNS)
                rows = []

    if rows:
        yield pl.DataFrame(rows).select(CANONICAL_REVIEW_COLUMNS)


def ingest_amazon_sample(
    jsonl_path: Path,
    output_path: Path,
    max_rows: int = 250_000,
    chunk_size: int = 50_000,
    category: str = "amazon_sample",
    mode: ExecutionMode = "benchmark",
) -> int:
    """Converte recorte da Amazon Reviews 2023 para Parquet canônico em streaming (RAM constante)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer: pq.ParquetWriter | None = None
    total_written = 0

    try:
        for chunk in iter_amazon_chunks(
            jsonl_path=jsonl_path,
            chunk_size=chunk_size,
            max_rows=max_rows,
            category=category,
            mode=mode,
        ):
            table = chunk.to_arrow()
            if writer is None:
                writer = pq.ParquetWriter(output_path, table.schema)
            writer.write_table(table)
            total_written += chunk.height
    finally:
        if writer is not None:
            writer.close()

    if total_written == 0:
        raise ValueError(f"Nenhum registro válido encontrado em {jsonl_path}")

    return total_written
