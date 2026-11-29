"""Downloaders automatizados (com streaming) para bases abertas: Amazon 2023, Consumidor.gov e Olist."""

from __future__ import annotations

import gzip
import os
import subprocess
import zlib
from pathlib import Path
from typing import Any

import httpx

from voc.ingestion.licenses import validate_dataset_license

AMAZON_2023_BASE_URLS = [
    "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/review_categories/{category}.jsonl.gz",
    "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw/review_categories/{category}.jsonl.gz",
]

CONSUMIDOR_GOV_PUBLICACOES_URL = (
    "https://www.consumidor.gov.br/pages/publicacao/externo/publicacoes.json"
    "?indicadorTipoPublicacao=2&iDisplayStart=0&iDisplayLength=10"
)
CONSUMIDOR_GOV_PORTAL_URL = "https://www.consumidor.gov.br/pages/dadosabertos/externo/"


def download_amazon_2023_sample(
    output_jsonl: Path,
    category: str = "Gift_Cards",
    max_rows: int = 100_000,
    timeout: float = 60.0,
) -> dict[str, Any]:
    """Baixa apenas as primeiras `max_rows` linhas de uma categoria da Amazon Reviews 2023 via streaming.

    Evita baixar arquivos completos de vários gigabytes para testes de escala.
    """
    validate_dataset_license("amazon_2023", mode="benchmark")
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)

    last_error: Exception | None = None
    for template in AMAZON_2023_BASE_URLS:
        url = template.format(category=category)
        try:
            written = 0
            decompressor = zlib.decompressobj(16 + zlib.MAX_WBITS)
            buffer = b""
            with (
                httpx.Client(follow_redirects=True, timeout=timeout) as client,
                client.stream("GET", url) as resp,
                output_jsonl.open("wb") as out_fh,
            ):
                resp.raise_for_status()
                for chunk in resp.iter_bytes(chunk_size=65_536):
                    if not chunk:
                        continue
                    data = decompressor.decompress(chunk)
                    buffer += data
                    while b"\n" in buffer and written < max_rows:
                        line, buffer = buffer.split(b"\n", 1)
                        if line.strip():
                            out_fh.write(line + b"\n")
                            written += 1
                    if written >= max_rows:
                        break
                if written < max_rows and buffer.strip():
                    out_fh.write(buffer.strip() + b"\n")
                    written += 1

            return {
                "source": "amazon_2023",
                "category": category,
                "url": url,
                "rows_downloaded": written,
                "output_path": str(output_jsonl),
            }
        except Exception as exc:
            last_error = exc
            if output_jsonl.exists():
                output_jsonl.unlink(missing_ok=True)
            continue

    raise RuntimeError(
        f"Não foi possível baixar o recorte da Amazon 2023 ({category}): {last_error}"
    )


def download_consumidor_gov_latest(
    output_dir: Path,
    max_files: int = 1,
    timeout: float = 90.0,
) -> dict[str, Any]:
    """Consulta a listagem oficial de dados abertos do Consumidor.gov.br e baixa CSV/ZIP recentes."""
    import re

    validate_dataset_license("consumidor_gov", mode="portfolio")
    output_dir.mkdir(parents=True, exist_ok=True)

    headers = {
        "Referer": CONSUMIDOR_GOV_PORTAL_URL,
        "X-Requested-With": "XMLHttpRequest",
        "User-Agent": "voc-escala/0.1.0",
    }

    try:
        with httpx.Client(follow_redirects=True, timeout=timeout, headers=headers) as client:
            resp = client.get(CONSUMIDOR_GOV_PUBLICACOES_URL)
            resp.raise_for_status()
            payload = resp.json()
            rows = payload.get("aaData", payload.get("data", [])) if isinstance(payload, dict) else []

            urls: list[str] = []
            for row in rows:
                row_str = str(row)
                for match in re.findall(r'href=["\']([^"\']+)["\']', row_str, re.I):
                    if match.startswith("/"):
                        match = f"https://www.consumidor.gov.br{match}"
                    urls.append(match)

            if not urls:
                raise RuntimeError("Nenhum link de arquivo encontrado na resposta do portal.")

            downloaded: list[str] = []
            for idx, url in enumerate(urls[:max_files]):
                name = Path(url.split("?")[0]).name or f"consumidor_gov_{idx + 1}.zip"
                if not (name.lower().endswith(".csv") or name.lower().endswith(".zip")):
                    name += ".zip"
                dest = output_dir / name
                with client.stream("GET", url) as dl:
                    dl.raise_for_status()
                    with dest.open("wb") as fh:
                        for chunk in dl.iter_bytes(chunk_size=131_072):
                            fh.write(chunk)
                downloaded.append(str(dest))

        return {
            "source": "consumidor_gov",
            "files_downloaded": downloaded,
            "portal_url": CONSUMIDOR_GOV_PORTAL_URL,
        }
    except Exception as exc:
        raise RuntimeError(
            f"Portal Consumidor.gov.br indisponível ou lento no momento ({exc}). "
            f"Baixe manualmente o CSV/ZIP em {CONSUMIDOR_GOV_PORTAL_URL} "
            f"e salve em {output_dir} (o conector suporta .csv e .zip diretamente)."
        ) from exc


def download_olist_kaggle(output_dir: Path) -> dict[str, Any]:
    """Baixa o dataset Olist via Kaggle CLI/API caso as credenciais estejam configuradas."""
    validate_dataset_license("olist", mode="portfolio")
    output_dir.mkdir(parents=True, exist_ok=True)

    has_creds = (
        (Path.home() / ".kaggle" / "kaggle.json").exists()
        or (bool(os.environ.get("KAGGLE_USERNAME")) and bool(os.environ.get("KAGGLE_KEY")))
    )
    if not has_creds:
        raise RuntimeError(
            "Credenciais do Kaggle não encontradas (~/.kaggle/kaggle.json ou KAGGLE_USERNAME/KAGGLE_KEY). "
            "Baixe manualmente 'olistbr/brazilian-ecommerce' no Kaggle e extraia em data/raw/olist/."
        )

    subprocess.run(
        [
            "kaggle",
            "datasets",
            "download",
            "-d",
            "olistbr/brazilian-ecommerce",
            "-p",
            str(output_dir),
            "--unzip",
        ],
        check=True,
    )
    csvs = sorted(str(p) for p in output_dir.glob("*.csv"))
    return {"source": "olist", "files": csvs}


def compress_jsonl_to_gz(input_jsonl: Path, output_gz: Path) -> Path:
    """Utilitário auxiliar para compactar recorte JSONL."""
    with input_jsonl.open("rb") as src, gzip.open(output_gz, "wb") as dst:
        dst.write(src.read())
    return output_gz
