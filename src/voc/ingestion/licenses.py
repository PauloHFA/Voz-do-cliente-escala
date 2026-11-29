"""Governança e validação automática de licenças de dados."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from voc.config import load_licenses
from voc.schemas import ExecutionMode


class LicenseComplianceError(RuntimeError):
    """Disparado quando uma base não comercial tenta rodar em modo produção."""


def validate_dataset_license(
    source_key: str,
    mode: ExecutionMode = "portfolio",
    root: Path | None = None,
) -> dict[str, Any]:
    """Valida se a fonte pode ser usada no modo de execução solicitado."""
    manifest = load_licenses(root)
    datasets = manifest.get("datasets", {})
    if source_key not in datasets:
        raise LicenseComplianceError(
            f"Fonte '{source_key}' não cadastrada em configs/data_licenses.yaml. "
            "Documente a licença antes de ingerir."
        )

    meta = datasets[source_key]
    if mode == "production" and not meta.get("commercial_use_allowed", False):
        raise LicenseComplianceError(
            f"BLOQUEADO POR LICENÇA: a base '{meta.get('name', source_key)}' possui licença "
            f"'{meta.get('license')}' (commercial_use_allowed=false) e NÃO pode ser usada "
            "em modo 'production'. Use apenas dados proprietários do cliente."
        )
    return meta
