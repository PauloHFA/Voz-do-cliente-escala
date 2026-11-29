"""Carregamento centralizado de configurações YAML e variáveis de ambiente."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class EnvSettings(BaseSettings):
    """Variáveis de ambiente carregadas de .env ou do sistema."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_provider: str = Field(default="disabled", alias="VOC_LLM_PROVIDER")
    llm_model: str = Field(default="ollama/llama3.1:8b", alias="VOC_LLM_MODEL")
    ollama_api_base: str = Field(default="http://localhost:11434", alias="OLLAMA_API_BASE")
    confidence_threshold: float | None = Field(default=None, alias="VOC_CONFIDENCE_THRESHOLD")
    llm_input_cost_per_1m: float = Field(default=0.15, alias="VOC_LLM_INPUT_COST_PER_1M")
    llm_output_cost_per_1m: float = Field(default=0.60, alias="VOC_LLM_OUTPUT_COST_PER_1M")
    data_dir: str = Field(default="data", alias="VOC_DATA_DIR")


def get_project_root() -> Path:
    """Retorna a raiz do projeto (onde está configs/)."""
    cwd = Path.cwd()
    if (cwd / "configs" / "pipeline.yaml").exists():
        return cwd
    # fallback relativo ao pacote src/voc/config.py
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "configs" / "pipeline.yaml").exists():
        return candidate
    return cwd


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def load_pipeline_config(root: Path | None = None) -> dict[str, Any]:
    base = root or get_project_root()
    cfg = load_yaml(base / "configs" / "pipeline.yaml")
    env = EnvSettings()
    if env.confidence_threshold is not None:
        cfg.setdefault("classification", {})["confidence_threshold"] = env.confidence_threshold
    return cfg


def load_taxonomy(root: Path | None = None) -> dict[str, Any]:
    base = root or get_project_root()
    return load_yaml(base / "configs" / "taxonomy.yaml")


def load_licenses(root: Path | None = None) -> dict[str, Any]:
    base = root or get_project_root()
    return load_yaml(base / "configs" / "data_licenses.yaml")


UF_TO_REGION: dict[str, str] = {
    # Norte
    "AC": "Norte",
    "AP": "Norte",
    "AM": "Norte",
    "PA": "Norte",
    "RO": "Norte",
    "RR": "Norte",
    "TO": "Norte",
    # Nordeste
    "AL": "Nordeste",
    "BA": "Nordeste",
    "CE": "Nordeste",
    "MA": "Nordeste",
    "PB": "Nordeste",
    "PE": "Nordeste",
    "PI": "Nordeste",
    "RN": "Nordeste",
    "SE": "Nordeste",
    # Centro-Oeste
    "DF": "Centro-Oeste",
    "GO": "Centro-Oeste",
    "MT": "Centro-Oeste",
    "MS": "Centro-Oeste",
    # Sudeste
    "ES": "Sudeste",
    "MG": "Sudeste",
    "RJ": "Sudeste",
    "SP": "Sudeste",
    # Sul
    "PR": "Sul",
    "RS": "Sul",
    "SC": "Sul",
}


def map_uf_to_region(uf: str | None) -> str:
    if not uf:
        return "Desconhecida"
    return UF_TO_REGION.get(uf.strip().upper(), "Desconhecida")
