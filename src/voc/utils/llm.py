"""Camada agnóstica de LLM (LiteLLM / Ollama / Modo Offline) com guarda LGPD e telemetria."""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from typing import Any

import httpx

from voc.config import EnvSettings
from voc.privacy.pii import PIIScrubber

logger = logging.getLogger(__name__)


@dataclass
class TokenTracker:
    calls: int = 0
    failed_calls: int = 0
    simulated_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    input_cost_per_1m: float = 0.15
    output_cost_per_1m: float = 0.60

    def record(self, input_tokens: int, output_tokens: int, *, simulated: bool = False) -> None:
        self.calls += 1
        if simulated:
            self.simulated_calls += 1
        self.input_tokens += max(0, int(input_tokens))
        self.output_tokens += max(0, int(output_tokens))

    def record_failure(self) -> None:
        self.failed_calls += 1

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def estimated_cost_usd(self) -> float:
        return (self.input_tokens / 1_000_000) * self.input_cost_per_1m + (
            self.output_tokens / 1_000_000
        ) * self.output_cost_per_1m


def estimate_tokens(text: str) -> int:
    """Estimativa conservadora (~4 chars/token em PT-BR)."""
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4.0))


class LLMClient:
    """Cliente unificado para LLM com bloqueio obrigatório de PII não anonimizado."""

    def __init__(
        self,
        env: EnvSettings | None = None,
        scrubber: PIIScrubber | None = None,
        block_on_pii: bool = True,
    ) -> None:
        self.env = env or EnvSettings()
        self.scrubber = scrubber or PIIScrubber()
        self.block_on_pii = block_on_pii
        self._http_client: httpx.Client | None = None
        self.tracker = TokenTracker(
            input_cost_per_1m=self.env.llm_input_cost_per_1m,
            output_cost_per_1m=self.env.llm_output_cost_per_1m,
        )

    def _get_http_client(self) -> httpx.Client:
        if self._http_client is None or self._http_client.is_closed:
            self._http_client = httpx.Client(timeout=120.0)
        return self._http_client

    def close(self) -> None:
        if self._http_client is not None and not self._http_client.is_closed:
            self._http_client.close()

    @property
    def enabled(self) -> bool:
        return self.env.llm_provider.lower() not in ("disabled", "none", "offline", "")

    def check_connection(self) -> dict[str, Any]:
        """Testa conectividade básica com o provedor LLM configurado."""
        if not self.enabled:
            return {
                "status": "disabled",
                "provider": self.env.llm_provider,
                "model": self.env.llm_model,
            }
        if self.env.llm_provider.lower() == "ollama":
            url = f"{self.env.ollama_api_base.rstrip('/')}/api/tags"
            resp = self._get_http_client().get(url, timeout=10.0)
            resp.raise_for_status()
            models = [m.get("name") for m in resp.json().get("models", [])]
            target = self.env.llm_model.removeprefix("ollama/")
            return {
                "status": "ok",
                "provider": "ollama",
                "model": target,
                "model_available": target in models,
                "installed_models": models,
            }
        probe = self.complete_json(
            system_prompt="Responda apenas em JSON com {'ok': true}.",
            user_prompt="ping",
            fallback_payload={"ok": False},
        )
        return {
            "status": "ok" if probe.get("ok") else "fallback",
            "provider": self.env.llm_provider,
            "model": self.env.llm_model,
        }

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        fallback_payload: dict[str, Any],
        json_schema: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Executa chamada estruturada em JSON com guarda LGPD; usa fallback se offline ou em erro."""
        if self.block_on_pii:
            self.scrubber.assert_safe_for_llm(user_prompt)

        in_est = estimate_tokens(system_prompt) + estimate_tokens(user_prompt)

        if not self.enabled:
            out_est = estimate_tokens(json.dumps(fallback_payload, ensure_ascii=False))
            self.tracker.record(in_est, out_est, simulated=True)
            return fallback_payload

        provider = self.env.llm_provider.lower()
        try:
            if provider == "ollama":
                return self._call_ollama_json(
                    system_prompt, user_prompt, in_est, fallback_payload, json_schema=json_schema
                )
            return self._call_litellm_json(system_prompt, user_prompt, in_est, fallback_payload)
        except Exception as exc:
            self.tracker.record_failure()
            logger.warning(
                "Falha na chamada LLM (%s / %s): %s. Aplicando fallback determinístico.",
                provider,
                self.env.llm_model,
                exc,
            )
            return fallback_payload

    def _call_ollama_json(
        self,
        system_prompt: str,
        user_prompt: str,
        in_est: int,
        fallback_payload: dict[str, Any],
        json_schema: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        model_name = self.env.llm_model.removeprefix("ollama/")
        url = f"{self.env.ollama_api_base.rstrip('/')}/api/chat"
        fmt: Any = json_schema or {
            "type": "object",
            "properties": {k: {} for k in fallback_payload},
            "required": list(fallback_payload.keys()),
        }
        payload = {
            "model": model_name,
            "format": fmt,
            "stream": False,
            "think": False,
            "options": {"temperature": 0.0},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        resp = self._get_http_client().post(url, json=payload)
        resp.raise_for_status()
        data = resp.json()
        content = data.get("message", {}).get("content", "")
        in_tok = int(data.get("prompt_eval_count") or in_est)
        out_tok = int(data.get("eval_count") or estimate_tokens(content))
        self.tracker.record(in_tok, out_tok)
        parsed = json.loads(content)
        if not isinstance(parsed, dict):
            self.tracker.record_failure()
            return fallback_payload
        return parsed

    def _call_litellm_json(
        self,
        system_prompt: str,
        user_prompt: str,
        in_est: int,
        fallback_payload: dict[str, Any],
    ) -> dict[str, Any]:
        import litellm  # type: ignore[import-not-found]

        resp = litellm.completion(
            model=self.env.llm_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            response_format={"type": "json_object"},
            temperature=0.0,
        )
        content = resp.choices[0].message.content or "{}"
        usage = getattr(resp, "usage", None)
        in_tok = int(getattr(usage, "prompt_tokens", None) or in_est)
        out_tok = int(getattr(usage, "completion_tokens", None) or estimate_tokens(content))
        self.tracker.record(in_tok, out_tok)
        parsed = json.loads(content)
        if not isinstance(parsed, dict):
            self.tracker.record_failure()
            return fallback_payload
        return parsed
