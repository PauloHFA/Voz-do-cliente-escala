"""Exportação executiva e disparo de alertas para Webhook (Slack / Teams / Discord / HTTP JSON)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx

from voc.schemas import AlertEvent


def export_alerts_markdown(
    alerts: list[AlertEvent],
    output_md: Path,
    sample_bias_disclaimer: str = "",
) -> Path:
    """Gera boletim executivo em Markdown com alertas priorizados e evidências anonimizadas."""
    output_md.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Boletim de Alertas e Causas-Raiz — Voz do Cliente em Escala",
        "",
    ]
    if sample_bias_disclaimer:
        lines.extend([f"> **Nota metodológica:** {sample_bias_disclaimer}", ""])

    if not alerts:
        lines.append("Nenhum alerta anômalo detectado acima dos limiares configurados.")
    else:
        for alert in alerts:
            lines.extend(
                [
                    f"## [{alert.severity.upper()}] {alert.headline}",
                    f"- **ID:** `{alert.alert_id}` | **Período:** `{alert.period}` | "
                    f"**Recorte:** `{alert.dimension_type}={alert.dimension_value}`",
                    f"- **Volume negativo:** `{alert.current_negative_volume}` "
                    f"(média base: `{alert.baseline_avg_volume:.1f}`, variação: `+{alert.pct_change * 100:.1f}%`, "
                    f"z-score: `{alert.zscore:.2f}`)",
                    f"- **Causa-raiz:** {alert.root_cause_summary}",
                ]
            )
            if alert.sample_evidence:
                lines.append("- **Amostras anonimizadas:**")
                for quote in alert.sample_evidence[:3]:
                    lines.append(f"  - *“{quote}”*")
            lines.append("")

    output_md.write_text("\n".join(lines), encoding="utf-8")
    return output_md


def dispatch_alerts_webhook(
    alerts: list[AlertEvent],
    webhook_url: str,
    min_severity: str = "media",
    timeout: float = 15.0,
) -> dict[str, Any]:
    """Envia alertas filtrados por severidade para um endpoint Webhook JSON (Slack/Teams/custom)."""
    rank = {"baixa": 1, "media": 2, "alta": 3}
    min_rank = rank.get(min_severity.lower(), 2)
    selected = [a for a in alerts if rank.get(a.severity, 1) >= min_rank]

    if not selected:
        return {"sent": 0, "status": "no_matching_alerts"}

    summary_lines = [
        f"• [{a.severity.upper()}] {a.headline} — {a.root_cause_summary}" for a in selected[:10]
    ]
    payload = {
        "text": "🚨 *Voz do Cliente em Escala — Alertas Detectados*\n" + "\n".join(summary_lines),
        "alerts_count": len(selected),
        "alerts": [a.model_dump() for a in selected],
    }
    with httpx.Client(timeout=timeout) as client:
        resp = client.post(webhook_url, json=payload)
        resp.raise_for_status()
        status_code = resp.status_code

    return {"sent": len(selected), "status_code": status_code}
