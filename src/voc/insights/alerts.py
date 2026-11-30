"""Detecção de anomalias temporais/regionais, síntese de causa-raiz via LLM e 3 achados reais."""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
import polars as pl

from voc.config import load_taxonomy
from voc.schemas import AlertEvent
from voc.utils.llm import LLMClient


def _period_expr(freq: str) -> pl.Expr:
    if freq.upper().startswith("M"):
        return pl.col("created_at").dt.strftime("%Y-%m").alias("period")
    return pl.col("created_at").dt.strftime("%G-W%V").alias("period")


def detect_anomalies_and_alerts(
    df: pl.DataFrame,
    config: dict[str, Any] | None = None,
    taxonomy: dict[str, Any] | None = None,
) -> list[AlertEvent]:
    """Detecta disparos de sentimento negativo por aspecto em recortes regionais e de categoria."""
    cfg = config or {}
    tax = taxonomy or load_taxonomy()
    aspect_labels = {k: v.get("label", k) for k, v in tax.get("aspects", {}).items()}

    freq = str(cfg.get("period_freq", "W"))
    baseline_windows = int(cfg.get("baseline_windows", 4))
    min_vol = int(cfg.get("min_volume_threshold", 10))
    pct_thresh = float(cfg.get("pct_increase_threshold", 0.35))
    z_thresh = float(cfg.get("zscore_threshold", 1.8))

    if df.height == 0 or "created_at" not in df.columns:
        return []

    df_with_period = df.with_columns(_period_expr(freq))
    all_periods = sorted(
        p for p in df_with_period["period"].unique().to_list() if p is not None
    )
    if len(all_periods) < 3:
        return []

    neg_df = df_with_period.filter(pl.col("sentiment") == "negativo").with_columns(
        pl.lit("Geral").alias("_overall")
    )
    if neg_df.height == 0:
        return []

    recent_periods = all_periods[-2:]
    alerts: list[AlertEvent] = []
    alert_idx = 0

    for dim_col, dim_type in [
        ("region", "region"),
        ("category", "category"),
        ("_overall", "overall"),
    ]:
        if dim_col not in neg_df.columns:
            continue

        grouped = (
            neg_df.group_by(["period", dim_col, "aspect"])
            .agg(pl.len().alias("neg_vol"))
            .sort(["period"])
        )

        # Combinações únicas de (dimensão, aspecto)
        combos = grouped.select([dim_col, "aspect"]).unique().iter_rows()
        for dim_val, aspect in combos:
            sub = grouped.filter((pl.col(dim_col) == dim_val) & (pl.col("aspect") == aspect))
            counts_by_period = {
                r["period"]: int(r["neg_vol"]) for r in sub.iter_rows(named=True)
            }
            series = [counts_by_period.get(p, 0) for p in all_periods]

            # Verifica as últimas janelas recentes contra linha de base anterior
            for p_idx in range(len(all_periods) - len(recent_periods), len(all_periods)):
                start_base = max(0, p_idx - baseline_windows)
                base_vals = series[start_base:p_idx]
                if len(base_vals) < 2:
                    continue

                curr = series[p_idx]
                if curr < min_vol:
                    continue

                mean_base = float(np.mean(base_vals))
                std_base = float(np.std(base_vals))
                if mean_base <= 0:
                    continue

                pct_change = (curr - mean_base) / mean_base
                zscore = (curr - mean_base) / max(std_base, 1.0)

                if pct_change >= pct_thresh and zscore >= z_thresh:
                    period_str = all_periods[p_idx]
                    samples = (
                        neg_df.filter(
                            (pl.col("period") == period_str)
                            & (pl.col(dim_col) == dim_val)
                            & (pl.col("aspect") == aspect)
                        )["text_clean"]
                        .head(5)
                        .to_list()
                    )
                    aspect_name = aspect_labels.get(aspect, aspect)
                    severity = (
                        "alta"
                        if (pct_change >= 0.60 or zscore >= 3.0)
                        else ("media" if pct_change >= 0.45 else "baixa")
                    )
                    alert_idx += 1
                    alerts.append(
                        AlertEvent(
                            alert_id=f"ALT-{alert_idx:03d}",
                            period=period_str,
                            dimension_type=dim_type,
                            dimension_value=str(dim_val),
                            aspect=str(aspect),
                            current_negative_volume=curr,
                            baseline_avg_volume=round(mean_base, 2),
                            pct_change=round(pct_change, 4),
                            zscore=round(zscore, 2),
                            severity=severity,
                            headline=(
                                f"Reclamações de {aspect_name} em {dim_val} "
                                f"subiram {pct_change * 100:.0f}% em {period_str} "
                                f"({curr} vs. média {mean_base:.1f})"
                            ),
                            sample_evidence=[str(s) for s in samples],
                        )
                    )

    # Deduplica mantendo o pico mais recente/forte por (dimensão, valor, aspecto)
    best_by_key: dict[tuple[str, str, str], AlertEvent] = {}
    for a in alerts:
        key = (a.dimension_type, a.dimension_value, a.aspect)
        prev = best_by_key.get(key)
        if prev is None or a.pct_change > prev.pct_change:
            best_by_key[key] = a

    final_alerts = sorted(
        best_by_key.values(), key=lambda x: (x.pct_change, x.current_negative_volume), reverse=True
    )
    return final_alerts


def synthesize_root_causes(
    alerts: list[AlertEvent],
    llm_client: LLMClient | None = None,
) -> list[AlertEvent]:
    """Usa o LLM (sobre amostras anonimizadas) para explicar causa-raiz e o que mudou."""
    llm = llm_client or LLMClient()
    enriched: list[AlertEvent] = []

    for alert in alerts:
        # Extrai termos mais frequentes nas amostras como fallback determinístico
        words = [
            w.strip(".,!?;:()[]\"'").lower()
            for s in alert.sample_evidence
            for w in s.split()
            if len(w.strip(".,!?;:()[]\"'")) >= 5
        ]
        top_words = [w for w, _ in Counter(words).most_common(4)]
        fallback_summary = (
            f"Aumento de {alert.pct_change * 100:.0f}% nas menções negativas sobre "
            f"'{alert.aspect}' em {alert.dimension_value} ({alert.period}). "
            f"Os relatos apontam recorrência de: {', '.join(top_words) or 'falha operacional'}."
        )

        system_prompt = (
            "Você é um analista sênior de Experiência do Cliente (VoC). "
            "Resuma em 2 frases objetivas a provável causa-raiz e o que mudou no período "
            "com base apenas nas avaliações anonimizadas. Responda em JSON com chave 'root_cause'."
        )
        user_prompt = (
            f"Alerta: {alert.headline}\n"
            f"Amostras anonimizadas:\n"
            + "\n".join(f"- {s[:240]}" for s in alert.sample_evidence[:5])
        )
        resp = llm.complete_json(
            system_prompt, user_prompt, fallback_payload={"root_cause": fallback_summary}
        )
        alert.root_cause_summary = str(resp.get("root_cause") or fallback_summary).strip()
        enriched.append(alert)

    return enriched


def extract_top_findings(
    df: pl.DataFrame,
    alerts: list[AlertEvent],
    consumidor_df: pl.DataFrame | None = None,
    taxonomy: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Extrai exatamente 3 achados reais com evidências anonimizadas para o painel executivo."""
    tax = taxonomy or load_taxonomy()
    aspect_labels = {k: v.get("label", k) for k, v in tax.get("aspects", {}).items()}
    findings: list[dict[str, Any]] = []

    # Achado 1: Alerta de anomalia mais crítico (ou aspecto mais negativo)
    if alerts:
        top_alert = alerts[0]
        findings.append(
            {
                "title": f"Disparo Regional/Temporal: {aspect_labels.get(top_alert.aspect, top_alert.aspect)}",
                "metric": f"+{top_alert.pct_change * 100:.0f}% ({top_alert.dimension_value})",
                "description": top_alert.headline,
                "root_cause": top_alert.root_cause_summary,
                "evidence": top_alert.sample_evidence[:3],
            }
        )
    else:
        neg_by_asp = (
            df.filter(pl.col("sentiment") == "negativo")
            .group_by("aspect")
            .agg(pl.len().alias("cnt"))
            .sort("cnt", descending=True)
        )
        if neg_by_asp.height > 0:
            top_a = neg_by_asp["aspect"][0]
            top_c = int(neg_by_asp["cnt"][0])
            ev = (
                df.filter((pl.col("aspect") == top_a) & (pl.col("sentiment") == "negativo"))[
                    "text_clean"
                ]
                .head(3)
                .to_list()
            )
            findings.append(
                {
                    "title": f"Principal Ofensor: {aspect_labels.get(top_a, top_a)}",
                    "metric": f"{top_c:,} menções negativas",
                    "description": "Aspecto líder em volume de feedbacks negativos no período analisado.",
                    "root_cause": "Concentração de relatos críticos ligados a falhas recorrentes neste tema.",
                    "evidence": [str(x) for x in ev],
                }
            )

    # Achado 2: Discordância Nota × Texto (Detratores Ocultos com nota 4 ou 5)
    hidden_detractors = df.filter(pl.col("mismatch_type") == "nota_alta_texto_negativo")
    high_rating_total = max(1, df.filter(pl.col("rating") >= 4.0).height)
    hidden_pct = (hidden_detractors.height / high_rating_total) * 100.0
    hidden_ev = hidden_detractors["text_clean"].head(3).to_list()
    findings.append(
        {
            "title": "Detratores Ocultos (Nota Alta com Texto Negativo)",
            "metric": f"{hidden_detractors.height:,} casos ({hidden_pct:.1f}% das notas 4–5)",
            "description": (
                "Clientes atribuíram nota 4 ou 5, mas relataram problemas explícitos no texto "
                "(ex.: atrasos, defeito ou ironia) que passariam despercebidos olhando só a estrela."
            ),
            "root_cause": (
                "Tratar nota e texto como sinais independentes revela insatisfação latente e "
                "sarcasmo antes que virem cancelamento ou reclamação formal."
            ),
            "evidence": [str(x) for x in hidden_ev],
        }
    )

    # Achado 3: Contexto Setorial (Consumidor.gov.br) com média ponderada por volume de tickets
    if consumidor_df is not None and consumidor_df.height > 0:
        sec_top = (
            consumidor_df.group_by("mapped_aspect")
            .agg(
                pl.col("total_tickets").sum().alias("tickets"),
                (
                    (pl.col("resolved_rate") * pl.col("total_tickets")).sum()
                    / pl.col("total_tickets").sum()
                ).alias("res_rate"),
            )
            .sort("tickets", descending=True)
        )
        top_sec_asp = sec_top["mapped_aspect"][0]
        top_sec_tickets = int(sec_top["tickets"][0])
        top_sec_res = float(sec_top["res_rate"][0] or 0.0) * 100.0
        findings.append(
            {
                "title": f"Pressão Setorial (Consumidor.gov.br): {aspect_labels.get(top_sec_asp, top_sec_asp)}",
                "metric": f"{top_sec_tickets:,} tickets · {top_sec_res:.1f}% resolução",
                "description": (
                    f"No benchmark setorial do Consumidor.gov.br, '{aspect_labels.get(top_sec_asp, top_sec_asp)}' "
                    "lidera o volume de conflitos formalizados, confirmando tendência estrutural do mercado."
                ),
                "root_cause": (
                    "Cruzar os textos internos com indicadores setoriais diferencia falhas internas "
                    "isoladas de gargalos sistêmicos de logística ou atendimento do setor."
                ),
                "evidence": [],
            }
        )
    else:
        sarc_cnt = int(df["is_sarcasm_suspected"].sum())
        sarc_ev = df.filter(pl.col("is_sarcasm_suspected"))["text_clean"].head(3).to_list()
        findings.append(
            {
                "title": "Sarcasmo e Gírias PT-BR Roteados ao LLM",
                "metric": f"{sarc_cnt:,} ocorrências detectadas",
                "description": (
                    "Avaliações com ironia e expressões coloquiais em português exigem roteamento "
                    "específico para evitar falsos positivos de sentimento."
                ),
                "root_cause": "O roteador híbrido isola estes casos para o LLM sem encarecer o restante do lote.",
                "evidence": [str(x) for x in sarc_ev],
            }
        )

    return findings[:3]
