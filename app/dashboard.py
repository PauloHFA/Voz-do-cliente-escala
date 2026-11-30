"""Painel Analítico e de Alertas — Voz do Cliente em Escala (Streamlit + Plotly)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import polars as pl
import streamlit as st

from voc.config import get_project_root, load_taxonomy

st.set_page_config(
    page_title="Voz do Cliente em Escala — VoC",
    page_icon="📊",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def _load_json(path_str: str, mtime: float) -> Any:
    _ = mtime
    path = Path(path_str)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def _load_parquet(path_str: str, mtime: float) -> pl.DataFrame:
    _ = mtime
    return pl.read_parquet(path_str)


def _cached_json(path: Path) -> Any:
    if not path.exists():
        return None
    return _load_json(str(path), path.stat().st_mtime)


def _cached_parquet(path: Path) -> pl.DataFrame | None:
    if not path.exists():
        return None
    return _load_parquet(str(path), path.stat().st_mtime)


def main() -> None:
    root = get_project_root()
    processed_dir = root / "data" / "processed"
    taxonomy = load_taxonomy(root)
    aspect_labels = {
        k: v.get("label", k) for k, v in taxonomy.get("aspects", {}).items()
    }

    st.title("Voz do Cliente em Escala (VoC)")
    st.caption(
        "Pipeline híbrido de descoberta de temas, sentimento por aspecto (ABSA), "
        "causas-raiz, tendências setoriais e alertas automáticos."
    )

    reviews_file = processed_dir / "reviews_enriched.parquet"
    if not reviews_file.exists():
        st.warning(
            "Nenhum artefato processado encontrado em `data/processed/`. "
            "Execute `uv run voc demo` (ou `uv run voc run`) no terminal para gerar os dados do painel."
        )
        st.stop()

    meta = _cached_json(processed_dir / "run_metadata.json") or {}
    findings = _cached_json(processed_dir / "findings.json") or []
    alerts = _cached_json(processed_dir / "alerts.json") or []
    topics = _cached_json(processed_dir / "topics.json") or []
    eval_report = _cached_json(processed_dir / "evaluation_report.json")
    cost_bench = _cached_json(processed_dir / "cost_benchmark.json")
    vol_bench = _cached_json(processed_dir / "volume_benchmark.json")

    df = _cached_parquet(reviews_file)
    assert df is not None
    consumidor_file = processed_dir / "consumidor_gov_summary.parquet"
    consumidor_df = _cached_parquet(consumidor_file)

    # Aviso obrigatório de viés de amostra (RNF-05) e governança de licenças
    disclaimer = meta.get(
        "sample_bias_disclaimer",
        "Aviso de viés de amostra: quem avalia tende a estar muito satisfeito ou muito insatisfeito.",
    )
    licenses_str = ", ".join(meta.get("licenses", ["Não informada"]))
    st.info(
        f"**Nota Metodológica (Viés de Amostra):** {disclaimer}\n\n"
        f"**Fontes e Licenças desta execução:** {licenses_str} · "
        f"**LGPD:** {meta.get('pii_entities_redacted', 0):,} ocorrências de PII mascaradas antes do modelo e publicação."
    )

    # Filtros laterais
    with st.sidebar:
        st.header("Filtros")
        regions = ["Todas"] + sorted(df["region"].unique().to_list())
        sel_region = st.selectbox("Região", regions)

        aspects_avail = ["Todos"] + sorted(df["aspect"].unique().to_list())
        sel_aspect = st.selectbox(
            "Aspecto",
            aspects_avail,
            format_func=lambda x: "Todos" if x == "Todos" else aspect_labels.get(x, x),
        )

        sentiments_avail = ["Todos", "negativo", "neutro", "positivo"]
        sel_sent = st.selectbox("Sentimento Textual", sentiments_avail)

    filtered = df
    if sel_region != "Todas":
        filtered = filtered.filter(pl.col("region") == sel_region)
    if sel_aspect != "Todos":
        filtered = filtered.filter(pl.col("aspect") == sel_aspect)
    if sel_sent != "Todos":
        filtered = filtered.filter(pl.col("sentiment") == sel_sent)

    # KPIs globais
    total_n = filtered.height
    neg_pct = (
        float((filtered["sentiment"] == "negativo").mean() * 100) if total_n > 0 else 0.0
    )
    mismatch_cnt = (
        int(filtered["rating_text_mismatch"].sum()) if total_n > 0 else 0
    )
    llm_ratio = float(filtered["routed_to_llm"].mean() * 100) if total_n > 0 else 0.0

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Avaliações (filtro)", f"{total_n:,}")
    k2.metric("Sentimento Negativo (texto)", f"{neg_pct:.1f}%")
    k3.metric("Divergência Nota × Texto", f"{mismatch_cnt:,}")
    k4.metric("Roteadas para LLM", f"{llm_ratio:.1f}%")
    k5.metric("Alertas Detectados", f"{len(alerts)}")

    tabs = st.tabs(
        [
            "1. Visão Executiva & 3 Achados",
            "2. Aspectos, Temas & Nota × Texto",
            "3. Alertas & Causas-Raiz",
            "4. Contexto Setorial (Consumidor.gov)",
            "5. Qualidade (Golden Set) & Custos",
        ]
    )

    # --- ABA 1: VISÃO EXECUTIVA & 3 ACHADOS REAIS ---
    with tabs[0]:
        st.subheader("Principais Achados Reais")
        if findings:
            cols = st.columns(len(findings))
            for idx, f in enumerate(findings):
                with cols[idx]:
                    st.markdown(f"### {idx + 1}. {f['title']}")
                    st.metric("Indicador-chave", f["metric"])
                    st.write(f["description"])
                    if f.get("root_cause"):
                        st.markdown(f"**Causa-raiz:** {f['root_cause']}")
                    if f.get("evidence"):
                        with st.expander("Evidências anonimizadas"):
                            for ev_txt in f["evidence"]:
                                st.caption(f"“{ev_txt}”")
        else:
            st.info("Nenhum achado gerado nesta execução.")

        st.divider()
        st.subheader("Evolução Semanal por Sentimento Textual")
        if total_n > 0:
            trend_df = (
                filtered.with_columns(pl.col("created_at").dt.strftime("%G-W%V").alias("semana"))
                .group_by(["semana", "sentiment"])
                .agg(pl.len().alias("avaliacoes"))
                .sort("semana")
                .to_pandas()
            )
            fig_trend = px.line(
                trend_df,
                x="semana",
                y="avaliacoes",
                color="sentiment",
                markers=True,
                color_discrete_map={
                    "negativo": "#d62728",
                    "neutro": "#7f7f7f",
                    "positivo": "#2ca02c",
                },
            )
            st.plotly_chart(fig_trend, use_container_width=True)

    # --- ABA 2: ASPECTOS, TEMAS & DIVERGÊNCIA NOTA x TEXTO ---
    with tabs[1]:
        c_left, c_right = st.columns(2)
        with c_left:
            st.subheader("Sentimento Textual por Aspecto")
            if total_n > 0:
                asp_df = (
                    filtered.group_by(["aspect", "sentiment"])
                    .agg(pl.len().alias("total"))
                    .to_pandas()
                )
                asp_df["aspect_label"] = asp_df["aspect"].map(lambda x: aspect_labels.get(x, x))
                fig_asp = px.bar(
                    asp_df,
                    x="aspect_label",
                    y="total",
                    color="sentiment",
                    barmode="stack",
                    color_discrete_map={
                        "negativo": "#d62728",
                        "neutro": "#7f7f7f",
                        "positivo": "#2ca02c",
                    },
                )
                st.plotly_chart(fig_asp, use_container_width=True)

        with c_right:
            st.subheader("Separação de Sinais: Nota Numérica × Sentimento Textual")
            if total_n > 0:
                mat = (
                    filtered.group_by(["rating", "sentiment"])
                    .agg(pl.len().alias("qtd"))
                    .to_pandas()
                )
                fig_mat = px.density_heatmap(
                    mat,
                    x="sentiment",
                    y="rating",
                    z="qtd",
                    text_auto=True,
                    color_continuous_scale="Blues",
                )
                st.plotly_chart(fig_mat, use_container_width=True)

        st.subheader("Exemplos de Discordância (Nota Alta com Texto Negativo)")
        hidden = filtered.filter(pl.col("mismatch_type") == "nota_alta_texto_negativo")
        if hidden.height > 0:
            st.dataframe(
                hidden.select(
                    ["review_id", "rating", "aspect", "sentiment", "region", "text_clean"]
                )
                .head(15)
                .to_pandas(),
                use_container_width=True,
            )
        else:
            st.caption("Sem ocorrências de nota alta com texto negativo no recorte atual.")

        st.subheader("Temas Descobertos (Clustering sem custo de LLM por avaliação)")
        if topics:
            st.dataframe(
                pd.DataFrame(topics)[["topic_id", "label", "suggested_aspect", "size", "top_terms"]],
                use_container_width=True,
            )

    # --- ABA 3: ALERTAS & CAUSAS-RAIZ ---
    with tabs[2]:
        st.subheader("Alertas de Anomalia (Disparos Temporais e Regionais)")
        if not alerts:
            st.success("Nenhum disparo anômalo acima dos limiares configurados.")
        else:
            for a in alerts:
                sev_icon = "🔴" if a["severity"] == "alta" else ("🟠" if a["severity"] == "media" else "🟡")
                with st.expander(f"{sev_icon} [{a['severity'].upper()}] {a['headline']}", expanded=True):
                    ac1, ac2, ac3, ac4 = st.columns(4)
                    ac1.metric("Período", a["period"])
                    ac2.metric("Volume Negativo", a["current_negative_volume"])
                    ac3.metric("Variação vs. Base", f"+{a['pct_change'] * 100:.1f}%")
                    ac4.metric("Z-Score", f"{a['zscore']:.2f}")
                    if a.get("root_cause_summary"):
                        st.markdown(f"**Síntese de Causa-Raiz:** {a['root_cause_summary']}")
                    if a.get("sample_evidence"):
                        st.markdown("**Amostras anonimizadas:**")
                        for s in a["sample_evidence"][:3]:
                            st.caption(f"• {s}")

    # --- ABA 4: CONTEXTO SETORIAL (CONSUMIDOR.GOV.BR) ---
    with tabs[3]:
        st.subheader("Indicadores Setoriais — Consumidor.gov.br (Senacon)")
        if consumidor_df is None or consumidor_df.height == 0:
            st.info(
                "Base do Consumidor.gov.br não carregada. Execute `uv run voc ingest-consumidor` "
                "ou `uv run voc demo` para popular o contexto setorial."
            )
        else:
            cdf = consumidor_df.to_pandas()
            c1, c2 = st.columns(2)
            with c1:
                by_asp = (
                    cdf.groupby("mapped_aspect", as_index=False)["total_tickets"]
                    .sum()
                    .sort_values("total_tickets", ascending=False)
                )
                by_asp["aspecto"] = by_asp["mapped_aspect"].map(lambda x: aspect_labels.get(x, x))
                fig_c1 = px.bar(
                    by_asp,
                    x="aspecto",
                    y="total_tickets",
                    title="Volume de Atendimentos por Aspecto Mapeado",
                )
                st.plotly_chart(fig_c1, use_container_width=True)
            with c2:
                # Média ponderada por volume de tickets para evitar viés de grupos pequenos
                cdf_w = cdf.assign(
                    _res_w=cdf["resolved_rate"].fillna(0) * cdf["total_tickets"],
                    _rat_w=cdf["avg_rating"].fillna(0) * cdf["total_tickets"],
                    _rat_n=cdf["avg_rating"].notna().astype(int) * cdf["total_tickets"],
                )
                by_seg = cdf_w.groupby("segment", as_index=False).agg(
                    total_tickets=("total_tickets", "sum"),
                    _res_w=("_res_w", "sum"),
                    _rat_w=("_rat_w", "sum"),
                    _rat_n=("_rat_n", "sum"),
                )
                by_seg["resolved_rate"] = by_seg["_res_w"] / by_seg["total_tickets"].clip(lower=1)
                by_seg["avg_rating"] = by_seg["_rat_w"] / by_seg["_rat_n"].clip(lower=1)
                fig_c2 = px.scatter(
                    by_seg,
                    x="resolved_rate",
                    y="avg_rating",
                    size="total_tickets",
                    color="segment",
                    title="Taxa de Resolução vs. Nota Média por Segmento (Ponderado)",
                )
                st.plotly_chart(fig_c2, use_container_width=True)
            st.dataframe(cdf.head(30), use_container_width=True)

    # --- ABA 5: QUALIDADE (GOLDEN SET), CUSTOS E ESCALA ---
    with tabs[4]:
        st.subheader("Qualidade no Conjunto de Ouro (~500 avaliações)")
        if eval_report:
            asp_m = eval_report["aspect_metrics"]
            sent_m = eval_report["sentiment_metrics"]
            sarc = eval_report.get("sarcasm_slice", {})
            mm = eval_report.get("rating_text_mismatch_slice", {})

            q1, q2, q3, q4 = st.columns(4)
            q1.metric("Cohen's Kappa (Aspecto)", f"{asp_m['kappa']:.3f}")
            q2.metric("F1 Ponderado (Aspecto)", f"{asp_m['weighted_f1']:.3f}")
            q3.metric("Cohen's Kappa (Sentimento)", f"{sent_m['kappa']:.3f}")
            q4.metric(
                "Acurácia Sarcasmo/Gírias",
                f"{sarc['sentiment']['weighted_f1']:.3f} (n={sarc['count']})"
                if sarc.get("count", 0) > 0
                else "N/A",
            )

            st.markdown("**Detalhamento por Aspecto (Precisão, Recall, F1, Kappa)**")
            st.dataframe(pd.DataFrame(asp_m["per_class"]), use_container_width=True)

            if mm.get("count", 0) > 0:
                st.caption(
                    f"Fatia de discordância Nota × Texto: {mm['count']} casos no Golden Set · "
                    f"Acurácia de sentimento textual = {mm['sentiment_accuracy_on_mismatch'] * 100:.1f}%."
                )
        else:
            st.info("Relatório do conjunto de ouro não disponível nesta execução.")

        st.divider()
        st.subheader("Benchmark de Custos (Amostra 10k → Projeção 1 Milhão)")
        if cost_bench:
            b1, b2, b3, b4 = st.columns(4)
            cost_red = cost_bench.get("cost_reduction_pct", cost_bench["token_reduction_pct"])
            b1.metric(
                "Economia (Tokens / USD)",
                f"-{cost_bench['token_reduction_pct']:.1f}% / -{cost_red:.1f}%",
            )
            b2.metric("Fallback LLM", f"{cost_bench['llm_fallback_ratio'] * 100:.1f}%")
            b3.metric(
                "Custo Híbrido (1M reviews)",
                f"US$ {cost_bench['projected_1m_hybrid_cost_usd']:,.2f}",
            )
            b4.metric(
                "Baseline LLM Puro (1M reviews)",
                f"US$ {cost_bench['projected_1m_pure_llm_cost_usd']:,.2f}",
            )

            comp_df = pd.DataFrame(
                [
                    {
                        "Arquitetura": "Pipeline Híbrido",
                        "Tokens (1M)": cost_bench["projected_1m_hybrid_tokens"],
                        "Custo USD (1M)": cost_bench["projected_1m_hybrid_cost_usd"],
                    },
                    {
                        "Arquitetura": "LLM Puro (1-a-1)",
                        "Tokens (1M)": cost_bench["projected_1m_pure_llm_tokens"],
                        "Custo USD (1M)": cost_bench["projected_1m_pure_llm_cost_usd"],
                    },
                ]
            )
            fig_cost = px.bar(
                comp_df,
                x="Arquitetura",
                y="Custo USD (1M)",
                color="Arquitetura",
                text_auto=".2f",
                title="Custo Projetado para 1 Milhão de Avaliações (USD)",
            )
            st.plotly_chart(fig_cost, use_container_width=True)

        if vol_bench:
            st.subheader("Teste de Volume / Escala em Chunks")
            st.json(vol_bench)


if __name__ == "__main__":
    main()
