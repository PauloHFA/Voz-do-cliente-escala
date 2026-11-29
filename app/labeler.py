"""Mini-app Streamlit para rotulagem rápida e padronizada do Conjunto de Ouro (500 avaliações)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from voc.config import get_project_root, load_taxonomy

st.set_page_config(
    page_title="Rotulador Golden Set — Voz do Cliente",
    page_icon="🏷️",
    layout="wide",
)


def main() -> None:
    root = get_project_root()
    taxonomy = load_taxonomy(root)
    aspects = list(taxonomy.get("aspects", {}).keys())
    aspect_labels = {k: v.get("label", k) for k, v in taxonomy.get("aspects", {}).items()}
    sentiments = ["positivo", "neutro", "negativo"]

    st.title("Rotulador do Conjunto de Ouro (Golden Set)")
    st.caption(
        "Interface dedicada para rotular/revisar as ~500 avaliações anonimizadas conforme docs/ANNOTATION_GUIDE.md."
    )

    default_csv = root / "data" / "golden_set" / "golden_set_500.csv"
    csv_input = st.sidebar.text_input("Arquivo CSV do Golden Set", value=str(default_csv))
    csv_path = Path(csv_input)

    if not csv_path.exists():
        st.warning(
            f"Arquivo `{csv_path}` não encontrado. Gere a amostra estratificada primeiro com:\n\n"
            "`uv run voc golden-sample --input-parquet data/interim/olist_canonical.parquet`"
        )
        st.stop()

    df = pd.read_csv(csv_path, keep_default_na=False)
    for col in [
        "true_aspect",
        "true_secondary_aspects",
        "true_sentiment",
        "is_sarcasm_or_slang",
        "notes",
    ]:
        if col not in df.columns:
            df[col] = ""

    labeled_mask = (df["true_aspect"].astype(str).str.strip() != "") & (
        df["true_sentiment"].astype(str).str.strip() != ""
    )
    done_cnt = int(labeled_mask.sum())
    total_cnt = len(df)

    st.progress(done_cnt / max(1, total_cnt), text=f"Progresso: {done_cnt} / {total_cnt} rotuladas")

    only_unlabeled = st.sidebar.checkbox("Mostrar apenas pendentes", value=True)
    candidate_indices = df.index[~labeled_mask].tolist() if only_unlabeled else df.index.tolist()

    if not candidate_indices:
        st.success("Todas as avaliações deste arquivo já estão rotuladas!")
        st.dataframe(df.head(30), use_container_width=True)
        st.stop()

    if "labeler_pos" not in st.session_state:
        st.session_state.labeler_pos = 0
    pos = min(st.session_state.labeler_pos, len(candidate_indices) - 1)
    row_idx = candidate_indices[pos]
    row = df.loc[row_idx]

    c_nav1, c_nav2, c_nav3 = st.columns([1, 2, 1])
    with c_nav1:
        if st.button("⬅️ Anterior", disabled=pos <= 0):
            st.session_state.labeler_pos = max(0, pos - 1)
            st.rerun()
    with c_nav2:
        st.markdown(
            f"**Item {pos + 1} de {len(candidate_indices)}** · `review_id`: `{row['review_id']}` · "
            f"**Nota original:** `{row['rating']}` *(apenas referência — avalie só o texto!)*"
        )
    with c_nav3:
        if st.button("Próximo ➡️", disabled=pos >= len(candidate_indices) - 1):
            st.session_state.labeler_pos = min(len(candidate_indices) - 1, pos + 1)
            st.rerun()

    st.info(f"**Comentário anonimizado:**\n\n{row['text_clean']}")

    with st.form("label_form", clear_on_submit=False):
        col1, col2 = st.columns(2)
        with col1:
            curr_asp = str(row["true_aspect"]).strip()
            asp_idx = aspects.index(curr_asp) if curr_asp in aspects else 0
            sel_aspect = st.selectbox(
                "Aspecto Principal",
                aspects,
                index=asp_idx,
                format_func=lambda x: f"{aspect_labels.get(x, x)} ({x})",
            )
            curr_sec = [
                x.strip()
                for x in str(row["true_secondary_aspects"]).split(";")
                if x.strip() in aspects
            ]
            sec_aspects = st.multiselect(
                "Aspectos Secundários (opcional)",
                [a for a in aspects if a != sel_aspect],
                default=[a for a in curr_sec if a != sel_aspect],
            )
        with col2:
            curr_sent = str(row["true_sentiment"]).strip()
            sent_idx = sentiments.index(curr_sent) if curr_sent in sentiments else 2
            sel_sentiment = st.radio(
                "Sentimento EXCLUSIVO do texto",
                sentiments,
                index=sent_idx,
                horizontal=True,
            )
            curr_sarc = str(row["is_sarcasm_or_slang"]).strip() in ("1", "True", "true")
            is_sarcasm = st.checkbox("Contém sarcasmo, ironia ou gíria PT-BR?", value=curr_sarc)
            notes = st.text_input("Observações (opcional)", value=str(row["notes"]))

        submitted = st.form_submit_button("💾 Salvar e avançar", type="primary")
        if submitted:
            df.at[row_idx, "true_aspect"] = sel_aspect
            df.at[row_idx, "true_secondary_aspects"] = ";".join(sec_aspects)
            df.at[row_idx, "true_sentiment"] = sel_sentiment
            df.at[row_idx, "is_sarcasm_or_slang"] = 1 if is_sarcasm else 0
            df.at[row_idx, "notes"] = notes
            df.to_csv(csv_path, index=False)
            if not only_unlabeled:
                st.session_state.labeler_pos = min(len(candidate_indices) - 1, pos + 1)
            st.toast(f"Salvo: {row['review_id']} ({sel_aspect} / {sel_sentiment})")
            st.rerun()


if __name__ == "__main__":
    main()
