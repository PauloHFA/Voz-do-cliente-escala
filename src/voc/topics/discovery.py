"""Descoberta de temas sem gastar token por avaliação + nomeação de clusters via LLM."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl
from sklearn.cluster import MiniBatchKMeans
from sklearn.feature_extraction.text import TfidfVectorizer

from voc.config import load_taxonomy
from voc.utils.llm import LLMClient

PT_STOPWORDS: list[str] = [
    "a", "ao", "aos", "as", "com", "como", "da", "das", "de", "dela", "dele", "do",
    "dos", "e", "ela", "ele", "em", "era", "essa", "esse", "esta", "este", "eu",
    "foi", "ja", "já", "mas", "me", "meu", "minha", "muito", "na", "nas", "no",
    "nos", "o", "os", "ou", "para", "pela", "pelo", "por", "pra", "que", "se",
    "sem", "ser", "seu", "sua", "são", "sao", "tambem", "também", "te", "tem",
    "ter", "tive", "tudo", "um", "uma", "veio", "você", "voce", "the", "and",
    "for", "with", "this", "that", "was", "are", "have", "from", "very",
]


@dataclass
class TopicSummary:
    topic_id: int
    label: str
    suggested_aspect: str
    size: int
    top_terms: list[str]
    sample_texts: list[str]


class TopicModeler:
    """Agrupa textos via BERTopic (se instalado) ou TF-IDF + MiniBatchKMeans e nomeia via LLM."""

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        taxonomy: dict[str, Any] | None = None,
        llm_client: LLMClient | None = None,
        seed: int = 42,
    ) -> None:
        self.config = config or {}
        self.taxonomy = taxonomy or load_taxonomy()
        self.llm = llm_client or LLMClient()
        self.seed = seed
        self.backend_used: str = "tfidf_kmeans"

    def _fit_bertopic(self, texts: list[str]) -> tuple[list[int], dict[int, list[str]]]:
        from bertopic import BERTopic  # type: ignore[import-not-found]
        from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]

        emb_model_name = self.config.get(
            "embedding_model", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        )
        min_cluster_size = int(self.config.get("min_cluster_size", 25))
        emb_model = SentenceTransformer(emb_model_name)
        topic_model = BERTopic(
            embedding_model=emb_model,
            min_topic_size=min_cluster_size,
            calculate_probabilities=False,
            verbose=False,
        )
        topics, _ = topic_model.fit_transform(texts)
        top_terms: dict[int, list[str]] = {}
        n_terms = int(self.config.get("top_terms_per_topic", 8))
        for tid in sorted(set(topics)):
            if tid == -1:
                top_terms[tid] = ["outliers", "diversos"]
                continue
            words = topic_model.get_topic(tid) or []
            top_terms[tid] = [w for w, _ in words[:n_terms]]
        self.backend_used = "bertopic"
        return [int(t) for t in topics], top_terms

    def _fit_tfidf_kmeans(self, texts: list[str]) -> tuple[list[int], dict[int, list[str]]]:
        n_docs = len(texts)
        k_default = int(self.config.get("n_clusters_fallback", 10))
        k = max(2, min(k_default, max(2, n_docs // 15)))
        n_terms = int(self.config.get("top_terms_per_topic", 8))

        vectorizer = TfidfVectorizer(
            max_features=4000,
            ngram_range=(1, 2),
            min_df=2 if n_docs >= 20 else 1,
            stop_words=PT_STOPWORDS,
        )
        matrix = vectorizer.fit_transform(texts)
        if matrix.shape[1] == 0:
            return [0] * n_docs, {0: ["geral"]}

        kmeans = MiniBatchKMeans(
            n_clusters=k,
            random_state=self.seed,
            batch_size=min(1024, max(64, n_docs)),
            n_init="auto",
        )
        labels = kmeans.fit_predict(matrix)
        feature_names = np.array(vectorizer.get_feature_names_out())

        top_terms: dict[int, list[str]] = {}
        for tid in range(k):
            center = kmeans.cluster_centers_[tid]
            top_idx = np.argsort(center)[::-1][:n_terms]
            top_terms[tid] = [str(feature_names[i]) for i in top_idx if center[i] > 0]
            if not top_terms[tid]:
                top_terms[tid] = ["geral"]

        self.backend_used = "tfidf_kmeans"
        return [int(x) for x in labels], top_terms

    def _infer_aspect_from_terms(self, terms: list[str]) -> str:
        joined = " ".join(terms).lower()
        aspects = self.taxonomy.get("aspects", {})
        best_aspect = "outros"
        best_hits = 0
        for aspect_key, cfg in aspects.items():
            if aspect_key == "outros":
                continue
            hits = sum(1 for kw in cfg.get("keywords", []) if kw.lower() in joined)
            if hits > best_hits:
                best_hits = hits
                best_aspect = aspect_key
        return best_aspect

    def _name_cluster(
        self,
        topic_id: int,
        terms: list[str],
        samples: list[str],
    ) -> tuple[str, str]:
        suggested_aspect = self._infer_aspect_from_terms(terms)
        aspect_label = (
            self.taxonomy.get("aspects", {})
            .get(suggested_aspect, {})
            .get("label", "Experiência Geral")
        )
        fallback_label = f"{aspect_label}: {', '.join(terms[:3])}" if terms else f"Tema {topic_id}"
        fallback = {"label": fallback_label, "aspect": suggested_aspect}

        valid_aspects = list(self.taxonomy.get("aspects", {}).keys())
        system_prompt = (
            "Você é um especialista em Voice of Customer (VoC) em português do Brasil. "
            "Nomeie o cluster temático de forma curta (3 a 6 palavras) e associe-o a um dos "
            f"aspectos canônicos: {valid_aspects}. Responda APENAS em JSON com chaves "
            "'label' e 'aspect'."
        )
        user_prompt = (
            f"Termos principais do cluster #{topic_id}: {', '.join(terms)}\n"
            f"Exemplos anonimizados:\n" + "\n".join(f"- {s[:200]}" for s in samples)
        )
        resp = self.llm.complete_json(system_prompt, user_prompt, fallback_payload=fallback)
        label = str(resp.get("label") or fallback_label).strip()
        aspect = str(resp.get("aspect") or suggested_aspect).strip()
        if aspect not in valid_aspects:
            aspect = suggested_aspect
        return label, aspect

    def fit_transform(
        self, df: pl.DataFrame, text_col: str = "text_clean"
    ) -> tuple[pl.DataFrame, list[TopicSummary]]:
        """Descobre temas no DataFrame anonimizado e adiciona `topic_id` e `topic_label`."""
        texts = [str(t or "").strip() for t in df[text_col].to_list()]
        non_empty_mask = [len(t) >= 3 for t in texts]
        non_empty_texts = [t for t, ok in zip(texts, non_empty_mask, strict=False) if ok]

        if len(non_empty_texts) < 6:
            enriched = df.with_columns(
                pl.lit(0).cast(pl.Int64).alias("topic_id"),
                pl.lit("Tema Geral").alias("topic_label"),
            )
            return enriched, [
                TopicSummary(
                    topic_id=0,
                    label="Tema Geral",
                    suggested_aspect="outros",
                    size=df.height,
                    top_terms=["geral"],
                    sample_texts=non_empty_texts[:3],
                )
            ]

        desired_backend = str(self.config.get("backend", "auto")).lower()
        if desired_backend in ("bertopic", "auto"):
            try:
                sub_topics, top_terms = self._fit_bertopic(non_empty_texts)
            except Exception:
                sub_topics, top_terms = self._fit_tfidf_kmeans(non_empty_texts)
        else:
            sub_topics, top_terms = self._fit_tfidf_kmeans(non_empty_texts)

        # Reconstrói vetor completo de topic_id (-1 para textos vazios)
        full_topics: list[int] = []
        sub_iter = iter(sub_topics)
        for ok in non_empty_mask:
            full_topics.append(next(sub_iter) if ok else -1)

        n_samples = int(self.config.get("sample_docs_per_topic", 5))
        summaries: list[TopicSummary] = []
        label_map: dict[int, str] = {-1: "Sem comentário textual"}

        for tid in sorted(set(sub_topics)):
            cluster_texts = [t for t, cid in zip(non_empty_texts, sub_topics, strict=False) if cid == tid]
            samples = cluster_texts[:n_samples]
            terms = top_terms.get(tid, ["geral"])
            label, suggested_aspect = self._name_cluster(tid, terms, samples)
            label_map[tid] = label
            summaries.append(
                TopicSummary(
                    topic_id=tid,
                    label=label,
                    suggested_aspect=suggested_aspect,
                    size=len(cluster_texts),
                    top_terms=terms,
                    sample_texts=samples[:3],
                )
            )

        summaries.sort(key=lambda s: s.size, reverse=True)
        labels_col = [label_map.get(tid, f"Tema {tid}") for tid in full_topics]

        enriched = df.with_columns(
            pl.Series("topic_id", full_topics, dtype=pl.Int64),
            pl.Series("topic_label", labels_col, dtype=pl.Utf8),
        )
        return enriched, summaries
