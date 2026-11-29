"""Classificação ABSA híbrida (modelo leve em lote + fallback LLM por confiança/sarcasmo)."""

from voc.classification.hybrid_absa import HybridABSAClassifier

__all__ = ["HybridABSAClassifier"]
