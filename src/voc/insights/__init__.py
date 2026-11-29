"""Motor de tendências, anomalias, alertas e síntese de causas-raiz."""

from voc.insights.alerts import (
    detect_anomalies_and_alerts,
    extract_top_findings,
    synthesize_root_causes,
)

__all__ = [
    "detect_anomalies_and_alerts",
    "extract_top_findings",
    "synthesize_root_causes",
]
