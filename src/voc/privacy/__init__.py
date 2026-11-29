"""Privacidade (LGPD) e separação de sinais."""

from voc.privacy.pii import PIIScrubber, ScrubResult, UnredactedPIIError
from voc.privacy.signals import compute_signal_divergence, rating_to_signal

__all__ = [
    "PIIScrubber",
    "ScrubResult",
    "UnredactedPIIError",
    "compute_signal_divergence",
    "rating_to_signal",
]
