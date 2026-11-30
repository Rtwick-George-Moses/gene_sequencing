"""Karlin-Altschul statistics: bit scores and E-values."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .extend import Scoring

__all__ = ["KarlinAltschul", "for_scoring"]


@dataclass(frozen=True, slots=True)
class KarlinAltschul:
    """Statistical parameters for a scoring system."""

    lambda_: float
    k: float

    def bit_score(self, raw: int) -> float:
        return (self.lambda_ * raw - math.log(self.k)) / math.log(2)

    def raw_score(self, bits: float) -> int:
        """Smallest raw score worth at least ``bits``."""
        return math.ceil((bits * math.log(2) + math.log(self.k)) / self.lambda_)

    def evalue(self, raw: int, query_length: int, database_length: int) -> float:
        """Expected number of chance hits scoring at least ``raw``."""
        return self.k * query_length * database_length * math.exp(-self.lambda_ * raw)


# Gapped parameters for BLASTN's default scoring (reward 2, penalty -3, gaps 5/2),
# as tabulated by NCBI BLAST. Other scoring systems need explicit parameters.
_PRESETS: dict[tuple[int, int, int, int], KarlinAltschul] = {
    (2, -3, 5, 2): KarlinAltschul(lambda_=0.625, k=0.41),
}


def for_scoring(scoring: Scoring) -> KarlinAltschul:
    key = (scoring.reward, scoring.penalty, scoring.gap_open, scoring.gap_extend)
    try:
        return _PRESETS[key]
    except KeyError:
        raise ValueError(
            f"no built-in statistics for scoring {key}; pass karlin=KarlinAltschul(...)"
        ) from None
