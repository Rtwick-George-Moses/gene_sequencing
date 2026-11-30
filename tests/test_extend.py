import numpy as np
import pytest
from conftest import mutate, random_dna

from shoot.extend import (
    Scoring,
    _smith_waterman,
    gapped_align,
    pad_sequence,
    to_indices,
    ungapped_extend,
)

SCORING = Scoring()


def naive_sw(q, s, sc=SCORING):
    """Plain affine-gap Smith-Waterman (Gotoh), best score only."""
    neg = -(10**9)
    o, e = sc.gap_open + sc.gap_extend, sc.gap_extend
    H = [[0] * (len(s) + 1) for _ in range(len(q) + 1)]
    E = [[neg] * (len(s) + 1) for _ in range(len(q) + 1)]
    F = [[neg] * (len(s) + 1) for _ in range(len(q) + 1)]
    best = 0
    for i in range(1, len(q) + 1):
        for j in range(1, len(s) + 1):
            E[i][j] = max(H[i][j - 1] - o, E[i][j - 1] - e)
            F[i][j] = max(H[i - 1][j] - o, F[i - 1][j] - e)
            m = sc.reward if q[i - 1] == s[j - 1] else sc.penalty
            H[i][j] = max(0, H[i - 1][j - 1] + m, E[i][j], F[i][j])
            best = max(best, H[i][j])
    return best


@pytest.mark.parametrize("trial", range(8))
def test_smith_waterman_matches_naive(rng, trial):
    a = random_dna(rng, 40)
    b = mutate(rng, a, 0.2) + random_dna(rng, 5)
    h, _, _ = _smith_waterman(to_indices(a), to_indices(b), SCORING)
    assert int(np.max(h)) == naive_sw(a, b)


def test_gapped_alignment_reports_consistent_counts(rng):
    a = random_dna(rng, 200)
    b = random_dna(rng, 100) + mutate(rng, a, 0.1) + random_dna(rng, 100)
    aln = gapped_align(to_indices(a), to_indices(b), np.array([0, len(a), 100, 300]), SCORING)
    assert aln is not None
    assert aln.score == naive_sw(a, b)
    assert aln.identities + aln.mismatches <= aln.length
    rescored = (
        aln.identities * SCORING.reward
        + aln.mismatches * SCORING.penalty
        - aln.gap_opens * SCORING.gap_open
        - (aln.length - aln.identities - aln.mismatches) * SCORING.gap_extend
    )
    assert rescored == aln.score


def test_ungapped_extends_exact_copy(rng):
    core = random_dna(rng, 60)
    q = random_dna(rng, 30) + core + random_dna(rng, 30)
    s = random_dna(rng, 50) + core + random_dna(rng, 50)
    hsps = ungapped_extend(
        to_indices(q), pad_sequence(to_indices(s)), np.array([[40, 60]]), 11, SCORING
    )
    qs, qe, ss, _, score = hsps[0]
    assert qs <= 30 and qe >= 90 and ss - qs == 20
    assert score >= 60 * SCORING.reward
