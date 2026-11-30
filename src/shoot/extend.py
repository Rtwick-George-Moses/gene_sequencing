"""Turn seed hits into scored local alignments (ungapped X-drop, then gapped)."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial
from typing import Final

import jax
import jax.numpy as jnp
import numpy as np

__all__ = [
    "MARGIN",
    "Alignment",
    "Scoring",
    "gapped_align",
    "pad_sequence",
    "to_indices",
    "ungapped_extend",
]

_UNKNOWN: Final = 4  # base index for N and other non-ACGT letters
_PAD: Final = 5  # base index for positions outside the sequence
_PAD_SCORE: Final = -10_000
_NEG: Final = -(10**8)

#: Padding added to both ends of a sequence before ungapped extension.
MARGIN: Final = 512


@dataclass(frozen=True, slots=True)
class Scoring:
    """Nucleotide scores. A gap of length ``L`` costs ``gap_open + gap_extend * L``."""

    reward: int = 2
    penalty: int = -3
    gap_open: int = 5
    gap_extend: int = 2

    def __post_init__(self) -> None:
        if self.reward <= 0 or self.penalty >= 0:
            raise ValueError("reward must be positive and penalty negative")
        if self.gap_open < 0 or self.gap_extend <= 0:
            raise ValueError("gap_open must be >= 0 and gap_extend > 0")


@dataclass(frozen=True, slots=True)
class Alignment:
    """A local alignment. Coordinates are 0-based and half-open."""

    q_start: int
    q_end: int
    s_start: int
    s_end: int
    score: int
    length: int
    identities: int
    mismatches: int
    gap_opens: int


def to_indices(sequence: str) -> np.ndarray:
    """Map ACGT to 0..3 and anything else to an 'unknown' index, for scoring."""
    lut = np.full(256, _UNKNOWN, dtype=np.int32)
    for i, base in enumerate("ACGT"):
        lut[ord(base)] = lut[ord(base.lower())] = i
    return lut[np.frombuffer(sequence.encode("ascii"), dtype=np.uint8)]


def _pair_scores(a: jax.Array, b: jax.Array, scoring: Scoring) -> jax.Array:
    match = (a == b) & (a < _UNKNOWN)
    score = jnp.where(match, scoring.reward, scoring.penalty)
    return jnp.where((a == _PAD) | (b == _PAD), _PAD_SCORE, score)


# ---------------------------------------------------------------- ungapped


@partial(jax.jit, static_argnames="xdrop")
def _xdrop(scores: jax.Array, xdrop: int) -> tuple[jax.Array, jax.Array]:
    """Best (score, length) over each row's prefixes, stopping ``xdrop`` below the best."""
    cum = jnp.cumsum(scores, axis=1)
    best_so_far = jax.lax.cummax(jnp.maximum(cum, 0), axis=1)
    alive = jnp.cumprod(cum >= best_so_far - xdrop, axis=1).astype(bool)
    masked = jnp.where(alive, cum, _NEG)
    best = jnp.maximum(masked.max(axis=1), 0)
    length = jnp.where(best > 0, jnp.argmax(masked, axis=1) + 1, 0)
    return best, length


@partial(jax.jit, static_argnames=("word", "reach", "scoring", "xdrop"))
def _ungapped_batch(q, s, seeds, word, reach, scoring, xdrop):
    steps = jnp.arange(reach)
    qp, sp = seeds[:, :1], seeds[:, 1:]  # positions in the padded arrays
    right = _pair_scores(q[qp + word + steps], s[sp + word + steps], scoring)
    left = _pair_scores(q[qp - 1 - steps], s[sp - 1 - steps], scoring)
    r_best, r_len = _xdrop(right, xdrop)
    l_best, l_len = _xdrop(left, xdrop)
    seed_score = _pair_scores(q[qp + jnp.arange(word)], s[sp + jnp.arange(word)], scoring).sum(
        axis=1
    )
    return seed_score + l_best + r_best, l_len, r_len


def pad_sequence(indices: np.ndarray) -> jax.Array:
    """Pad a scoring-index array by :data:`MARGIN` on each side, ready for extension."""
    return jnp.asarray(np.pad(indices, MARGIN, constant_values=_PAD))


def ungapped_extend(
    query: np.ndarray,
    subject: jax.Array,
    seeds: np.ndarray,
    word: int,
    scoring: Scoring,
    *,
    xdrop: int = 20,
    reach: int = 256,
    batch: int = 4096,
) -> np.ndarray:
    """Extend each seed along its diagonal, at most ``reach`` bases each way.

    ``subject`` must come from :func:`pad_sequence`, so it can be padded once and reused.
    Returns unique rows of ``(q_start, q_end, s_start, s_end, score)``, half-open.
    """
    if word + reach > MARGIN:
        raise ValueError(f"word + reach must be <= {MARGIN}")
    if len(seeds) == 0:
        return np.zeros((0, 5), dtype=np.int64)
    q = pad_sequence(np.pad(query, (0, _bucket(len(query)) - len(query)), constant_values=_PAD))
    rows = []
    for start in range(0, len(seeds), batch):
        chunk = seeds[start : start + batch]
        padded = np.full((batch, 2), MARGIN, dtype=np.int32)
        padded[: len(chunk)] = chunk + MARGIN
        score, l_len, r_len = map(
            np.asarray,
            _ungapped_batch(q, subject, jnp.asarray(padded), word, reach, scoring, xdrop),
        )
        n = len(chunk)
        l_len, r_len = l_len[:n], r_len[:n]
        rows.append(
            np.stack(
                [
                    chunk[:, 0] - l_len,
                    chunk[:, 0] + word + r_len,
                    chunk[:, 1] - l_len,
                    chunk[:, 1] + word + r_len,
                    score[:n],
                ],
                axis=1,
            )
        )
    return np.unique(np.concatenate(rows).astype(np.int64), axis=0)


# ---------------------------------------------------------------- gapped


@partial(jax.jit, static_argnames="scoring")
def _smith_waterman(q: jax.Array, s: jax.Array, scoring: Scoring):
    """Affine-gap local alignment matrices ``(H, E, F)``, rows = query, each row vectorised."""
    n_cols = s.shape[0] + 1
    open_ = scoring.gap_open + scoring.gap_extend
    ext = scoring.gap_extend
    cols = jnp.arange(n_cols)

    def row(carry, q_base):
        h_prev, f_prev = carry
        f = jnp.maximum(h_prev - open_, f_prev - ext).at[0].set(_NEG)
        diag = h_prev[:-1] + _pair_scores(q_base, s, scoring)
        h0 = jnp.concatenate([jnp.zeros(1, jnp.int32), jnp.maximum(jnp.maximum(diag, f[1:]), 0)])
        # Horizontal gaps: E[j] = max_{k<j} H0[k] - gap_open - gap_extend * (j - k).
        best = jax.lax.cummax(h0 + ext * cols)
        e = jnp.concatenate(
            [jnp.full(1, _NEG, jnp.int32), best[:-1] - scoring.gap_open - ext * cols[1:]]
        )
        h = jnp.maximum(h0, e)
        return (h, f), (h, e, f)

    init = (jnp.zeros(n_cols, jnp.int32), jnp.full(n_cols, _NEG, jnp.int32))
    _, (h, e, f) = jax.lax.scan(row, init, q)
    top = jnp.zeros((1, n_cols), jnp.int32)
    neg = jnp.full((1, n_cols), _NEG, jnp.int32)
    return jnp.concatenate([top, h]), jnp.concatenate([neg, e]), jnp.concatenate([neg, f])


def _bucket(n: int) -> int:
    """Round ``n`` up to one of a few sizes (<= 12.5% waste) so JAX compiles each shape once."""
    step = max(64, 1 << max(0, (n - 1).bit_length() - 3))
    return -(-n // step) * step


def _traceback(h, e, f, q, s, scoring: Scoring) -> Alignment | None:
    i, j = np.unravel_index(np.argmax(h), h.shape)
    score = int(h[i, j])
    if score <= 0:
        return None
    q_end, s_end = int(i), int(j)
    open_ = scoring.gap_open + scoring.gap_extend
    state, length, identities, mismatches, gap_opens = "H", 0, 0, 0, 0
    while True:
        if state == "H":
            if h[i, j] == 0:
                break
            match = q[i - 1] == s[j - 1] and q[i - 1] < _UNKNOWN
            if h[i, j] == h[i - 1, j - 1] + (scoring.reward if match else scoring.penalty):
                identities += match
                mismatches += not match
                i, j = i - 1, j - 1
                length += 1
            elif h[i, j] == e[i, j]:
                state = "E"
                gap_opens += 1
            else:
                state = "F"
                gap_opens += 1
        elif state == "E":  # gap in the query: consume a subject base
            state = "H" if e[i, j] == h[i, j - 1] - open_ else "E"
            j -= 1
            length += 1
        else:  # gap in the subject: consume a query base
            state = "H" if f[i, j] == h[i - 1, j] - open_ else "F"
            i -= 1
            length += 1
    return Alignment(
        int(i), q_end, int(j), s_end, score, length, int(identities), mismatches, gap_opens
    )


def gapped_align(
    query: np.ndarray,
    subject: np.ndarray,
    hsp: np.ndarray,
    scoring: Scoring,
    *,
    pad: int = 128,
    max_region: int = 8192,
) -> Alignment | None:
    """Best local alignment near an ungapped hit.

    Aligns inside a box reaching ``pad`` bases past the hit, then re-centres the box on the
    alignment until it keeps ``pad`` bases of slack on every side (or reaches ``max_region``).
    """
    qs, qe, ss, se = (int(v) for v in hsp[:4])
    box = _clip((qs - pad, qe + pad, ss - pad, se + pad), len(query), len(subject))
    while True:
        q_lo, q_hi, s_lo, s_hi = box
        q_reg, s_reg = query[q_lo:q_hi], subject[s_lo:s_hi]
        rows, cols = _bucket(len(q_reg)), _bucket(len(s_reg))
        q_in = np.pad(q_reg, (0, rows - len(q_reg)), constant_values=_PAD)
        s_in = np.pad(s_reg, (0, cols - len(s_reg)), constant_values=_PAD)
        h, e, f = map(np.asarray, _smith_waterman(jnp.asarray(q_in), jnp.asarray(s_in), scoring))
        aln = _traceback(h, e, f, q_in, s_in, scoring)
        if aln is None:
            return None
        aln = replace(
            aln,
            q_start=aln.q_start + q_lo,
            q_end=aln.q_end + q_lo,
            s_start=aln.s_start + s_lo,
            s_end=aln.s_end + s_lo,
        )
        wanted = _clip(
            (aln.q_start - pad, aln.q_end + pad, aln.s_start - pad, aln.s_end + pad),
            len(query),
            len(subject),
        )
        grown = (
            min(box[0], wanted[0]),
            max(box[1], wanted[1]),
            min(box[2], wanted[2]),
            max(box[3], wanted[3]),
        )
        if grown == box or max(grown[1] - grown[0], grown[3] - grown[2]) > max_region:
            return aln
        box = grown


def _clip(box: tuple[int, int, int, int], q_len: int, s_len: int) -> tuple[int, int, int, int]:
    q_lo, q_hi, s_lo, s_hi = box
    return max(0, q_lo), min(q_len, q_hi), max(0, s_lo), min(s_len, s_hi)
