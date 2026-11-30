"""Encoding helpers for exact seed matching."""

from __future__ import annotations

from functools import cache
from math import comb

import numpy as np

from .encoding import encode_windows, safe_depth, to_values

__all__ = ["collapse_diagonals", "encode_and_hash", "find_seeds", "window_codes"]

# Fixed odd multipliers for hashing encoding rows to one uint64 each.
_MULTIPLIERS = np.random.default_rng(0x5EED).integers(1, 2**63, size=64, dtype=np.uint64) | 1


def hash_codes(codes: np.ndarray) -> np.ndarray:
    """One uint64 per encoding row. Equal rows give equal keys; collisions are possible."""
    with np.errstate(over="ignore"):
        return (codes.astype(np.uint64) * _MULTIPLIERS[: codes.shape[1]]).sum(
            axis=1, dtype=np.uint64
        )


def encode_and_hash(sequence: str, word_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encodings of the valid windows of ``sequence``: ``(positions, codes, keys)``."""
    codes, valid = map(np.asarray, encode_windows(to_values(sequence), word_size))
    positions = np.flatnonzero(valid)
    codes = codes[positions]
    return positions, codes, hash_codes(codes)


@cache
def _encoding_matrix(window: int) -> np.ndarray:
    """``E_k`` as a ``(window, 2 * (window - k))`` matrix, with ``k = window // 2``."""
    depth = safe_depth(window)
    width = window - depth
    m = np.zeros((window, 2 * width), dtype=np.int64)
    for i in range(width):
        for j in range(depth + 1):
            m[i + j, i] = comb(depth, j)
            m[i + j, width + i] = (-1) ** j * comb(depth, j)
    return m


def window_codes(values: np.ndarray, positions: np.ndarray, window: int) -> np.ndarray:
    """Encodings of selected windows only, computed exactly with a matrix product."""
    windows = values[positions[:, None] + np.arange(window)].astype(np.int64)
    return windows @ _encoding_matrix(window)


def lookup(
    q_positions: np.ndarray,
    q_codes: np.ndarray,
    q_keys: np.ndarray,
    s_keys: np.ndarray,
    s_positions: np.ndarray,
    s_values: np.ndarray,
    window: int,
) -> np.ndarray:
    """Seeds between query windows and a subject whose keys are sorted.

    Candidates are joined on the hash key, then confirmed by comparing the full
    encodings, so a hash collision never produces a false seed.
    """
    lo = np.searchsorted(s_keys, q_keys, side="left")
    hi = np.searchsorted(s_keys, q_keys, side="right")
    counts = hi - lo
    q_idx = np.repeat(np.arange(q_keys.size), counts)
    offsets = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
    s_pos = s_positions[np.repeat(lo, counts) + offsets]
    exact = np.all(q_codes[q_idx] == window_codes(s_values, s_pos, window), axis=1)
    return collapse_diagonals(np.stack([q_positions[q_idx[exact]], s_pos[exact]], axis=1))


def find_seeds(query: str, subject: str, word_size: int) -> np.ndarray:
    """Return an ``(n, 2)`` array of ``(query_pos, subject_pos)`` for every exact word hit.

    Hits are found by comparing window encodings, not letters; by the injectivity
    theorem the two are equivalent. Consecutive hits on the same diagonal are
    collapsed to the first one, since extension rediscovers the rest. For repeated
    searches against the same subject, build an :class:`~shoot.Index` instead.
    """
    s_pos, _, s_keys = encode_and_hash(subject, word_size)
    order = np.argsort(s_keys, kind="stable")
    return lookup(
        *encode_and_hash(query, word_size),
        s_keys[order],
        s_pos[order],
        to_values(subject),
        word_size,
    )


def collapse_diagonals(seeds: np.ndarray) -> np.ndarray:
    """Keep only the first seed of each run of consecutive seeds on one diagonal."""
    if len(seeds) == 0:
        return seeds.reshape(0, 2).astype(np.int64)
    diag = seeds[:, 1] - seeds[:, 0]
    seeds = seeds[np.lexsort((seeds[:, 0], diag))]
    diag = seeds[:, 1] - seeds[:, 0]
    keep = np.ones(len(seeds), dtype=bool)
    keep[1:] = (diag[1:] != diag[:-1]) | (seeds[1:, 0] != seeds[:-1, 0] + 1)
    return seeds[keep]
