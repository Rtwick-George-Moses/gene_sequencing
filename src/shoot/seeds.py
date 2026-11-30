"""Exact seed matching, keyed directly by the sum/difference encoding.

There is no hashing. A window of ``w`` bases is keyed by its full encoding
``(S^k x, D^k x)`` at depth ``k = w // 2``, stored as the raw bytes of a fixed-width
integer row. Keys are sorted once and binary-searched, so two windows match exactly
when their encodings are equal, which by the injectivity theorem (PROOF.md) means
identical bases. This holds for every word size.
"""

from __future__ import annotations

import numpy as np

from .encoding import BASE_VALUES, encode_windows, safe_depth, to_values

__all__ = [
    "as_keys",
    "collapse_diagonals",
    "encode_keys",
    "find_seeds",
    "key_dtype",
    "lookup",
    "sort_keys",
]

_MAX_VALUE = max(abs(v) for v in BASE_VALUES.values())


def key_dtype(word_size: int) -> np.dtype:
    """Smallest signed integer type that holds every encoding entry for this word size."""
    bound = _MAX_VALUE * 2 ** safe_depth(word_size)
    for dtype in (np.int8, np.int16, np.int32):
        if bound <= np.iinfo(dtype).max:
            return np.dtype(dtype)
    raise OverflowError(f"word size {word_size} is too large to encode in int32")


def as_keys(codes: np.ndarray, word_size: int) -> np.ndarray:
    """View each encoding row as one fixed-size byte string, so rows sort and compare whole."""
    rows = np.ascontiguousarray(codes, dtype=key_dtype(word_size))
    return rows.view(np.dtype((np.void, rows.shape[1] * rows.itemsize))).ravel()


def keys_to_codes(keys: np.ndarray, word_size: int) -> np.ndarray:
    """Inverse of :func:`as_keys`: the encoding rows as a 2-D integer array."""
    dtype = key_dtype(word_size)
    return keys.view(dtype).reshape(len(keys), -1)


def encode_keys(sequence: str, word_size: int) -> tuple[np.ndarray, np.ndarray]:
    """``(positions, keys)``: each window without unknown bases and its encoding as a key."""
    codes, valid = map(np.asarray, encode_windows(to_values(sequence), word_size))
    positions = np.flatnonzero(valid)
    return positions, as_keys(codes[positions], word_size)


def sort_keys(positions: np.ndarray, keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Order a subject's windows by key so :func:`lookup` can binary-search them."""
    order = np.argsort(keys, kind="stable")
    return positions[order], keys[order]


def lookup(
    q_positions: np.ndarray, q_keys: np.ndarray, s_positions: np.ndarray, s_keys: np.ndarray
) -> np.ndarray:
    """Every ``(query_pos, subject_pos)`` whose encodings are equal; ``s_keys`` must be sorted."""
    lo = np.searchsorted(s_keys, q_keys, side="left")
    hi = np.searchsorted(s_keys, q_keys, side="right")
    counts = hi - lo
    q_idx = np.repeat(np.arange(q_keys.size), counts)
    offsets = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
    s_idx = np.repeat(lo, counts) + offsets
    return collapse_diagonals(np.stack([q_positions[q_idx], s_positions[s_idx]], axis=1))


def find_seeds(query: str, subject: str, word_size: int) -> np.ndarray:
    """Return an ``(n, 2)`` array of ``(query_pos, subject_pos)`` for every exact word hit.

    Consecutive hits on the same diagonal are collapsed to the first one, since
    extension rediscovers the rest. For repeated searches against the same subject,
    build an :class:`~shoot.Index` instead.
    """
    return lookup(*encode_keys(query, word_size), *sort_keys(*encode_keys(subject, word_size)))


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
