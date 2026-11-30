"""Sum/difference encoding of DNA windows.

For a window ``x`` of length ``w`` and depth ``k``, the encoding is the pair
``(S^k x, D^k x)`` where ``S`` takes neighbouring sums and ``D`` neighbouring
differences. PROOF.md shows this is injective whenever ``k <= w // 2``, so two
windows have equal encodings exactly when they are the same bases.
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import partial
from math import comb
from types import MappingProxyType
from typing import Final

import jax
import jax.numpy as jnp
import numpy as np

__all__ = [
    "BASE_VALUES",
    "encode_windows",
    "safe_depth",
    "sum_difference",
    "to_values",
]

#: Integer value for each base. Any injective mapping works; 0 marks unknown bases.
BASE_VALUES: Final[Mapping[str, int]] = MappingProxyType({"T": 1, "A": -2, "G": 3, "C": -4})

_INT32_MAX: Final = 2**31 - 1


def safe_depth(window: int) -> int:
    """Deepest depth at which the encoding of a ``window``-long stretch is injective."""
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}")
    return window // 2


def to_values(sequence: str, values: Mapping[str, int] = BASE_VALUES) -> np.ndarray:
    """Map a DNA string to int32 values; anything not in ``values`` becomes 0."""
    if 0 in values.values():
        raise ValueError("0 is reserved for unknown bases")
    lut = np.zeros(256, dtype=np.int32)
    for base, value in values.items():
        lut[ord(base.upper())] = value
        lut[ord(base.lower())] = value
    return lut[np.frombuffer(sequence.encode("ascii"), dtype=np.uint8)]


def _check_range(depth: int, max_abs_value: int) -> None:
    # |S^k x|, |D^k x| <= max|x| * 2^k, which must fit in int32 (JAX's default).
    if max_abs_value * 2**depth > _INT32_MAX:
        raise OverflowError(
            f"depth {depth} can overflow int32 for values up to {max_abs_value}; "
            "use a shorter word size"
        )


@partial(jax.jit, static_argnames="depth")
def sum_difference(x: jax.Array, depth: int) -> tuple[jax.Array, jax.Array]:
    """Return ``(S^depth x, D^depth x)`` for a whole sequence, using exact integer math."""
    n = x.shape[0] - depth
    s = jnp.zeros(n, dtype=jnp.int32)
    d = jnp.zeros(n, dtype=jnp.int32)
    for j in range(depth + 1):
        term = comb(depth, j) * x[j : j + n]
        s = s + term
        d = d + (-1) ** j * term
    return s, d


def encode_windows(
    x: np.ndarray | jax.Array, window: int, depth: int | None = None
) -> tuple[jax.Array, jax.Array]:
    """Encode every ``window``-long stretch of ``x``.

    Returns ``(codes, valid)``: ``codes[i]`` is the concatenated ``(S^k, D^k)`` of
    ``x[i:i + window]`` (shape ``(len(x) - window + 1, 2 * (window - depth))``), and
    ``valid[i]`` is False when the window contains an unknown base.
    """
    depth = safe_depth(window) if depth is None else depth
    if not 0 <= depth <= safe_depth(window):
        raise ValueError(f"depth must be in [0, {window // 2}] for window {window}, got {depth}")
    x = jnp.asarray(x, dtype=jnp.int32)
    n_windows = x.shape[0] - window + 1
    if n_windows < 1:
        return jnp.zeros((0, 2 * (window - depth)), jnp.int32), jnp.zeros(0, bool)
    _check_range(depth, int(jnp.max(jnp.abs(x))))
    return _encode_windows(x, window, depth)


@partial(jax.jit, static_argnames=("window", "depth"))
def _encode_windows(x: jax.Array, window: int, depth: int) -> tuple[jax.Array, jax.Array]:
    s, d = sum_difference(x, depth)
    width = window - depth
    idx = jnp.arange(x.shape[0] - window + 1)[:, None] + jnp.arange(width)[None, :]
    codes = jnp.concatenate([s[idx], d[idx]], axis=1)
    unknown = jnp.cumsum(jnp.concatenate([jnp.zeros(1, jnp.int32), (x == 0).astype(jnp.int32)]))
    valid = (unknown[window:] - unknown[:-window]) == 0
    return codes, valid
