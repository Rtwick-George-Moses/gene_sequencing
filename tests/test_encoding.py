import numpy as np
import pytest
from conftest import random_dna

from shoot.encoding import encode_windows, safe_depth, sum_difference, to_values


def reference(x, k):
    s, d = list(x), list(x)
    for _ in range(k):
        s = [s[i] + s[i + 1] for i in range(len(s) - 1)]
        d = [d[i] - d[i + 1] for i in range(len(d) - 1)]
    return s, d


@pytest.mark.parametrize("depth", [0, 1, 3, 7])
def test_sum_difference_matches_recursive_definition(rng, depth):
    x = to_values(random_dna(rng, 40))
    s, d = sum_difference(x, depth)
    ref_s, ref_d = reference(x.tolist(), depth)
    assert np.asarray(s).tolist() == ref_s
    assert np.asarray(d).tolist() == ref_d


@pytest.mark.parametrize("window", [2, 3, 6, 11])
def test_equal_codes_iff_equal_windows(rng, window):
    seq = random_dna(rng, 3000)
    codes, valid = encode_windows(to_values(seq), window)
    assert bool(np.all(valid))
    by_code: dict[bytes, str] = {}
    for i, row in enumerate(np.asarray(codes)):
        word = seq[i : i + window]
        assert by_code.setdefault(row.tobytes(), word) == word


def test_unknown_bases_invalidate_windows():
    _, valid = encode_windows(to_values("ACGTNACGT"), 4)
    assert np.asarray(valid).tolist() == [True, False, False, False, False, True]


def test_depth_above_safe_limit_is_rejected():
    with pytest.raises(ValueError):
        encode_windows(to_values("ACGTACGT"), 8, depth=5)


def test_overflow_is_detected():
    with pytest.raises(OverflowError):
        encode_windows(to_values("ACGT" * 20), 64)


def test_safe_depth():
    assert [safe_depth(n) for n in (1, 2, 11, 12)] == [0, 1, 5, 6]
