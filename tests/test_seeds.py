import pytest
from conftest import random_dna

from shoot.seeds import collapse_diagonals, find_seeds


def brute_force(q, s, w):
    hits = {
        (i, j)
        for i in range(len(q) - w + 1)
        for j in range(len(s) - w + 1)
        if q[i : i + w] == s[j : j + w] and "N" not in q[i : i + w]
    }
    return {h for h in hits if (h[0] - 1, h[1] - 1) not in hits}


@pytest.mark.parametrize("w", [4, 5, 8])
def test_matches_brute_force(rng, w):
    q = random_dna(rng, 120)
    s = random_dna(rng, 300) + q[20:80] + random_dna(rng, 50)
    got = {tuple(map(int, r)) for r in find_seeds(q, s, w)}
    assert got == brute_force(q, s, w)


def test_no_seeds_when_too_short():
    assert len(find_seeds("ACG", "ACGTACGT", 4)) == 0


def test_collapse_keeps_first_of_each_run():
    import numpy as np

    seeds = np.array([[0, 5], [1, 6], [2, 7], [10, 3]])
    assert collapse_diagonals(seeds).tolist() == [[10, 3], [0, 5]]


def test_index_lookup_matches_find_seeds(rng):
    from shoot import Index, Record

    q = random_dna(rng, 150)
    s = random_dna(rng, 400) + q[10:90] + random_dna(rng, 100)
    index = Index.build([Record("s", s)], word_size=8)
    got = {tuple(map(int, r)) for r in index.sequences[0].seeds(q)}
    assert got == {tuple(map(int, r)) for r in find_seeds(q, s, 8)} == brute_force(q, s, 8)


@pytest.mark.parametrize("w", [6, 11, 13, 20])
def test_encoding_keys_are_exact(rng, w):
    """Equal keys must mean identical windows, and different windows different keys."""
    from shoot.seeds import encode_keys

    seq = random_dna(rng, 20000)
    pos, keys = encode_keys(seq, w)
    seen: dict[bytes, str] = {}
    for p, key in zip(pos, keys, strict=True):
        word = seq[p : p + w]
        assert seen.setdefault(key.tobytes(), word) == word
    assert len(seen) == len({seq[p : p + w] for p in pos})
