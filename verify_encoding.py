"""
Empirical checks for the recursive sum/difference encoding.

1. rank check  : E_k is injective on Z^n  <=>  rank(E_k) == n  <=>  k <= n // 2
2. alphabet    : brute-force search for collisions among sequences over {1,2,3,4}
"""
from fractions import Fraction
from itertools import product
from math import comb


def encode(x, k):
    s, d = list(x), list(x)
    for _ in range(k):
        s = [s[i] + s[i + 1] for i in range(len(s) - 1)]
        d = [d[i] - d[i + 1] for i in range(len(d) - 1)]
    return tuple(s), tuple(d)


def matrix(n, k):
    rows = []
    for i in range(n - k):
        rows.append([comb(k, j - i) if 0 <= j - i <= k else 0 for j in range(n)])
    for i in range(n - k):
        rows.append([comb(k, j - i) * (-1) ** (j - i) if 0 <= j - i <= k else 0 for j in range(n)])
    return rows


def rank(rows):
    m = [[Fraction(v) for v in r] for r in rows]
    r, cols = 0, len(m[0]) if m else 0
    for c in range(cols):
        p = next((i for i in range(r, len(m)) if m[i][c] != 0), None)
        if p is None:
            continue
        m[r], m[p] = m[p], m[r]
        for i in range(len(m)):
            if i != r and m[i][c] != 0:
                f = m[i][c] / m[r][c]
                m[i] = [a - f * b for a, b in zip(m[i], m[r])]
        r += 1
    return r


def rank_check(max_n=40):
    for n in range(1, max_n + 1):
        for k in range(0, n + 1):
            injective = rank(matrix(n, k)) == n if k < n else False
            assert injective == (k <= n // 2), (n, k)
    print(f"rank check passed for all n <= {max_n}: injective on Z^n  <=>  k <= n//2")


def alphabet_check(max_n=8, alphabet=(1, 2, 3, 4)):
    for n in range(2, max_n + 1):
        seqs = list(product(alphabet, repeat=n))
        first_collision = None
        for k in range(0, n):
            seen = {}
            for x in seqs:
                e = encode(x, k)
                if e in seen:
                    first_collision = (k, seen[e], x)
                    break
                seen[e] = x
            if first_collision:
                break
        if first_collision:
            k, a, b = first_collision
            print(f"n={n}: first collision over {alphabet} at depth {k} (n//2={n//2}): {a} vs {b}")
        else:
            print(f"n={n}: no collision over {alphabet} for any depth < n")


if __name__ == "__main__":
    rank_check()
    alphabet_check()
