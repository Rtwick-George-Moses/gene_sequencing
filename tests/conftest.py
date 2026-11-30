import numpy as np
import pytest


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(0)


def random_dna(rng: np.random.Generator, n: int) -> str:
    return "".join(rng.choice(list("ACGT"), size=n))


def mutate(rng: np.random.Generator, seq: str, rate: float) -> str:
    out = []
    for base in seq:
        r = rng.random()
        if r < rate / 3:  # substitution
            out.append(rng.choice([b for b in "ACGT" if b != base]))
        elif r < 2 * rate / 3:  # deletion
            continue
        elif r < rate:  # insertion
            out += [base, rng.choice(list("ACGT"))]
        else:
            out.append(base)
    return "".join(out)
