# gene_sequencing

Find where pieces of one DNA sequence appear in another, by turning bases into numbers and comparing those numbers instead of letters.

## How it works

**1. Turn bases into numbers.**

| Base | T | A | G | C |
|---|---|---|---|---|
| Value | 1 | -2 | 3 | -4 |

So `GACT` becomes `3, -2, -4, 1`.

**2. Take differences, again and again.** Subtract each number from the one before it to get a shorter list. Repeat on that list, and so on.

```
3, -2, -4, 1      (the bases)
5, 2, -5          (depth 1)
3, 7              (depth 2)
-4                (depth 3)
```

Each number at depth `d` summarises a stretch of `d + 1` bases.

**3. Look for matches.** If a number in one sequence's list equals a number in the other's at the same depth, the two stretches *might* be the same. Each candidate is then checked, and confirmed matches are stored as `(x, y, d)`:

- `x`: start position in the first sequence
- `y`: start position in the second sequence
- `d`: depth, so the match is `d + 1` bases long

**4. Build an alignment.** Confirmed matches that don't overlap are chained together, and each chain is scored by how many bases it matches. *(Work in progress.)*

**5. Score gaps and mismatches.** *(Not started.)*

## Shoot: the package

`shoot` is a BLAST-style DNA search tool built on this idea, written in JAX. It finds exact short matches ("seeds") by comparing sum/difference encodings, then extends them into scored local alignments with gaps, like `blastn`.

```bash
pip install -e .
```

Index the genome once (like `makeblastdb`), then search it as often as you like:

```bash
shoot index genome.fa genome.shoot
```

```bash
shoot search -q query.fa -d genome.shoot -e 1e-10 > hits.tsv
```

`-d` also accepts a FASTA file directly, which indexes it on the fly. Output uses the same 12 columns as `blastn -outfmt 6`. From Python:

```python
import shoot

index = shoot.Index.build("genome.fa")  # or shoot.Index.load("genome.shoot")
for hit in shoot.search("query.fa", index):
    print(hit.query_id, hit.subject_id, hit.percent_identity, hit.evalue)
```

How a search runs:

1. **Seed:** encode every 11-base window at depth 5 (= 11 // 2), so equal encodings mean identical bases. The index stores each genome window's full encoding as its key (no hashing), sorted once. A query window is a hit when its encoding equals a genome window's, which by the proof means identical bases, for any word size.
2. **Extend without gaps:** grow each seed along its diagonal until the score drops too far (X-drop).
3. **Extend with gaps:** for hits scoring at least 27 bits, run a gapped (affine) Smith-Waterman in a box around the hit, growing the box until the alignment fits.
4. **Score:** bit scores and E-values from Karlin-Altschul statistics. Both strands are searched.

Limits:

- **Speed:** against `blastn` 2.12 on 120 simulated 1 kb queries vs a 2 Mbp genome, Shoot found the same hits (119/120 each, same alignment scores in 117/119) but took 33 s against BLAST's 0.3 s on CPU. Most of the time is the gapped alignment step; seeding by encoding is equivalent to exact string matching, so it can't beat BLAST's hash table in principle.
- **Scale:** sequences are held in memory, so it suits genomes up to roughly bacterial size.
- **Scope:** DNA only. Built-in E-value statistics cover only the default scoring (reward 2, penalty -3, gaps 5/2); for other scores pass `SearchParams(karlin=KarlinAltschul(lambda_, k))`. No low-complexity filtering yet.

Run the tests with `pip install -e ".[dev]"` then `pytest`.

## Notebooks

- [`learning.ipynb`](learning.ipynb): the original working notebook. It confirms each candidate by comparing the actual bases.
- [`playground.ipynb`](playground.ipynb): a small, clean version to experiment with. It confirms each candidate by comparing **both** the sums and the differences instead of the bases (see below). Change the sequences at the top and re-run.

## Why the check is needed, and when it can be trusted

Differences alone can be fooled. `TCTC` (1, -4, 1, -4) and `GAGA` (3, -2, 3, -2) differ by 2 at every position, so all their differences are equal even though the bases are not.

Adding **sums** (each number plus the next) alongside the differences fixes this. For a stretch of `n` bases, if both the sums and the differences match at depth `n // 2` or less, the two stretches are guaranteed to be identical. Go deeper than that and false matches become possible.

Things to watch out for:

- **Big numbers.** The values roughly double with each depth. Python's built-in integers handle this fine; fixed-size types like NumPy `int64` can overflow past about depth 60.
- **DNA only has 4 letters.** With just A, C, G and T, false matches often don't show up until deeper than `n // 2`. So `n // 2` is a safe limit, not the exact point where things break.
- **Splicing.** A finished gene transcript has gaps cut out of it, so it usually won't appear as one unbroken stretch of the genome. Search for the individual pieces (exons) instead.

The full proof is in [PROOF.md](PROOF.md). Run `python3 verify_encoding.py` to check it numerically.
