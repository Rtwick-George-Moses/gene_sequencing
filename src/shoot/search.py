"""Search queries against a database: seed, extend, score, report."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Literal

from .extend import Alignment, Scoring, gapped_align, to_indices, ungapped_extend
from .index import Index, SequenceIndex, Sequences, as_records
from .io import Record
from .stats import KarlinAltschul, for_scoring

__all__ = ["Hit", "SearchParams", "search"]

_COMPLEMENT = str.maketrans("ACGTacgt", "TGCAtgca")


@dataclass(frozen=True, slots=True)
class SearchParams:
    """Search settings. Defaults mirror ``blastn -task blastn``.

    Ungapped hits scoring below ``gap_trigger_bits`` are dropped before the
    (more expensive) gapped extension, as BLAST does.
    """

    word_size: int = 11
    scoring: Scoring = field(default_factory=Scoring)
    evalue: float = 10.0
    xdrop: int = 20
    gap_trigger_bits: float = 27.0
    strand: Literal["both", "plus", "minus"] = "both"
    max_hits: int | None = 500
    karlin: KarlinAltschul | None = None

    def __post_init__(self) -> None:
        if self.word_size < 4:
            raise ValueError("word_size must be at least 4")
        if self.strand not in ("both", "plus", "minus"):
            raise ValueError(f"strand must be 'both', 'plus' or 'minus', got {self.strand!r}")


@dataclass(frozen=True, slots=True)
class Hit:
    """One reported alignment. Coordinates are 1-based and inclusive, like BLAST.

    On the minus strand ``s_start > s_end``.
    """

    query_id: str
    subject_id: str
    percent_identity: float
    length: int
    mismatches: int
    gap_opens: int
    q_start: int
    q_end: int
    s_start: int
    s_end: int
    evalue: float
    bit_score: float
    score: int

    def to_row(self) -> list[str]:
        return [
            self.query_id,
            self.subject_id,
            f"{self.percent_identity:.3f}",
            str(self.length),
            str(self.mismatches),
            str(self.gap_opens),
            str(self.q_start),
            str(self.q_end),
            str(self.s_start),
            str(self.s_end),
            f"{self.evalue:.2e}",
            f"{self.bit_score:.1f}",
        ]


def reverse_complement(sequence: str) -> str:
    return sequence.translate(_COMPLEMENT)[::-1]


def search(
    queries: Sequences, database: Sequences | Index, params: SearchParams | None = None
) -> list[Hit]:
    """Find local alignments of each query in the database.

    ``queries`` is a FASTA path or an iterable of :class:`Record`. ``database`` is the
    same, or a prebuilt :class:`Index`; pass an index to avoid re-indexing the genome
    on every call. Hits are sorted by query, then by E-value.
    """
    params = params or SearchParams()
    karlin = params.karlin or for_scoring(params.scoring)
    if not isinstance(database, Index):
        database = Index.build(database, params.word_size)
    elif database.word_size != params.word_size:
        raise ValueError(
            f"index was built with word_size={database.word_size}, "
            f"but params.word_size={params.word_size}"
        )
    hits: list[Hit] = []
    for query in as_records(queries):
        found = [
            hit
            for subject in database
            for hit in _search_one(query, subject, database, params, karlin)
        ]
        found.sort(key=lambda h: (h.evalue, -h.score))
        hits.extend(found[: params.max_hits])
    return hits


def _search_one(
    query: Record,
    subject: SequenceIndex,
    database: Index,
    params: SearchParams,
    karlin: KarlinAltschul,
) -> Iterator[Hit]:
    strands = {"both": (1, -1), "plus": (1,), "minus": (-1,)}[params.strand]
    trigger = karlin.raw_score(params.gap_trigger_bits)
    for strand in strands:
        q_seq = query.sequence if strand == 1 else reverse_complement(query.sequence)
        q_idx = to_indices(q_seq)
        hsps = ungapped_extend(
            q_idx,
            subject.padded,
            subject.seeds(q_seq),
            params.word_size,
            params.scoring,
            xdrop=params.xdrop,
        )
        hsps = hsps[hsps[:, 4] >= trigger]
        hsps = hsps[(-hsps[:, 4]).argsort(kind="stable")]  # best first
        kept: list[Alignment] = []
        for hsp in hsps:
            if any(_inside(hsp, a) for a in kept):
                continue
            aln = gapped_align(q_idx, subject.scoring_indices, hsp, params.scoring)
            if aln is None or any(_contains(a, aln) for a in kept):
                continue
            evalue = karlin.evalue(aln.score, len(q_seq), database.total_length)
            if evalue > params.evalue:
                continue
            kept.append(aln)
            yield _to_hit(aln, query.id, subject.id, strand, len(q_seq), karlin, evalue)


def _inside(hsp, aln: Alignment) -> bool:
    """An ungapped hit already covered by an accepted alignment needs no new extension."""
    qs, qe, ss, se = (int(v) for v in hsp[:4])
    return aln.q_start <= qs and qe <= aln.q_end and aln.s_start <= ss and se <= aln.s_end


def _contains(outer: Alignment, inner: Alignment) -> bool:
    """True if ``inner`` lies within ``outer`` on both sequences (a redundant sub-hit)."""
    return (
        outer.q_start <= inner.q_start
        and inner.q_end <= outer.q_end
        and outer.s_start <= inner.s_start
        and inner.s_end <= outer.s_end
    )


def _to_hit(
    aln: Alignment,
    query_id: str,
    subject_id: str,
    strand: int,
    q_len: int,
    karlin: KarlinAltschul,
    evalue: float,
) -> Hit:
    if strand == 1:
        q_start, q_end = aln.q_start + 1, aln.q_end
        s_start, s_end = aln.s_start + 1, aln.s_end
    else:  # map reverse-complement query coords back; report subject reversed, like BLAST
        q_start, q_end = q_len - aln.q_end + 1, q_len - aln.q_start
        s_start, s_end = aln.s_end, aln.s_start + 1
    return Hit(
        query_id=query_id,
        subject_id=subject_id,
        percent_identity=100.0 * aln.identities / aln.length,
        length=aln.length,
        mismatches=aln.mismatches,
        gap_opens=aln.gap_opens,
        q_start=q_start,
        q_end=q_end,
        s_start=s_start,
        s_end=s_end,
        evalue=evalue,
        bit_score=karlin.bit_score(aln.score),
        score=aln.score,
    )
