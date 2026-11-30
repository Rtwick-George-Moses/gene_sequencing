"""FASTA input and BLAST-style tabular output."""

from __future__ import annotations

import gzip
import os
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

__all__ = ["Record", "read_fasta", "write_tabular"]


@dataclass(frozen=True, slots=True)
class Record:
    """One FASTA entry. ``id`` is the first word of the header line."""

    id: str
    sequence: str
    description: str = ""


def _open(path: str | os.PathLike[str]) -> TextIO:
    path = Path(path)
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="ascii")
    return path.open(encoding="ascii")


def read_fasta(source: str | os.PathLike[str] | TextIO) -> Iterator[Record]:
    """Yield records from a FASTA path (optionally .gz) or open text stream."""
    if isinstance(source, (str, os.PathLike)):
        with _open(source) as handle:
            yield from read_fasta(handle)
        return
    header: str | None = None
    chunks: list[str] = []
    for line in source:
        line = line.strip()
        if not line or line.startswith(";"):
            continue
        if line.startswith(">"):
            if header is not None:
                yield _record(header, chunks)
            header, chunks = line[1:], []
        elif header is None:
            raise ValueError("FASTA data before the first '>' header")
        else:
            chunks.append(line)
    if header is not None:
        yield _record(header, chunks)


def _record(header: str, chunks: list[str]) -> Record:
    id_, _, description = header.partition(" ")
    return Record(id_, "".join(chunks).upper(), description)


def write_tabular(hits: Iterable[object], handle: TextIO) -> None:
    """Write hits in the 12-column layout of ``blastn -outfmt 6``."""
    for hit in hits:
        handle.write("\t".join(hit.to_row()) + "\n")  # type: ignore[attr-defined]
