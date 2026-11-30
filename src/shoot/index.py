"""A reusable, saveable index of a sequence database (the ``makeblastdb`` step)."""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import jax
import numpy as np

from .encoding import to_values
from .extend import pad_sequence, to_indices
from .io import Record, read_fasta
from .seeds import encode_and_hash, lookup

__all__ = ["Index", "SequenceIndex", "as_records"]

_FORMAT_VERSION = 1

Sequences = str | os.PathLike[str] | Iterable[Record]


def as_records(source: Sequences) -> Iterator[Record]:
    """Records from a FASTA path or any iterable of :class:`Record`."""
    if isinstance(source, (str, os.PathLike)):
        return read_fasta(source)
    return iter(source)


@dataclass(frozen=True, eq=False)
class SequenceIndex:
    """One database sequence with its window hash keys sorted for lookup."""

    id: str
    sequence: str
    word_size: int
    keys: np.ndarray = field(repr=False)  # sorted uint64 hash of each window's encoding
    positions: np.ndarray = field(repr=False)  # window start for each key

    @classmethod
    def build(cls, record: Record, word_size: int) -> SequenceIndex:
        positions, _, keys = encode_and_hash(record.sequence, word_size)
        order = np.argsort(keys, kind="stable")
        return cls(record.id, record.sequence, word_size, keys[order], positions[order])

    def __len__(self) -> int:
        return len(self.sequence)

    @cached_property
    def values(self) -> np.ndarray:
        return to_values(self.sequence)

    @cached_property
    def scoring_indices(self) -> np.ndarray:
        return to_indices(self.sequence)

    @cached_property
    def padded(self) -> jax.Array:
        return pad_sequence(self.scoring_indices)

    def seeds(self, query: str) -> np.ndarray:
        """``(query_pos, subject_pos)`` of every exact word hit of ``query`` in this sequence."""
        return lookup(
            *encode_and_hash(query, self.word_size),
            self.keys,
            self.positions,
            self.values,
            self.word_size,
        )


@dataclass(frozen=True, eq=False)
class Index:
    """All sequences of a database, indexed once and searched many times.

    >>> index = Index.build("genome.fa")          # doctest: +SKIP
    >>> index.save("genome.shoot")                # doctest: +SKIP
    >>> shoot.search("query.fa", Index.load("genome.shoot"))  # doctest: +SKIP
    """

    word_size: int
    sequences: tuple[SequenceIndex, ...]

    @classmethod
    def build(cls, database: Sequences, word_size: int = 11) -> Index:
        return cls(
            word_size, tuple(SequenceIndex.build(r, word_size) for r in as_records(database))
        )

    @property
    def total_length(self) -> int:
        return sum(len(s) for s in self.sequences)

    def __len__(self) -> int:
        return len(self.sequences)

    def __iter__(self) -> Iterator[SequenceIndex]:
        return iter(self.sequences)

    def save(self, path: str | os.PathLike[str]) -> None:
        """Write the index to a single uncompressed ``.npz``-format file."""
        meta = {
            "format": _FORMAT_VERSION,
            "word_size": self.word_size,
            "ids": [s.id for s in self.sequences],
        }
        arrays = {"meta": np.array(json.dumps(meta))}
        for i, s in enumerate(self.sequences):
            arrays[f"seq{i}"] = np.frombuffer(s.sequence.encode("ascii"), dtype=np.uint8)
            arrays[f"keys{i}"] = s.keys
            arrays[f"pos{i}"] = s.positions
        with Path(path).open("wb") as handle:  # a handle stops numpy appending ".npz"
            np.savez(handle, **arrays)

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> Index:
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
            if meta.get("format") != _FORMAT_VERSION:
                raise ValueError(f"{path}: unsupported index format {meta.get('format')}")
            word_size = meta["word_size"]
            sequences = tuple(
                SequenceIndex(
                    id_,
                    data[f"seq{i}"].tobytes().decode("ascii"),
                    word_size,
                    data[f"keys{i}"],
                    data[f"pos{i}"],
                )
                for i, id_ in enumerate(meta["ids"])
            )
        return cls(word_size, sequences)

    @staticmethod
    def is_index_file(path: str | os.PathLike[str]) -> bool:
        """True if ``path`` looks like a saved index rather than FASTA."""
        with Path(path).open("rb") as handle:
            return handle.read(4) == b"PK\x03\x04"
