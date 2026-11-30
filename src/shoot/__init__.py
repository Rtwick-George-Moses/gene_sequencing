"""Shoot: BLAST-style DNA search with collision-free sum/difference seeds."""

from .encoding import encode_windows, safe_depth
from .extend import Alignment, Scoring
from .index import Index
from .io import Record, read_fasta, write_tabular
from .search import Hit, SearchParams, reverse_complement, search
from .stats import KarlinAltschul

__version__ = "0.1.0"

__all__ = [
    "Alignment",
    "Hit",
    "Index",
    "KarlinAltschul",
    "Record",
    "Scoring",
    "SearchParams",
    "encode_windows",
    "read_fasta",
    "reverse_complement",
    "safe_depth",
    "search",
    "write_tabular",
]
