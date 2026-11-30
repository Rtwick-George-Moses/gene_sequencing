"""Command-line interface.

shoot index genome.fa genome.shoot      # build the index once
shoot search -q query.fa -d genome.shoot  # search it (FASTA also accepted)
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from . import __version__
from .extend import Scoring
from .index import Index
from .io import write_tabular
from .search import SearchParams, search


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="shoot",
        description="BLAST-style DNA search using the sum/difference encoding for seeds.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    idx = commands.add_parser("index", help="index a database FASTA for repeated searches")
    idx.add_argument("fasta", help="database FASTA (.gz ok)")
    idx.add_argument("output", help="index file to write")
    idx.add_argument("-w", "--word-size", type=int, default=11)

    s = commands.add_parser("search", help="search queries against a database or index")
    s.add_argument("-q", "--query", required=True, help="query FASTA (.gz ok)")
    s.add_argument("-d", "--db", required=True, help="index from `shoot index`, or a FASTA")
    s.add_argument("-o", "--out", help="output file (default: stdout)")
    s.add_argument("-w", "--word-size", type=int, help="default: the index's, or 11")
    s.add_argument("-e", "--evalue", type=float, default=10.0)
    s.add_argument("--strand", choices=("both", "plus", "minus"), default="both")
    s.add_argument("--max-hits", type=int, default=500, help="per query")
    s.add_argument("--reward", type=int, default=2)
    s.add_argument("--penalty", type=int, default=-3)
    s.add_argument("--gap-open", type=int, default=5)
    s.add_argument("--gap-extend", type=int, default=2)
    return parser


def _search(args: argparse.Namespace) -> None:
    database = Index.load(args.db) if Index.is_index_file(args.db) else args.db
    word_size = args.word_size or (database.word_size if isinstance(database, Index) else 11)
    params = SearchParams(
        word_size=word_size,
        scoring=Scoring(args.reward, args.penalty, args.gap_open, args.gap_extend),
        evalue=args.evalue,
        strand=args.strand,
        max_hits=args.max_hits,
    )
    hits = search(args.query, database, params)
    if args.out:
        with open(args.out, "w", encoding="ascii") as handle:
            write_tabular(hits, handle)
    else:
        write_tabular(hits, sys.stdout)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "index":
        Index.build(args.fasta, args.word_size).save(args.output)
    else:
        _search(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
