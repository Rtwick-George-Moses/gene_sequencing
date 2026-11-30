import io

import pytest
from conftest import mutate, random_dna

from shoot import Index, Record, SearchParams, reverse_complement, search, write_tabular
from shoot.cli import main


@pytest.fixture
def genome(rng):
    gene = random_dna(rng, 400)
    chrom = random_dna(rng, 5000) + mutate(rng, gene, 0.08) + random_dna(rng, 5000)
    return gene, chrom


def test_finds_mutated_copy(genome):
    gene, chrom = genome
    hits = search([Record("gene", gene)], [Record("chr1", chrom)])
    best = hits[0]
    assert best.subject_id == "chr1"
    assert best.s_start < best.s_end  # plus strand
    assert 4900 <= best.s_start <= 5100
    assert best.length > 300 and best.percent_identity > 85
    assert best.evalue < 1e-50


def test_finds_minus_strand(genome):
    gene, chrom = genome
    hits = search([Record("gene", reverse_complement(gene))], [Record("chr1", chrom)])
    best = hits[0]
    assert best.s_start > best.s_end  # reported reversed, like BLAST
    assert 4900 <= best.s_end <= 5100


def test_random_query_finds_nothing_significant(rng, genome):
    _, chrom = genome
    hits = search(
        [Record("noise", random_dna(rng, 300))], [Record("chr1", chrom)], SearchParams(evalue=1e-5)
    )
    assert hits == []


def test_tabular_output_has_twelve_columns(genome):
    gene, chrom = genome
    out = io.StringIO()
    write_tabular(search([Record("g", gene)], [Record("c", chrom)]), out)
    assert all(len(line.split("\t")) == 12 for line in out.getvalue().splitlines())


def test_prebuilt_index_gives_same_hits(genome, tmp_path):
    gene, chrom = genome
    queries, db = [Record("g", gene)], [Record("c", chrom)]
    Index.build(db).save(tmp_path / "db.shoot")
    loaded = Index.load(tmp_path / "db.shoot")
    assert search(queries, loaded) == search(queries, db)


def test_index_word_size_mismatch_is_rejected(genome):
    _, chrom = genome
    with pytest.raises(ValueError, match="word_size"):
        search([Record("g", "ACGT" * 10)], Index.build([Record("c", chrom)], 12))


@pytest.mark.parametrize("use_index", [False, True])
def test_cli(tmp_path, genome, capsys, use_index):
    gene, chrom = genome
    (tmp_path / "q.fa").write_text(f">gene some description\n{gene}\n")
    (tmp_path / "db.fa").write_text(f">chr1\n{chrom[:6000]}\n{chrom[6000:]}\n")
    db = tmp_path / "db.fa"
    if use_index:
        assert main(["index", str(db), str(tmp_path / "db.shoot")]) == 0
        db = tmp_path / "db.shoot"
    assert main(["search", "-q", str(tmp_path / "q.fa"), "-d", str(db), "-e", "1e-10"]) == 0
    first = capsys.readouterr().out.splitlines()[0].split("\t")
    assert first[:2] == ["gene", "chr1"]
