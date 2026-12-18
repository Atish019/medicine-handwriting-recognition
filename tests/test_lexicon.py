from pathlib import Path

from src.lexicon import Lexicon, key, load_lexicon, norm


def test_norm_and_key():
    assert norm("  Neuro-B  ") == "neuro-b"
    assert norm("Xinc   B") == "xinc b"
    assert key("Aristovit -B") == key("aristovit-b") == "aristovitb"
    assert norm("Ａlgin") == "algin"  # fullwidth A folded by NFKC


def test_dedupe_by_key():
    lex = Lexicon(["Algin", "algin", "Calboral DX", "Calboral Dx"])
    assert len(lex) == 2
    assert lex.display["algin"] == "Algin"  # first spelling kept


def test_resolve_exact_and_near():
    lex = Lexicon(["Napa", "Omeprazole", "Ceftriaxone"])
    assert lex.resolve("napa") == "napa"
    assert lex.resolve("Napaa") == "napa"  # 1 edit, len<=5 budget 1
    assert lex.resolve("Omeprazol") == "omeprazole"
    assert lex.resolve("Omprazle") == "omeprazole"  # 2 edits, long name
    assert lex.resolve("Napxyz") is None  # too far
    assert lex.resolve("") is None


def test_resolve_ambiguous_is_none():
    lex = Lexicon(["Alcef", "Alcet"])
    assert lex.resolve("Alcex") is None  # equidistant -> flagged, not guessed
    assert lex.resolve("Alcef") == "alcef"


def test_load_txt_and_csv(tmp_path: Path):
    t = tmp_path / "lex.txt"
    t.write_text("Napa\n# comment\n\nAlgin\n")
    assert set(load_lexicon(t).keys) == {"napa", "algin"}

    c = tmp_path / "labels.csv"
    c.write_text("Images,Text\nP1.jpg,Napa\nP2.jpg,Clavusef 500\n")
    assert set(load_lexicon(c).keys) == {"napa", "clavusef500"}

    c2 = tmp_path / "names.csv"
    c2.write_text("name,class\nNapa,a\nAlgin,b\n")
    assert set(load_lexicon(c2).keys) == {"napa", "algin"}
