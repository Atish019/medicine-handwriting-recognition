from src.splits import base, make_splits


def test_base_groups_variants():
    assert base("Clavusef 500") == base("clavusef") == "clavusef"
    assert base("Calboral DX") == base("calboral")
    assert base("Neuro-B") == "neurob"
    assert base("m-lucas 10") == "mlucas"
    assert base("Tablet") == "tablet"  # a lone form word is kept
    assert base("Injection") == "injection"
    assert base("500") == "500"
    # dosage-form prefixes (with punctuation) must not create their own group
    assert base("Tab. Algin") == base("algin") == "algin"
    assert base("cap. Esprazo") == base("Cap Esprazo") == "esprazo"
    assert base("Tab. Amitip 10") == "amitip"


def test_split_is_grouped_and_deterministic():
    rows = [(f"P{i}.jpg", f"Drug{i % 60} {i % 3}0") for i in range(600)]
    a = make_splits(rows, seed=1)
    b = make_splits(rows, seed=1)
    assert a == b
    g = {fn: base(t) for fn, t in rows}
    unseen = {g[f] for f, s in a.items() if s == "val_unseen"}
    train = {g[f] for f, s in a.items() if s == "train"}
    seen = {g[f] for f, s in a.items() if s == "val_seen"}
    assert unseen and not (unseen & train)
    assert seen <= train
