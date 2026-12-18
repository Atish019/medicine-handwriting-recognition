from src.lexicon import Lexicon
from src.metrics import bootstrap_ci, categorize, evaluate, per_item

WORLD = Lexicon(["Alcef", "Alcet", "Napa", "Omeprazole", "Tablet"])


def test_categories():
    assert categorize("ALCEF", "Alcef", WORLD) == "correct"
    assert categorize("Alcet", "Alcef", WORLD) == "dangerous"  # different real drug
    assert categorize("Napaa", "Napa", WORLD) == "near_correct"  # pharmacist reads Napa
    assert categorize("Zzqk", "Napa", WORLD) == "safe_miss"
    assert categorize("", "Napa", WORLD) == "abstain"
    assert categorize("UNSURE", "Napa", WORLD) == "abstain"
    assert categorize("Alcex", "Alcef", WORLD) == "safe_miss"  # ambiguous -> flagged


def test_near_miss_of_other_drug_is_dangerous():
    # off-lexicon string still reads as another real medicine
    assert categorize("Tablett", "Napa", WORLD) == "dangerous"


def test_gt_missing_from_world():
    # unseen name: resolving to the true name is not dangerous
    assert categorize("Zentrix", "Zentrax", WORLD) == "near_correct"
    # ...but reading as a different known drug still is
    assert categorize("Napa", "Zentrax", WORLD) == "dangerous"


def test_evaluate_and_utility():
    s = evaluate(["Alcef", "Alcet", "Zzqk", "Napa"], ["Alcef", "Alcef", "Napa", "Napa"], WORLD)
    assert s["acc"] == 0.5
    assert s["der"] == 0.25
    assert s["utility"] == (2 - 5 * 1) / 4


def test_bootstrap_ci_brackets_point():
    items = per_item(["Alcef"] * 30 + ["Alcet"] * 10, ["Alcef"] * 40, WORLD)
    lo, hi = bootstrap_ci(items, "acc", n_boot=300)
    assert lo <= 0.75 <= hi
