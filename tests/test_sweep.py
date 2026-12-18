from src.lexicon import Lexicon
from src.models.common import clean_generation
from src.sweep import load_preds, naive_snap, run_model, save_preds, score

WORLD = Lexicon(["Napa", "Alcef", "Alcet", "Zentrax"])


class FakeModel:
    def predict(self, images):
        return [[(f"  \"{im}\" ", -0.1)] for im in images]


def test_run_save_load_roundtrip(tmp_path):
    preds, spi = run_model(FakeModel(), ["/x/P1.jpg", "/x/P2.jpg"], load_fn=lambda p: p.split("/")[-1],
                           batch_size=1, log_every=0)
    assert set(preds) == {"P1.jpg", "P2.jpg"} and spi >= 0
    save_preds(preds, tmp_path / "p.jsonl")
    assert load_preds(tmp_path / "p.jsonl") == preds


def test_naive_snap_trap():
    L_train = Lexicon(["Napa", "Alcef"])
    assert naive_snap("Napaa", L_train) == "Napa"
    assert naive_snap("Alcet", L_train) == "Alcef"  # unseen real drug snapped to a seen one
    assert naive_snap("qqqq", L_train) == "qqqq"


def test_score_rows():
    preds = {"a.jpg": [("Alcet", 0.0)], "b.jpg": [("Napa", 0.0)]}
    label = {"a.jpg": "Alcet", "b.jpg": "Napa"}
    rows = score(preds, ["a.jpg", "b.jpg"], label, WORLD, {"L_train": Lexicon(["Napa", "Alcef"])}, n_boot=50)
    raw, snap = rows
    assert raw["acc"] == 1.0 and raw["der"] == 0.0
    assert snap["acc"] == 0.5 and snap["der"] == 0.5  # naive snapping created a dangerous error


def test_clean_generation():
    assert clean_generation(' "Napa" \nextra') == "Napa"
    assert clean_generation("**TAB. BEKLO**") == "TAB. BEKLO"
    assert clean_generation("") == ""
    assert clean_generation("m-lulas 10 .") == "m-lulas 10"  # TrOCR's IAM habit
    assert clean_generation("Cap.") == "Cap."  # attached dot is part of labels
    assert clean_generation("TAB. BEKLO") == "TAB. BEKLO"
