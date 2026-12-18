from src.lexicon import ABSTAIN_TOKEN, Lexicon
from src.postprocess import Policy, apply_policy, disagreement, select

LEX = Lexicon(["Napa", "Napa Extra", "Algin", "Seclo 20", "Maxpro"])


def test_noop_policy_returns_top1_as_read():
    assert apply_policy([("Napa Extro", -0.1)], None, LEX, Policy()) == "Napa Extro"


def test_empty_or_blank_reading_abstains():
    assert apply_policy([], None, LEX, Policy()) == ABSTAIN_TOKEN
    assert apply_policy([(" - ", -0.1)], None, LEX, Policy()) == ABSTAIN_TOKEN


def test_disagreement_with_zero_shot_abstains():
    p = Policy(tau=0.5)
    assert apply_policy([("Algin", -0.1)], [("Algin", -0.2)], LEX, p) == "Algin"
    assert apply_policy([("Algin", -0.1)], [("Dominix", -0.2)], LEX, p) == ABSTAIN_TOKEN
    assert apply_policy([("Algin", -0.1)], [], LEX, p) == ABSTAIN_TOKEN  # zero-shot read nothing


def test_low_score_abstains():
    assert apply_policy([("Algin", -0.9)], None, LEX, Policy(min_score=-0.5)) == ABSTAIN_TOKEN


def test_resolve_snap_uses_lexicon_display_form():
    assert apply_policy([("seclo-20", -0.1)], None, LEX, Policy(snap="resolve")) == "Seclo 20"
    assert apply_policy([("Zzyzx", -0.1)], None, LEX, Policy(snap="resolve")) == "Zzyzx"


def test_nbest_snap_respects_margin():
    ft = [("Maxpra", -0.10), ("Maxpro", -0.25), ("Napa", -0.3)]
    assert apply_policy(ft, None, LEX, Policy(snap="nbest", nbest_margin=0.2)) == "Maxpro"
    assert apply_policy(ft, None, LEX, Policy(snap="nbest", nbest_margin=0.1)) == "Maxpra"


def test_disagreement_is_symmetric_and_bounded():
    assert disagreement("Napa", "napa") == 0
    assert disagreement("Napa", "Algin") == disagreement("Algin", "Napa") <= 1
    assert disagreement("", "") == 0


def test_select_prefers_policy_that_avoids_danger():
    world = Lexicon(["Napa", "Napo", "Algin"])
    items = [  # unseen-like: fine-tuned model writes another real drug, zero-shot disagrees
        {"split": "u", "gt": "Napo", "ft": [("Napa", -0.1)], "zs": [("Kxlo", -0.5)]},
        {"split": "u", "gt": "Algin", "ft": [("Algin", -0.1)], "zs": [("Algin", -0.2)]},
    ]
    best, rows = select(items, {"L": world}, world)
    assert best.tau is not None  # abstaining on disagreement beats U = 0.5 - 5 * 0.5
    assert rows[0]["mean_U"] == 0.5
