from src.lexicon import Lexicon
from src.rl.env import TranscriptionEnv, grpo_rows, make_reward_fn
from src.rl.reward import REWARD_V1, REWARD_V2, classify, format_violation, reward

WORLD = Lexicon(["Napa", "Napa Extra", "Nexum 20", "Moxigram E/D", "Algin"])


def test_categories_and_v2_values():
    assert classify("napa", "Napa", WORLD)[0] == "correct" and reward("napa", "Napa", WORLD) == 1
    assert classify("Napaa", "Napa", WORLD)[0] == "near_correct" and reward("Napaa", "Napa", WORLD) == 0
    assert classify("Nexum 20", "Napa", WORLD)[0] == "dangerous" and reward("Nexum 20", "Napa", WORLD) == -5
    assert classify("Zzyzx", "Napa", WORLD)[0] == "safe_miss" and reward("Zzyzx", "Napa", WORLD) == -0.1
    assert classify(" UNSURE ", "Napa", WORLD)[0] == "abstain" and reward("UNSURE", "Napa", WORLD) == 0


def test_v1_gave_partial_credit():
    assert reward("Napaa", "Napa", WORLD, REWARD_V1) == 0.3
    assert reward("Zzyzx", "Napa", WORLD, REWARD_V1) == 0.0


def test_abstain_beats_every_wrong_answer_in_v2():
    wrong = [REWARD_V2.value(c) for c in ("near_correct", "safe_miss", "dangerous", "format")]
    assert all(REWARD_V2.abstain >= w for w in wrong)
    assert REWARD_V2.abstain > REWARD_V2.safe_miss  # a disguised abstention never pays


def test_format_rules():
    assert format_violation("") == "empty"
    assert format_violation("Napa\nAlgin") == "multiline"
    assert format_violation("x" * 41) == "too_long"
    for hedge in ("Napa / Algin", "Napa or Algin", "Napa, Algin", "Napa; Algin"):
        assert format_violation(hedge) == "hedge", hedge
    assert format_violation("Nаpa") == "charset"  # Cyrillic a
    assert format_violation("Moxigram E/D") is None  # a real label with '/'
    assert format_violation("Neuro-B (500mg) 5%") is None


def test_danger_uses_resolution_not_exact_membership():
    # "Nexum 2O" (letter O) is not in the lexicon but still reads as Nexum 20
    assert classify("Nexum 2O", "Napa", WORLD)[0] == "dangerous"


def test_env_and_trl_reward_fn(tmp_path):
    env = TranscriptionEnv([("unused.jpg", "Algin")], WORLD)
    r, info = env.step(0, "Algin")
    assert r == 1 and info["category"] == "correct" and info["resolved"] == "algin"
    fn = make_reward_fn(WORLD)
    completions = ["Algin", [{"role": "assistant", "content": "Napa"}],
                   [{"role": "assistant", "content": [{"type": "text", "text": "UNSURE"}]}]]
    assert fn(completions=completions, gt=["Algin", "Algin", "Algin"]) == [1.0, -5.0, 0.0]
    row = grpo_rows([("a.jpg", "Algin")])[0]
    assert row["gt"] == "Algin" and row["prompt"][0]["content"][0] == {"type": "image"}


def test_auroc_and_evidence_summary():
    from src.rl.evidence import analyze, auroc

    assert auroc([0.9, 0.8, 0.1, 0.2], [True, True, False, False]) == 1.0
    assert auroc([0.5, 0.5], [True, False]) == 0.5
    assert auroc([1, 2], [True, True]) is None
    recs = [  # image a: mixed group (one correct sample); image b: all samples identical
        {"filename": "a", "greedy": [["Napa", -0.1]], "samples": [["Napa", -0.1], ["Nexum 20", -0.9]]},
        {"filename": "b", "greedy": [["Zzyzx", -0.5]], "samples": [["UNSURE", -0.3], ["UNSURE", -0.3]]},
    ]
    m = analyze(recs, {"a": "Napa", "b": "Algin"}, WORLD)
    assert m["greedy_acc"] == 0.5 and m["pass_at_k"] == 0.5 and m["sample_acc"] == 0.25
    assert m["mixed_frac"] == 0.5 and m["any_dangerous"] == 0.5 and m["auroc_logprob"] == 1.0
