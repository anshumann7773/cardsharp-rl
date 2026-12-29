import json
from pathlib import Path

import pandas as pd
import pytest

from cardsharp.hands import action, canonical, legal, split, tell_postflop, tell_preflop
from cardsharp.score import balanced_accuracy, question, read_move, reward


def test_moves_are_grouped():
    assert [action(m) for m in ("Bet 24", "13.0bb", "allin", "Raise 41", "Call", "Check")] == \
        ["raise"] * 4 + ["call", "check"]
    assert legal("['Fold', 'Call', 'Raise 41']") == ["fold", "call", "raise"]


def test_suit_names_do_not_matter_but_suitedness_does():
    assert canonical(["Ks", "7h", "2d"], ["Ah", "Qh"]) == canonical(["2c", "Kd", "7s"], ["Qs", "As"])
    assert canonical(["Ah", "Kh"]) != canonical(["Ah", "Kd"])


def test_story():
    assert tell_preflop("UTG/2.0bb/BTN/call/BB/allin") == "UTG raises to 2 chips, BTN calls, BB goes all in"
    told = tell_postflop("OOP_CHECK/IP_BET_5/OOP_CALL/dealcards/Jc/OOP_CHECK", "Jc", "7c")
    assert "Turn: jack of clubs" in told and "clubs" not in told.split("Turn")[0]
    assert "7 of clubs" not in told, "a card that is not dealt yet must stay hidden"


def test_reward():
    legal_moves = ["fold", "call"]
    assert reward("I am behind. <move>Fold</move>", "fold", legal_moves) == 1
    assert reward("<move>call</move>", "fold", legal_moves) == 0
    for bad in ("fold", "", "<move>raise</move>", "<move>fold</move><move>call</move>"):
        assert reward(bad, "fold", legal_moves) == -0.5
    assert read_move("<move>all in</move>") is None


def test_always_folding_scores_a_quarter():
    assert balanced_accuracy(["fold"] * 8, ["fold"] * 5 + ["call", "check", "raise"]) == 0.25


def test_the_same_flop_with_other_suits_stays_on_one_side():
    flops = [[a + "s", b + "h", c + "d"] for a in "AKQJT98" for b in "AKQJT98" for c in "AKQJT98"]
    other = str.maketrans("shd", "dch")
    rows = [{"key": (i, k), "group": canonical(f), "legal": ["fold", "call"]} for i, flop in enumerate(flops)
            for k, f in enumerate((flop, [c.translate(other) for c in flop]))]
    table = split(pd.DataFrame(rows))
    assert set(table.split) == {"train", "dev", "test"}
    assert (table.groupby("group").split.nunique() == 1).all()


@pytest.mark.parametrize("file", sorted(Path("results").glob("*.json")), ids=lambda p: p.stem)
def test_every_published_score_follows_from_the_saved_answers(file):
    saved, hands = json.loads(file.read_text()), json.loads(Path("docs/hands.json").read_text())
    if "replies" not in saved:
        pytest.skip("not a score")
    right = [read_move(r) == h["answer"] for r, h in zip(saved["replies"], hands, strict=True)]
    assert sum(right) / len(right) == pytest.approx(saved["accuracy"])
    assert f"{saved['accuracy']:.1%}" in Path("README.md").read_text()


@pytest.mark.skipif(not Path("data/test.jsonl").exists(), reason="run prepare.py first")
def test_no_leaks():
    parts = {p: [json.loads(x) for x in open(f"data/{p}.jsonl")] for p in ("train", "dev", "test")}
    groups = {p: {r["group"] for r in rows} for p, rows in parts.items()}
    assert not groups["train"] & groups["test"] and not groups["train"] & groups["dev"]
    assert not groups["dev"] & groups["test"]
    for rows in parts.values():
        for r in rows:
            assert r["answer"] in r["legal"]
            assert "nan" not in question(r["situation"], r["legal"], True)


def test_exploring_pays_and_only_better_tries_are_pushed_up():
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    from explore import policy_loss
    raw = torch.zeros(1, 4, requires_grad=True)
    loss, entropy = policy_loss(raw.log_softmax(1), torch.tensor([[0, 1]]), torch.tensor([[1.0, 0.0]]), 0.0)
    loss.backward()
    assert raw.grad[0, 0] < 0 < raw.grad[0, 1]
    assert entropy.item() == pytest.approx(1.3863, abs=1e-3)
    raw = torch.tensor([[3.0, 0.0, 0.0, 0.0]], requires_grad=True)
    policy_loss(raw.log_softmax(1), torch.tensor([[0, 0]]), torch.tensor([[1.0, 1.0]]), 0.1)[0].backward()
    assert raw.grad[0, 0] > 0


def test_the_page_tells_a_hand_from_your_seat():
    from page import hand
    got = hand({"stage": "turn", "legal": ["fold", "call", "raise"], "answer": "call", "situation":
                "Six players, 100 chips each. Two are left, and you act last on every street.\n"
                "Your cards: ace of diamonds, 10 of spades.\nBefore the flop: SB raises to 3 chips, BB calls.\n"
                "Flop: 10 of hearts, 3 of spades, 2 of diamonds.\n"
                "Flop betting: the first player checks, the last player checks.\n"
                "Turn: ace of clubs. Betting: the first player bets 12.\nThe pot is 18 chips."})
    assert got["you"] == ["Ad", "Ts"] and got["board"] == ["Th", "3s", "2d", "Ac"] and got["pot"] == 18
    assert got["story"] == [["Before the flop", "Small blind raises to 3, you call"],
                            ["Flop", "They check, you check"], ["Turn", "They bet 12"]]
