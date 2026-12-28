import json
from pathlib import Path

import pytest

from cardsharp.hands import action, canonical, legal, tell_postflop, tell_preflop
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
