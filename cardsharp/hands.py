"""Turn PokerBench's tables into questions, and split them without leaks."""
import hashlib
import itertools
import re

import pandas as pd

ACTIONS = ("fold", "check", "call", "raise")
RANKS = {"T": "10", "J": "jack", "Q": "queen", "K": "king", "A": "ace"}
SUITS = {"s": "spades", "h": "hearts", "d": "diamonds", "c": "clubs"}


def cards(text):
    return re.findall(r"[2-9TJQKA][shdc]", str(text))


def action(move):
    """Map any move in the data ("Bet 24", "13.0bb", "allin") to one of ACTIONS."""
    word = str(move).strip().lower().split()[0]
    return word if word in ("fold", "check", "call") else "raise"


def canonical(*groups):
    """Rename suits so that hands that differ only in suit names look the same."""
    names = []
    for order in itertools.permutations("shdc"):
        rename = dict(zip("shdc", order))
        names.append(tuple(tuple(sorted(c[0] + rename[c[1]] for c in g)) for g in groups))
    return min(names)


def bucket(key):
    """A stable number from 0 to 99 for a key, the same on every machine."""
    return int(hashlib.sha256(repr(key).encode()).hexdigest(), 16) % 100


def split_of(key):
    b = bucket(key)
    return "test" if b < 10 else "dev" if b < 15 else "train"


def say(card):
    return f"{RANKS.get(card[0], card[0])} of {SUITS[card[1]]}"


def say_all(group):
    return ", ".join(say(c) for c in group)


def tell_preflop(line):
    """"HJ/2.0bb/BB/call" becomes "HJ raises to 2 chips, BB calls"."""
    parts = str(line).split("/") if isinstance(line, str) and line else []
    verbs = {"fold": "folds", "call": "calls", "check": "checks", "allin": "goes all in"}
    told = []
    for who, move in zip(parts[::2], parts[1::2]):
        told.append(f"{who} {verbs[move]}" if move in verbs
                    else f"{who} raises to {float(move.removesuffix('bb')):g} chips")
    return ", ".join(told) or "nobody has acted yet"


def tell_postflop(line, turn, river):
    """Walk through the betting, naming each new card only when it is dealt."""
    verbs = {"CHECK": "checks", "CALL": "calls", "FOLD": "folds", "BET": "bets", "RAISE": "raises to"}
    streets, coming = [[]], [("Turn", turn), ("River", river)]
    heads = ["Flop betting"]
    parts = [p for p in str(line).split("/") if p]
    i = 0
    while i < len(parts):
        if parts[i] == "dealcards":
            name, card = coming.pop(0)
            heads.append(f"{name}: {say(card)}. Betting")
            streets.append([])
            i += 2
            continue
        who, verb, *amount = parts[i].split("_")
        who = "the first player" if who == "OOP" else "the last player"
        streets[-1].append(" ".join([who, verbs[verb], *amount]))
        i += 1
    return "\n".join(f"{h}: {', '.join(s) or 'none yet'}." for h, s in zip(heads, streets))


def legal(moves):
    found = {action(m) for m in re.findall(r"'([^']+)'", moves)}
    return [a for a in ACTIONS if a in found]


def preflop_table(frame):
    rows = []
    for r in frame.itertuples():
        hole = cards(r.hero_holding)
        rows.append({
            "stage": "preflop",
            "situation": (f"Six players, 100 chips each. Blinds are 0.5 and 1.\nYou are {r.hero_pos}. "
                          f"Your cards: {say_all(hole)}.\nBefore the flop: {tell_preflop(r.prev_line)}.\n"
                          f"The pot is {float(r.pot_size):g} chips."),
            "legal": legal(r.available_moves), "answer": action(r.correct_decision),
            "key": (str(r.prev_line), r.hero_pos, canonical(hole)),
            "group": (str(r.prev_line), r.hero_pos)})
    return pd.DataFrame(rows)


def postflop_table(frame):
    rows = []
    for r in frame.itertuples():
        hole, flop = cards(r.holding), cards(r.board_flop)
        dealt = str(r.postflop_action).count("dealcards")
        later = [cards(r.board_turn), cards(r.board_river)][:dealt]
        place = "first" if r.hero_position == "OOP" else "last"
        rows.append({
            "stage": r.evaluation_at.lower(),
            "situation": (f"Six players, 100 chips each. Two are left, and you act {place} on every street.\n"
                          f"Your cards: {say_all(hole)}.\nBefore the flop: {tell_preflop(r.preflop_action)}.\n"
                          f"Flop: {say_all(flop)}.\n"
                          f"{tell_postflop(r.postflop_action, r.board_turn, r.board_river)}\n"
                          f"The pot is {float(r.pot_size):g} chips."),
            "legal": legal(r.available_moves), "answer": action(r.correct_decision),
            "key": (r.preflop_action, r.postflop_action, r.hero_position, canonical(flop, *later, hole)),
            "group": canonical(flop)})
    return pd.DataFrame(rows)


def split(table):
    """Whole flops (or whole pre-flop betting lines) go to one side only."""
    table = table[table.legal.map(len) > 1].drop_duplicates("key")  # one legal move is no decision
    return table.assign(split=table.group.map(split_of))


def balanced(table, count, seed):
    """The same number of hands for each right answer, in random order."""
    each = count // table.answer.nunique()
    parts = [g.sample(min(each, len(g)), random_state=seed) for _, g in table.groupby("answer")]
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)
