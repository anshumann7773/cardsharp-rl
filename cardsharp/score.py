"""Ask the question, read the answer, give the reward."""
import re

from .hands import ACTIONS

MOVE = re.compile(r"<move>\s*(fold|check|call|raise)\s*</move>", re.I)


def question(situation, legal, think):
    how = ("Think in at most three short sentences: what you hold, what the other player may hold, "
           "and the price. Then write one word, your move, between <move> and </move>." if think else
           "Reply with one word, your move, between <move> and </move>.")
    return (f"You are playing no-limit Texas hold'em.\n\n{situation}\n\n"
            f"It is your turn. You may {', '.join(legal[:-1])} or {legal[-1]}. {how}")


def read_move(text):
    """The move in the reply, or None unless there is exactly one."""
    found = MOVE.findall(text)
    return found[0].lower() if len(found) == 1 else None


def reward(text, answer, legal):
    """1 for the solver's move, 0 for another legal one, -0.5 for no readable or an illegal move."""
    move = read_move(text)
    if move is None or move not in legal:
        return -0.5
    return float(move == answer)


def balanced_accuracy(moves, answers):
    """Accuracy per right answer, then averaged, so always folding can't look good."""
    rates = []
    for a in ACTIONS:
        hits = [m == a for m, y in zip(moves, answers) if y == a]
        if hits:
            rates.append(sum(hits) / len(hits))
    return sum(rates) / len(rates)
