"""Write the page's files from the results: docs/hands.json, docs/scores.json and docs/img/collapse.svg."""
import json
import re
from pathlib import Path

from cardsharp.score import read_move

ORDER = ["SB", "BB", "UTG", "HJ", "CO", "BTN"]  # who acts first after the flop
NAMES = {"SB": "small blind", "BB": "big blind", "UTG": "under the gun", "HJ": "hijack", "CO": "cutoff",
         "BTN": "button"}
RANKS = {"10": "T", "jack": "J", "queen": "Q", "king": "K", "ace": "A"}
CARD = re.compile(r"(\d+|jack|queen|king|ace) of (spades|hearts|diamonds|clubs)")
YOURS = {"raises": "raise", "calls": "call", "checks": "check", "bets": "bet", "goes": "go", "folds": "fold"}


def cards(text):
    return [RANKS.get(r, r) + s[0] for r, s in CARD.findall(text)]


def tell(text, me, them=None):
    """"SB raises to 3 chips, BB calls" from the player's own seat: "you raise to 3, big blind calls"."""
    told = []
    for part in text.rstrip(".").replace(" chips", "").split(", "):
        for who in ("the first player", "the last player", *ORDER):
            if part.startswith(who + " "):
                verb, *rest = part[len(who) + 1:].split(" ")
                if who == me:
                    part = " ".join(["you", YOURS[verb], *rest])
                elif them:
                    part = " ".join(["they", YOURS[verb], *rest])
                else:
                    part = " ".join([NAMES[who], verb, *rest])
                break
        told.append(part)
    line = ", ".join(told)
    return line[0].upper() + line[1:]


def hand(row):
    lines = row["situation"].split("\n")
    find = {line.split(":")[0]: line.split(": ", 1)[1] for line in lines if ": " in line}
    out = {"stage": row["stage"], "board": [], "story": [], "legal": row["legal"], "answer": row["answer"],
           "pot": float(re.search(r"The pot is ([\d.]+)", row["situation"])[1])}
    before = find["Before the flop"]
    if row["stage"] == "preflop":
        seat = re.search(r"You are (\w+)\.", row["situation"])[1]
        out["you"] = cards(lines[1])
        out["story"].append(["Seat", NAMES[seat][0].upper() + NAMES[seat][1:]])
        out["story"].append(["Before the flop", tell(before, seat)])
        return out
    first = "you act first" in lines[0]
    pair = sorted({s for s in ORDER if re.search(rf"\b{s}\b", before)}, key=ORDER.index)
    assert len(pair) == 2, before
    out["you"] = cards(find["Your cards"])
    out["story"].append(["Before the flop", tell(before, pair[0 if first else 1])])
    me = "the first player" if first else "the last player"
    out["board"] = cards(find["Flop"])
    out["story"].append(["Flop", tell(find["Flop betting"], me, "they")])
    for street in ("Turn", "River"):
        if street in find:
            card, betting = find[street].split(". Betting: ")
            out["board"] += cards(card)
            out["story"].append([street, tell(betting, me, "they")])
    return out


def collapse_svg(runs):
    """How often all eight tries on a hand got the same reward, over training."""
    w, h, left, top, wide, high = 760, 300, 56, 56, 680, 190
    x, y = (lambda s: left + wide * s / 600), (lambda v: top + high * (1 - v))
    points = [(p["step"], p["nothing_to_compare"]) for p in runs["rl"]]
    line = " ".join(f"{x(s):.1f},{y(v):.1f}" for s, v in points)
    grid = "".join(f'<line x1="{left}" x2="{left + wide}" y1="{y(v)}" y2="{y(v)}" stroke="#D3C6B0"/>'
                   f'<text x="{left - 10}" y="{y(v) + 4}" text-anchor="end">{v:.0%}</text>' for v in (0, .5, 1))
    ticks = "".join(f'<text x="{x(s)}" y="{top + high + 22}" text-anchor="middle">{s}</text>'
                    for s in range(0, 601, 100))
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" font-family="Jost,Futura,Avenir,'
            f'sans-serif" font-size="13" fill="#6B5D4C"><rect width="{w}" height="{h}" fill="#E8DFCF"/>'
            f'<text x="{left}" y="28" font-size="16" fill="#2C2620">Hands where all eight tries earned the same, '
            f'so there was nothing to learn from</text>{grid}{ticks}'
            f'<text x="{left + wide}" y="{h - 8}" text-anchor="end">training step</text>'
            f'<polyline points="{line}" fill="none" stroke="#8E2F2B" stroke-width="2" stroke-linejoin="round"/></svg>')


def main():
    rows = [json.loads(line) for line in open("data/test.jsonl")]
    results = {p.stem: json.loads(p.read_text()) for p in Path("results").glob("*.json") if p.stem != "collapse"}
    full = {k: v for k, v in results.items() if v.get("hands") == len(rows)}
    hands = []
    for i, row in enumerate(rows):
        hands.append(hand(row) | {"ai": read_move(full["sft_all"]["replies"][i]),
                                  "untrained": read_move(full["before"]["replies"][i])})
    Path("docs/hands.json").write_text(json.dumps(hands, separators=(",", ":")))
    Path("docs/scores.json").write_text(json.dumps({k: v["accuracy"] for k, v in full.items()}, indent=1))
    Path("docs/img/collapse.svg").write_text(collapse_svg(json.loads(Path("results/collapse.json").read_text())))
    print(len(hands), "hands,", sum(h["ai"] == h["answer"] for h in hands) / len(hands))


if __name__ == "__main__":
    main()
