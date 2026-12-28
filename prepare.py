"""Download PokerBench and write clean train, dev and test files to data/."""
import argparse
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

from cardsharp.hands import balanced, postflop_table, preflop_table, split

FILES = {"pre": ("preflop_60k_train_set", "preflop_1k_test_set", preflop_table),
         "post": ("postflop_500k_train_set", "postflop_10k_test_set", postflop_table)}


def load(name, folder):
    file = f"{name}_game_scenario_information.csv"
    path = Path(folder) / file if folder else hf_hub_download("RZ412/PokerBench", file, repo_type="dataset")
    return pd.read_csv(path, index_col=0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--folder", help="use CSV files that are already here")
    p.add_argument("--postflop", type=int, default=120_000, help="post-flop training hands to read")
    a = p.parse_args()
    out = Path("data")
    out.mkdir(exist_ok=True)
    pieces = {"train": [], "dev": [], "test": []}
    for stage, (train_file, test_file, table) in FILES.items():
        train, official = load(train_file, a.folder), load(test_file, a.folder)
        if stage == "post":
            train = train.sample(a.postflop, random_state=0)
        tables, official = split(table(pd.concat([train, official]))), table(official)
        seen = set(table(load(train_file, a.folder)).key) if stage == "pre" else None
        for part, sizes in {"train": (8000, 32000), "dev": (200, 600), "test": (500, 1500)}.items():
            chosen = tables[tables.split == part]
            pieces[part].append(balanced(chosen, sizes[stage == "post"], seed=1))
        official.drop(columns=["key", "group"]).to_json(out / f"official_{stage}.jsonl", orient="records", lines=True)
        if seen:
            print(f"official pre-flop test hands that are also in training: {official.key.isin(seen).mean():.1%}")
    for part, both in pieces.items():
        t = pd.concat(both).sample(frac=1, random_state=2)
        print(part, len(t), t.stage.value_counts().to_dict(), t.answer.value_counts().to_dict())
        t.drop(columns=["split"]).assign(key=t.key.map(repr), group=t.group.map(repr)).to_json(
            out / f"{part}.jsonl", orient="records", lines=True)


if __name__ == "__main__":
    main()
