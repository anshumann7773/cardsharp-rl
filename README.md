# Cardsharp

A small language model learned poker. Play ten hands against it and see who finds the solver's move more often.

**[Play it in your browser](https://anshumann7773.github.io/cardsharp-rl/)**

![A hand after both players have moved: you folded, Cardsharp and the solver called](docs/img/hand.png)

Every hand on the page was kept out of the training. The moves shown for Cardsharp are the model's own answers on
those hands, saved in `results/`. The tests recompute the scores of all six trained and untrained versions from them.

## Results

[Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B), trained in different ways, on the same 1,958 unseen hands.
A solver, a program that works out near-perfect play, decides what is right.

| Version | Finds the solver's move |
| --- | ---: |
| Not trained | 37.1% |
| Not trained, thinks first | 40.5% |
| A fixed habit that never looks at the cards | 52% |
| Learned from rewards | 51.8% |
| Learned from rewards, thinks first | 52.0% |
| Shown the solver's moves, 4,800 hands | 61.5% |
| **Shown the solver's moves, all 37,326 hands** | **74.1%** |

Each version was trained once, so small differences mean little. The two versions that learned from rewards score
the same as the fixed habit, because that is what they became: they check when it is free, call when they can,
and raise almost only when folding is the only other choice.

## Why learning from rewards failed

The model tries eight moves on a hand and learns from which ones earned more. That only works while the tries differ.
After about 40 of 600 steps all eight were nearly always the same move, the comparison was empty and the learning
stopped.

![Share of hands where all eight tries earned the same: 40% at the start, close to 100% from step 40](docs/img/collapse.svg)

`explore.py` is the second attempt: it pays the model a small bonus for staying undecided. It failed too, partly because
of a mistake in my check, which rejected good settings over a missing tag and picked a weak one. On the test hands it
scored 40.6%, or 52.0% if the tag is ignored. Rewards on top of the best version gave 72.7%, no better than the 74.1%
it started from. The check is fixed, but the better setting has not had a full run yet.
[The details](results/README.md)

## The data, and a leak

The hands come from [PokerBench](https://huggingface.co/datasets/RZ412/PokerBench) (Apache 2.0), described in
[this paper](https://arxiv.org/abs/2501.08328).

79.5% of its official pre-flop test hands are also in its training set, if you ignore which suit is called what.
A model could remember those instead of learning poker. So this project makes its own test set: whole flops, and
whole pre-flop betting lines, are kept out of training.

## What the score leaves out

- Bets, raises and all-ins count as one move, so the size of a bet is not judged.
- A solver often mixes moves. The data names one best move, and only that one counts.
- Matching the solver on single hands is not the same as winning money at a table.

## Play it

<img src="docs/img/phone.png" width="300" alt="The start of a hand on a phone">

```bash
python -m http.server -d docs     # then open http://localhost:8000
```

## Train it

```bash
pip install -r requirements.txt
python prepare.py                 # download the hands, make the splits
python -m pytest -q
./run_all.sh                      # every result above, about 5 hours on one L4 GPU
./run_more.sh                     # the second attempt, explore.py
python page.py                    # rebuild the page from the results
```

A run that is interrupted goes on from its last checkpoint.

| File | What it does |
| --- | --- |
| `cardsharp/hands.py` | turns the dataset into questions and splits it without leaks |
| `cardsharp/score.py` | asks, reads the move, gives the reward |
| `train.py` | training on the solver's moves, or on rewards with GRPO |
| `explore.py` | learning from rewards with a bonus for exploring |
| `evaluate.py` | plays the test hands and saves every answer |
| `docs/` | the page |

The typeface is [Jost](https://github.com/indestructible-type/Jost) (SIL Open Font License).

Built with help from AI tools.
