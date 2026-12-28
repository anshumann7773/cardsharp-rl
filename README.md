# Cardsharp

A small language model learns poker by reinforcement learning. It makes a move, gets a reward when the move
matches what a poker solver would do, and tries again.

**Status:** the data, the scoring and the training code work. The training runs on a GPU have not been done yet,
so there are no results here so far.

## The question

Can a model with 1.7 billion parameters get better at poker decisions from rewards alone, and is that better than
simply showing it the right answers? Three versions of [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B)
will play the same unseen hands:

| Version | How it learns |
| --- | --- |
| Before | not trained |
| Ordinary training | is shown the solver's move |
| Reinforcement learning | tries moves and only gets a reward, with and without thinking in words first |

## The data, and a leak

The hands come from [PokerBench](https://huggingface.co/datasets/RZ412/PokerBench) (Apache 2.0), described in
[this paper](https://arxiv.org/abs/2501.08328). A solver has worked out the best move for each one.

79.5% of its official pre-flop test hands are also in its training set, if you ignore which suit is called what.
A model could remember those instead of learning poker. So this project makes its own test set: whole flops, and
whole pre-flop betting lines, are kept out of training. `tests/` checks that nothing crosses over.

How the 1,958 test hands are scored:

- Always picking the most common answer for the moves that are allowed, without looking at the cards, gets 52%.
- A move counts only if it is allowed and written in the right form. Bets, raises and all-ins count as one move,
  so the size of a bet is not judged.

## Run it

```bash
pip install -r requirements.txt
python prepare.py                                         # download the hands, make the splits
python -m pytest -q
python evaluate.py --name before                          # the untrained model
python train.py sft --out runs/sft                        # ordinary training
python train.py rl --think --out runs/rl_think            # reinforcement learning
python evaluate.py --name rl_think --think --adapter runs/rl_think
```

Training needs a GPU.

I built this project with the help of an AI coding assistant.
