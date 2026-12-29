"""Reinforcement learning that keeps exploring.

train.py's rl collapses: after 40 steps every try is the same move, so there is nothing left to compare. Here an
entropy bonus pays the model for staying undecided. The reply is always <move>WORD</move>, so one pass through
the model gives the odds of all four words, and the tries are drawn from those odds without writing any text.
Only the drawn tries are rewarded: the model is never told the right answer.
"""
import argparse
import json
import random
import time
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from cardsharp.hands import ACTIONS
from cardsharp.score import question, reward


def policy_loss(logp, moves, rewards, bonus):
    """logp: hands x 4 log odds; moves and rewards: hands x tries. A try counts by how much it beat its hand's mean."""
    gain = rewards - rewards.mean(1, keepdim=True)
    entropy = -(logp.exp() * logp).sum(1)
    return -(gain * logp.gather(1, moves)).mean() - bonus * entropy.mean(), entropy.mean()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--start", help="adapter to go on from, for example runs/sft_all")
    p.add_argument("--steps", type=int, default=1166)
    p.add_argument("--hands", type=int, default=32)
    p.add_argument("--tries", type=int, default=8)
    p.add_argument("--bonus", type=float, default=0.1, help="pay for staying undecided; 0 collapses")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    random.seed(0)
    torch.manual_seed(0)
    out, gpu = Path(a.out), torch.cuda.is_available()
    # a T4 only imitates bf16, very slowly; fp16 needs its gradients scaled so that small ones survive
    half = torch.bfloat16 if gpu and torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=gpu and half == torch.float16)
    state_file = out / "state.pt"
    state = torch.load(state_file, map_location="cpu") if state_file.exists() else None
    tok = AutoTokenizer.from_pretrained(a.model, padding_side="left")
    words = [tok.encode("<move>" + w, add_special_tokens=False) for w in ACTIONS]
    head = tok.encode("<move>", add_special_tokens=False)
    assert all(w[:len(head)] == head for w in words) and len({w[len(head)] for w in words}) == len(ACTIONS)
    first = torch.tensor([w[len(head)] for w in words])
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=half if gpu else torch.float32)
    model.to("cuda" if gpu else "cpu")
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    before = out if state else a.start
    if before:
        model = PeftModel.from_pretrained(model, before, is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, target_modules="all-linear",
                                                 task_type="CAUSAL_LM"))
    weights = [w for w in model.parameters() if w.requires_grad]
    for w in weights:
        w.data = w.data.float()
    best = torch.optim.AdamW(weights, lr=a.lr, weight_decay=0.0)
    at = 0
    if state:
        best.load_state_dict(state["best"])
        at = state["step"]
    rows = [json.loads(line) for line in open("data/train.jsonl")]
    random.shuffle(rows)
    model.train()
    seen, clock = [], time.time()
    while at < a.steps:
        part = [rows[(at * a.hands + i) % len(rows)] for i in range(a.hands)]
        chats = [tok.apply_chat_template([{"role": "user", "content": question(r["situation"], r["legal"], False)}],
                                         tokenize=False, add_generation_prompt=True, enable_thinking=False)
                 + "<move>" for r in part]
        x = tok(chats, return_tensors="pt", padding=True).to(model.device)
        with torch.autocast(model.device.type, half if gpu else torch.bfloat16, enabled=gpu):
            logits = model(**x, logits_to_keep=1).logits[:, -1]
        logp = logits[:, first.to(logits.device)].float().log_softmax(1)
        moves = torch.multinomial(logp.detach().exp(), a.tries, replacement=True)
        got = torch.tensor([[reward(f"<move>{ACTIONS[m]}</move>", r["answer"], r["legal"]) for m in ms]
                            for ms, r in zip(moves.tolist(), part)], device=logp.device)
        loss, entropy = policy_loss(logp, moves, got, a.bonus)
        warm = min(1, (at + 1) / 20) * (1 - at / a.steps)
        for g in best.param_groups:
            g["lr"] = a.lr * warm
        scaler.scale(loss).backward()
        scaler.unscale_(best)
        torch.nn.utils.clip_grad_norm_(weights, 1.0)
        scaler.step(best)
        scaler.update()
        best.zero_grad()
        at += 1
        same = (got == got[:, :1]).all(1).float().mean().item()
        greedy = sum(ACTIONS[m] == r["answer"] for m, r in zip(logp.argmax(1).tolist(), part)) / len(part)
        seen.append({"step": at, "reward": got.mean().item(), "best_move_right": greedy,
                     "entropy": entropy.item(), "nothing_to_compare": same})
        if at % 10 == 0:
            last = seen[-10:]
            print({k: round(sum(s[k] for s in last) / len(last), 3) for k in last[0]}, f"{time.time() - clock:.0f}s",
                  flush=True)
        if at % 100 == 0 or at == a.steps:
            model.save_pretrained(out)
            torch.save({"step": at, "best": best.state_dict()}, state_file)
            with open(out / "history.jsonl", "a") as f:
                f.writelines(json.dumps(s) + "\n" for s in seen[-100:])


if __name__ == "__main__":
    main()
