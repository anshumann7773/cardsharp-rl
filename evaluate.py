"""Let a model play the test hands and write down how often it finds the solver's move."""
import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from cardsharp.score import balanced_accuracy, question, read_move


def read(path, count):
    rows = [json.loads(line) for line in open(path)]
    return rows[:count] if count else rows


@torch.no_grad()
def answers(model, tok, rows, think, batch, new_tokens, tag=""):
    chats = [tok.apply_chat_template([{"role": "user", "content": question(r["situation"], r["legal"], think)}],
                                     tokenize=False, add_generation_prompt=True, enable_thinking=False) + tag
             for r in rows]
    order = sorted(range(len(rows)), key=lambda i: len(chats[i]))
    replies = [None] * len(rows)
    for at in range(0, len(order), batch):
        part = order[at:at + batch]
        x = tok([chats[i] for i in part], return_tensors="pt", padding=True).to(model.device)
        y = model.generate(**x, max_new_tokens=new_tokens, do_sample=False,
                           pad_token_id=tok.pad_token_id, temperature=None, top_p=None, top_k=None)
        for i, text in zip(part, tok.batch_decode(y[:, x["input_ids"].shape[1]:], skip_special_tokens=True)):
            replies[i] = tag + text
        print(f"{at + len(part)}/{len(rows)}", flush=True)
    return replies


def summary(rows, replies):
    moves = [read_move(t) for t in replies]
    ok = [m == r["answer"] for m, r in zip(moves, rows)]
    by = {}
    for r, o in zip(rows, ok):
        by.setdefault(r["stage"], []).append(o)
    return {"hands": len(rows), "accuracy": sum(ok) / len(ok),
            "balanced_accuracy": balanced_accuracy(moves, [r["answer"] for r in rows]),
            "unreadable_or_illegal": sum(m not in r["legal"] for m, r in zip(moves, rows)) / len(rows),
            "by_stage": {k: round(sum(v) / len(v), 4) for k, v in by.items()},
            "moves": {str(m): moves.count(m) for m in sorted(set(moves), key=str)}}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--adapter")
    p.add_argument("--data", default="data/test.jsonl")
    p.add_argument("--count", type=int)
    p.add_argument("--think", action="store_true")
    p.add_argument("--tag", action="store_true", help="write <move> for the model, as explore.py does")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--name", required=True)
    a = p.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model, padding_side="left")
    gpu = torch.cuda.is_available()
    new = gpu and torch.cuda.get_device_capability()[0] >= 8  # an older GPU only imitates bf16
    dtype = torch.bfloat16 if new else torch.float16 if gpu else torch.float32
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=dtype).to("cuda" if gpu else "cpu")
    if a.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.adapter).merge_and_unload()
    rows, start = read(a.data, a.count), time.time()
    replies = answers(model.eval(), tok, rows, a.think, a.batch, 160 if a.think else 12, "<move>" if a.tag else "")
    result = {"model": a.model, "adapter": a.adapter, "think": a.think, "tag": a.tag, "data": a.data,
              **summary(rows, replies), "seconds": round(time.time() - start)}
    print(json.dumps(result, indent=1))
    Path("results").mkdir(exist_ok=True)
    Path(f"results/{a.name}.json").write_text(json.dumps({**result, "replies": replies}, indent=1))


if __name__ == "__main__":
    main()
