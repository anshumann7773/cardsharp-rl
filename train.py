"""Train on the solved hands: ordinary training (sft) or reinforcement learning (rl)."""
import argparse
import json
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoTokenizer
from transformers.trainer_utils import get_last_checkpoint
from trl import GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer

from cardsharp.score import question, reward


def solver_reward(completions, answer, legal, **_):
    return [reward(c[0]["content"], a, m) for c, a, m in zip(completions, answer, legal)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("way", choices=["sft", "rl"])
    p.add_argument("--model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--think", action="store_true", help="rl only: reason before the move")
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--hands", type=int, default=8, help="hands per step")
    p.add_argument("--tries", type=int, default=8, help="rl only: attempts per hand")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    if a.way == "sft" and a.think:
        p.error("the data has no written reasoning to copy, so sft can't use --think")
    gpu = torch.cuda.is_available()
    # a T4 claims to support bf16 but only imitates it, very slowly
    bf16 = gpu and torch.cuda.get_device_capability()[0] >= 8
    tok = AutoTokenizer.from_pretrained(a.model, padding_side="left")
    rows = [json.loads(line) for line in open("data/train.jsonl")]
    data = []
    for r in rows:
        ask = [{"role": "user", "content": question(r["situation"], r["legal"], a.think)}]
        item = {"prompt": ask}
        if a.way == "sft":
            item["chat_template_kwargs"] = {"enable_thinking": False}
            item["completion"] = [{"role": "assistant", "content": f"<move>{r['answer']}</move>"}]
        else:
            item |= {"answer": r["answer"], "legal": r["legal"]}
        data.append(item)
    shared = dict(output_dir=a.out, max_steps=a.steps, per_device_train_batch_size=a.hands, learning_rate=a.lr,
                  warmup_steps=min(20, a.steps // 10), logging_steps=5, save_steps=50, save_total_limit=2,
                  fp16=gpu and not bf16, bf16=bf16, use_cpu=not gpu, gradient_checkpointing=True, report_to="none",
                  seed=0,
                  model_init_kwargs={"dtype": torch.bfloat16 if bf16 else torch.float32})
    lora = LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM")
    if a.way == "sft":
        trainer = SFTTrainer(model=a.model, args=SFTConfig(max_length=768, **shared), peft_config=lora,
                             train_dataset=Dataset.from_list(data), processing_class=tok)
    else:
        config = GRPOConfig(num_generations=a.tries, max_completion_length=160 if a.think else 12,
                            temperature=1.0, chat_template_kwargs={"enable_thinking": False},
                            **{**shared, "per_device_train_batch_size": a.hands * a.tries})
        trainer = GRPOTrainer(model=a.model, args=config, reward_funcs=solver_reward, peft_config=lora,
                              train_dataset=Dataset.from_list(data), processing_class=tok)
    trainer.train(resume_from_checkpoint=get_last_checkpoint(a.out) if Path(a.out).exists() else None)
    trainer.save_model(a.out)
    trainer.state.save_to_json(f"{a.out}/history.json")


if __name__ == "__main__":
    main()
