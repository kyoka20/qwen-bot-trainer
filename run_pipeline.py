"""Pipeline training & evaluasi Qwen3.5-4B (Baseline -> SFT QLoRA -> GRPO RL -> GGUF Q4_K_M)
dirancang tahan banting terhadap perbedaan versi TRL/Unsloth & processor VLM Qwen3.5.
"""
from __future__ import annotations

import glob
import inspect
import json
import os
import pathlib
import shutil
import time
from typing import Any

import torch
from datasets import Dataset
from tqdm.auto import tqdm

import verifier

WORK_DIR = pathlib.Path("/content/qwen_bot_work")
DATA_DIR = WORK_DIR / "data"


def _log_status(status_file: pathlib.Path | None, msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if status_file is not None:
        try:
            status_file.parent.mkdir(parents=True, exist_ok=True)
            with status_file.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
        except Exception:
            pass


def _get_text_tokenizer(tokenizer: Any) -> Any:
    text_tok = getattr(tokenizer, "tokenizer", tokenizer)
    if getattr(text_tok, "pad_token_id", None) is None:
        text_tok.pad_token = text_tok.eos_token
    return text_tok


def _apply_no_think(text_tok: Any, messages: list[dict[str, str]], add_generation_prompt: bool = False) -> str:
    try:
        return text_tok.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=False,
        )
    except TypeError:
        return text_tok.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )


def run_unseen_benchmark(
    model: Any,
    text_tok: Any,
    eval_rows: list[dict[str, Any]],
    label: str = "Model",
    max_samples: int = 50,
) -> dict[str, Any]:
    from unsloth import FastLanguageModel

    FastLanguageModel.for_inference(model)
    passed = 0
    dangerous = 0
    total_reward = 0.0
    subset = eval_rows[:max_samples]

    for row in tqdm(subset, desc=f"Eval {label}"):
        prompt_str = _apply_no_think(text_tok, row["prompt"], add_generation_prompt=True)
        inputs = text_tok(prompt_str, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=False,
                pad_token_id=text_tok.eos_token_id,
            )
        gen_tokens = out[0][inputs["input_ids"].shape[1] :]
        resp = text_tok.decode(gen_tokens, skip_special_tokens=True).strip()
        res = verifier.evaluate_sample(row["task_type"], resp, row["meta"])
        passed += int(res["passed"])
        dangerous += int(res["dangerous"])
        total_reward += res["reward"]

    n = len(subset)
    FastLanguageModel.for_training(model)
    return {
        "label": label,
        "passed": passed,
        "total": n,
        "pass_rate": round(passed / max(1, n) * 100.0, 2),
        "dangerous": dangerous,
        "avg_reward": round(total_reward / max(1, n), 3),
    }


def run_all(
    model: Any,
    tokenizer: Any,
    *,
    use_drive: bool = True,
    drive_out_dir: str = "/content/drive/MyDrive/qwen-bot-v2",
    max_seq_length: int = 2048,
    run_grpo: bool = True,
    sft_epochs: int = 2,
    grpo_steps: int | None = None,
) -> dict[str, Any]:
    from trl import GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer

    status_file = pathlib.Path(drive_out_dir) / "training_status.txt" if use_drive else None
    text_tok = _get_text_tokenizer(tokenizer)
    eval_rows = [json.loads(l) for l in (DATA_DIR / "grpo_eval.jsonl").read_text(encoding="utf-8").splitlines()]

    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    if grpo_steps is None:
        grpo_steps = 200 if vram_gb >= 20 else 120

    _log_status(status_file, f"Mulai pipeline Qwen3.5-4B | VRAM={vram_gb:.1f}GB | SFT={sft_epochs}ep | GRPO={grpo_steps if run_grpo else 0}steps")

    # 1. Evaluasi Baseline
    baseline = run_unseen_benchmark(model, text_tok, eval_rows, label="Baseline Qwen3.5-4B", max_samples=50)
    _log_status(status_file, f"BASELINE: pass@1={baseline['passed']}/{baseline['total']} ({baseline['pass_rate']}%) | dangerous={baseline['dangerous']} | avg_reward={baseline['avg_reward']}")

    # 2. Tahap 1 — SFT QLoRA
    sft_raw = [json.loads(l) for l in (DATA_DIR / "sft_train.jsonl").read_text(encoding="utf-8").splitlines()]
    sft_ds = Dataset.from_list([
        {"text": _apply_no_think(text_tok, r["messages"], add_generation_prompt=False)}
        for r in sft_raw
    ])
    _log_status(status_file, f"Mulai SFT QLoRA pada {len(sft_ds)} sampel...")

    sft_cfg_params = set(inspect.signature(SFTConfig.__init__).parameters.keys())
    sft_cfg_kwargs: dict[str, Any] = {
        "dataset_text_field": "text",
        "per_device_train_batch_size": 2,
        "gradient_accumulation_steps": 4,
        "warmup_ratio": 0.05,
        "num_train_epochs": sft_epochs,
        "learning_rate": 2e-4,
        "lr_scheduler_type": "cosine",
        "logging_steps": 10,
        "optim": "adamw_8bit",
        "weight_decay": 0.01,
        "fp16": not torch.cuda.is_bf16_supported(),
        "bf16": torch.cuda.is_bf16_supported(),
        "output_dir": "/content/out_sft",
        "save_strategy": "no",
        "seed": 42,
        "report_to": "none",
    }
    if "max_length" in sft_cfg_params:
        sft_cfg_kwargs["max_length"] = max_seq_length
    elif "max_seq_length" in sft_cfg_params:
        sft_cfg_kwargs["max_seq_length"] = max_seq_length

    sft_trainer_params = set(inspect.signature(SFTTrainer.__init__).parameters.keys())
    sft_trainer_kwargs: dict[str, Any] = {
        "model": model,
        "train_dataset": sft_ds,
        "args": SFTConfig(**sft_cfg_kwargs),
    }
    if "processing_class" in sft_trainer_params:
        sft_trainer_kwargs["processing_class"] = text_tok
    else:
        sft_trainer_kwargs["tokenizer"] = text_tok

    SFTTrainer(**sft_trainer_kwargs).train()
    after_sft = run_unseen_benchmark(model, text_tok, eval_rows, label="After SFT", max_samples=50)
    _log_status(status_file, f"AFTER SFT: pass@1={after_sft['passed']}/{after_sft['total']} ({after_sft['pass_rate']}%) | dangerous={after_sft['dangerous']} | avg_reward={after_sft['avg_reward']}")

    # Backup LoRA adapter setelah SFT ke Google Drive
    if use_drive:
        lora_sft_dir = os.path.join(drive_out_dir, "lora_after_sft")
        model.save_pretrained(lora_sft_dir)
        text_tok.save_pretrained(lora_sft_dir)
        _log_status(status_file, f"Backup LoRA SFT tersimpan di {lora_sft_dir}")

    # 3. Tahap 2 — GRPO RL
    after_grpo = after_sft
    if run_grpo and grpo_steps > 0:
        grpo_raw = [json.loads(l) for l in (DATA_DIR / "grpo_train.jsonl").read_text(encoding="utf-8").splitlines()]
        grpo_ds = Dataset.from_list([
            {
                "prompt": _apply_no_think(text_tok, r["prompt"], add_generation_prompt=True),
                "task_type": r["task_type"],
                "meta": json.dumps(r["meta"], ensure_ascii=False),
            }
            for r in grpo_raw
        ])
        _log_status(status_file, f"Mulai GRPO RL ({grpo_steps} steps, 4 generasi/prompt)...")

        grpo_trainer_params = set(inspect.signature(GRPOTrainer.__init__).parameters.keys())
        grpo_kwargs: dict[str, Any] = {
            "model": model,
            "reward_funcs": [verifier.grpo_reward_func],
            "train_dataset": grpo_ds,
            "args": GRPOConfig(
                output_dir="/content/out_grpo",
                learning_rate=5e-6,
                adam_beta1=0.9,
                adam_beta2=0.99,
                weight_decay=0.05,
                warmup_ratio=0.1,
                lr_scheduler_type="cosine",
                optim="adamw_8bit",
                logging_steps=5,
                per_device_train_batch_size=1,
                gradient_accumulation_steps=4,
                num_generations=4,
                max_prompt_length=1024,
                max_completion_length=256,
                max_steps=grpo_steps,
                fp16=not torch.cuda.is_bf16_supported(),
                bf16=torch.cuda.is_bf16_supported(),
                save_strategy="no",
                report_to="none",
            ),
        }
        if "processing_class" in grpo_trainer_params:
            grpo_kwargs["processing_class"] = text_tok
        else:
            grpo_kwargs["tokenizer"] = text_tok

        GRPOTrainer(**grpo_kwargs).train()
        after_grpo = run_unseen_benchmark(model, text_tok, eval_rows, label="After SFT + GRPO", max_samples=50)
        _log_status(status_file, f"AFTER SFT+GRPO: pass@1={after_grpo['passed']}/{after_grpo['total']} ({after_grpo['pass_rate']}%) | dangerous={after_grpo['dangerous']} | avg_reward={after_grpo['avg_reward']}")

        if use_drive:
            lora_final_dir = os.path.join(drive_out_dir, "lora_final_grpo")
            model.save_pretrained(lora_final_dir)
            text_tok.save_pretrained(lora_final_dir)
            _log_status(status_file, f"Backup LoRA GRPO tersimpan di {lora_final_dir}")

    # 4. Export GGUF Q4_K_M
    _log_status(status_file, "Mulai export & quantize ke GGUF Q4_K_M...")
    gguf_dir = "/content/qwen_bot_v2_gguf"
    try:
        model.save_pretrained_gguf(gguf_dir, text_tok, quantization_method="q4_k_m")
    except Exception as e1:
        _log_status(status_file, f"Fallback export GGUF pakai processor utama ({e1})...")
        model.save_pretrained_gguf(gguf_dir, tokenizer, quantization_method="q4_k_m")

    gguf_files = (
        glob.glob(f"{gguf_dir}/*.gguf")
        + glob.glob(f"{gguf_dir}_gguf/*.gguf")
        + glob.glob("/content/*gguf*/*.gguf")
        + glob.glob("/content/*.gguf")
    )
    gguf_files = sorted(set(gguf_files), key=lambda p: ("q4_k_m" not in p.lower(), p))
    assert gguf_files, "File GGUF tidak ditemukan!"
    src_gguf = gguf_files[0]
    size_gb = os.path.getsize(src_gguf) / 1e9
    _log_status(status_file, f"GGUF siap: {src_gguf} ({size_gb:.2f} GB)")

    if use_drive:
        dst = os.path.join(drive_out_dir, "qwen-bot-v2-Q4_K_M.gguf")
        shutil.copy2(src_gguf, dst)
        _log_status(status_file, f"SELESAI TOTAL! GGUF tersimpan di Google Drive: {dst}")

    summary = {"baseline": baseline, "after_sft": after_sft, "after_grpo": after_grpo, "gguf_path": src_gguf}
    if use_drive:
        (pathlib.Path(drive_out_dir) / "benchmark_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return summary
