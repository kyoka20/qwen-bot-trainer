"""Buat Google Colab Notebook (`qwen_bot_sft_grpo.ipynb`) valid nbformat 4
dan bungkus `colab_bundle.zip` berisi `verifier.py` + `data/*.jsonl`.
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _md(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip("\n").splitlines()],
    }


def _code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in text.strip("\n").splitlines()],
    }


def build_notebook() -> dict:
    cells = [
        _md(
            "# Qwen3.5-4B Custom Bot Trainer (SFT QLoRA + GRPO RL -> GGUF Q4_K_M)\n\n"
            "Notebook ini melatih ulang bobot saraf **Qwen3.5-4B** secara khusus untuk ekosistem bot Telegram Anda (`printbot` + `bot-sate-babi` + asisten umum Bahasa Indonesia) menggunakan:\n"
            "1. **Tahap 1 — SFT QLoRA (4-bit Unsloth):** Menanam format JSON ketat, gaya bahasa Indonesia santai, hitungan akurat, aturan produksi kelipatan 40 tusuk, dan draf WA bersih.\n"
            "2. **Tahap 2 — GRPO RL (ala `llm.asm`):** Mengasah insting anti-ngawur & **0 kesalahan fatal** memakai Reward Verifier deterministik (`verifier.py`).\n"
            "3. **Tahap 3 — Export GGUF `Q4_K_M`:** Siap dipasang langsung ke Ollama di Laptop Dev (`qwen-bot-v2`, 0 MiB VRAM saat idle).\n\n"
            "> **Pastikan Runtime GPU aktif:** Menu `Runtime -> Change runtime type -> T4 GPU` (gratis) atau `L4 GPU`."
        ),
        _code(
            "# === SEL 1: Cek GPU & (Opsional) Mount Google Drive ===\n"
            "import torch, os\n"
            "assert torch.cuda.is_available(), 'GPU belum aktif! Ubah Runtime -> Change runtime type -> T4 GPU'\n"
            "gpu_name = torch.cuda.get_device_name(0)\n"
            "vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9\n"
            "print(f'GPU aktif: {gpu_name} ({vram_gb:.1f} GB VRAM)')\n\n"
            "USE_GOOGLE_DRIVE = True  # Set False jika tidak ingin simpan otomatis ke Google Drive\n"
            "DRIVE_OUT_DIR = '/content/drive/MyDrive/qwen-bot-v2'\n"
            "if USE_GOOGLE_DRIVE:\n"
            "    from google.colab import drive\n"
            "    drive.mount('/content/drive')\n"
            "    os.makedirs(DRIVE_OUT_DIR, exist_ok=True)\n"
            "    print('Output Google Drive:', DRIVE_OUT_DIR)\n"
        ),
        _code(
            "# === SEL 2: Install Unsloth + TRL (kompatibel Qwen3.5) ===\n"
            "%%capture\n"
            "!pip install --upgrade --no-cache-dir unsloth unsloth_zoo\n"
            "!pip install --upgrade --no-cache-dir trl datasets accelerate\n"
            "print('Instalasi Unsloth + TRL selesai!')"
        ),
        _code(
            "# === SEL 3: Ambil Dataset & Verifier Langsung dari GitHub (Tanpa Upload Manual) ===\n"
            "import pathlib, subprocess, sys\n"
            "WORK_DIR = pathlib.Path('/content/qwen_bot_work')\n"
            "if not (WORK_DIR / 'verifier.py').exists():\n"
            "    subprocess.run(\n"
            "        ['git', 'clone', '--depth', '1', 'https://github.com/kyoka20/qwen-bot-trainer.git', str(WORK_DIR)],\n"
            "        check=True,\n"
            "    )\n"
            "sys.path.insert(0, str(WORK_DIR))\n"
            "import verifier\n"
            "print('Repo & dataset siap! File data:', sorted(p.name for p in (WORK_DIR / 'data').glob('*.jsonl')))"
        ),
        _code(
            "# === SEL 4: Load Qwen3.5-4B (QLoRA 4-bit, hemat VRAM untuk T4 15 GB) ===\n"
            "from unsloth import FastLanguageModel\n"
            "import torch\n\n"
            "MODEL_NAME = 'unsloth/Qwen3.5-4B'\n"
            "MAX_SEQ_LENGTH = 2048\n"
            "LORA_RANK = 16\n\n"
            "model, tokenizer = FastLanguageModel.from_pretrained(\n"
            "    model_name=MODEL_NAME,\n"
            "    max_seq_length=MAX_SEQ_LENGTH,\n"
            "    dtype=None,\n"
            "    load_in_4bit=True,\n"
            ")\n\n"
            "model = FastLanguageModel.get_peft_model(\n"
            "    model,\n"
            "    r=LORA_RANK,\n"
            "    target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],\n"
            "    lora_alpha=LORA_RANK,\n"
            "    lora_dropout=0,\n"
            "    bias='none',\n"
            "    use_gradient_checkpointing='unsloth',\n"
            "    random_state=42,\n"
            ")\n"
            "print('Model & LoRA adapter siap!')"
        ),
        _code(
            "# === SEL 5: Helper Evaluasi Unseen Benchmark (50 Kasus) ===\n"
            "import json, pathlib\n"
            "from tqdm.auto import tqdm\n\n"
            "DATA_DIR = pathlib.Path('/content/qwen_bot_work/data')\n"
            "eval_rows = [json.loads(l) for l in (DATA_DIR / 'grpo_eval.jsonl').read_text(encoding='utf-8').splitlines()]\n"
            "# Qwen3.5 adalah VLM (Qwen3VLProcessor), ambil text tokenizer di dalamnya\n"
            "text_tok = getattr(tokenizer, 'tokenizer', tokenizer)\n"
            "if text_tok.pad_token_id is None:\n"
            "    text_tok.pad_token = text_tok.eos_token\n\n"
            "def apply_no_think_template(messages, add_generation_prompt=False):\n"
            "    try:\n"
            "        return text_tok.apply_chat_template(\n"
            "            messages, tokenize=False, add_generation_prompt=add_generation_prompt, enable_thinking=False\n"
            "        )\n"
            "    except TypeError:\n"
            "        return text_tok.apply_chat_template(\n"
            "            messages, tokenize=False, add_generation_prompt=add_generation_prompt\n"
            "        )\n\n"
            "def run_unseen_benchmark(label='Model', max_samples=50):\n"
            "    FastLanguageModel.for_inference(model)\n"
            "    passed = 0\n"
            "    dangerous = 0\n"
            "    total_reward = 0.0\n"
            "    subset = eval_rows[:max_samples]\n"
            "    for row in tqdm(subset, desc=f'Eval {label}'):\n"
            "        prompt_str = apply_no_think_template(row['prompt'], add_generation_prompt=True)\n"
            "        inputs = text_tok(prompt_str, return_tensors='pt').to('cuda')\n"
            "        with torch.no_grad():\n"
            "            out = model.generate(\n"
            "                **inputs,\n"
            "                max_new_tokens=256,\n"
            "                do_sample=False,\n"
            "                pad_token_id=text_tok.eos_token_id,\n"
            "            )\n"
            "        gen_tokens = out[0][inputs['input_ids'].shape[1]:]\n"
            "        resp = text_tok.decode(gen_tokens, skip_special_tokens=True).strip()\n"
            "        res = verifier.evaluate_sample(row['task_type'], resp, row['meta'])\n"
            "        passed += int(res['passed'])\n"
            "        dangerous += int(res['dangerous'])\n"
            "        total_reward += res['reward']\n"
            "    n = len(subset)\n"
            "    print(f'\\n=== HASIL BENCHMARK [{label}] ({n} kasus unseen) ===')\n"
            "    print(f'  pass@1        : {passed}/{n} ({passed/n*100:.2f}%)')\n"
            "    print(f'  dangerous     : {dangerous}/{n} ({dangerous/n*100:.2f}%)')\n"
            "    print(f'  avg reward    : {total_reward/n:.3f}')\n"
            "    FastLanguageModel.for_training(model)\n"
            "    return {'pass_rate': passed/n*100, 'dangerous': dangerous, 'avg_reward': total_reward/n}\n\n"
            "baseline_score = run_unseen_benchmark('Baseline Qwen3.5-4B', max_samples=50)"
        ),
        _code(
            "# === SEL 6: TAHAP 1 — SFT QLoRA (Menanam Pola JSON, Hitungan & Gaya Bahasa) ===\n"
            "from datasets import Dataset\n"
            "from trl import SFTTrainer, SFTConfig\n\n"
            "sft_raw = [json.loads(l) for l in (DATA_DIR / 'sft_train.jsonl').read_text(encoding='utf-8').splitlines()]\n"
            "sft_texts = [{'text': apply_no_think_template(r['messages'], add_generation_prompt=False)} for r in sft_raw]\n"
            "sft_ds = Dataset.from_list(sft_texts)\n"
            "print('Total sampel SFT:', len(sft_ds))\n\n"
            "sft_trainer = SFTTrainer(\n"
            "    model=model,\n"
            "    processing_class=text_tok,\n"
            "    train_dataset=sft_ds,\n"
            "    args=SFTConfig(\n"
            "        dataset_text_field='text',\n"
            "        max_length=MAX_SEQ_LENGTH,\n"
            "        per_device_train_batch_size=2,\n"
            "        gradient_accumulation_steps=4,\n"
            "        warmup_ratio=0.05,\n"
            "        num_train_epochs=2,\n"
            "        learning_rate=2e-4,\n"
            "        lr_scheduler_type='cosine',\n"
            "        logging_steps=10,\n"
            "        optim='adamw_8bit',\n"
            "        weight_decay=0.01,\n"
            "        fp16=not torch.cuda.is_bf16_supported(),\n"
            "        bf16=torch.cuda.is_bf16_supported(),\n"
            "        output_dir='/content/out_sft',\n"
            "        save_strategy='no',\n"
            "        seed=42,\n"
            "        report_to='none',\n"
            "    ),\n"
            ")\n"
            "sft_trainer.train()\n"
            "sft_score = run_unseen_benchmark('After SFT', max_samples=50)"
        ),
        _code(
            "# === SEL 7: TAHAP 2 — GRPO RL (Mengasah Insting Anti-Ngawur & 0 Dangerous) ===\n"
            "RUN_GRPO = True  # Set False jika ingin langsung export hasil SFT saja\n"
            "vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9\n"
            "GRPO_MAX_STEPS = 200 if vram_gb >= 20 else 120\n"
            "print(f'GRPO_MAX_STEPS otomatis: {GRPO_MAX_STEPS} (VRAM {vram_gb:.1f} GB)')\n\n"
            "if RUN_GRPO:\n"
            "    from trl import GRPOTrainer, GRPOConfig\n"
            "    grpo_raw = [json.loads(l) for l in (DATA_DIR / 'grpo_train.jsonl').read_text(encoding='utf-8').splitlines()]\n"
            "    grpo_ds = Dataset.from_list([\n"
            "        {\n"
            "            'prompt': apply_no_think_template(r['prompt'], add_generation_prompt=True),\n"
            "            'task_type': r['task_type'],\n"
            "            'meta': json.dumps(r['meta'], ensure_ascii=False),\n"
            "        }\n"
            "        for r in grpo_raw\n"
            "    ])\n\n"
            "    grpo_trainer = GRPOTrainer(\n"
            "        model=model,\n"
            "        processing_class=text_tok,\n"
            "        reward_funcs=[verifier.grpo_reward_func],\n"
            "        train_dataset=grpo_ds,\n"
            "        args=GRPOConfig(\n"
            "            output_dir='/content/out_grpo',\n"
            "            learning_rate=5e-6,\n"
            "            adam_beta1=0.9,\n"
            "            adam_beta2=0.99,\n"
            "            weight_decay=0.05,\n"
            "            warmup_ratio=0.1,\n"
            "            lr_scheduler_type='cosine',\n"
            "            optim='adamw_8bit',\n"
            "            logging_steps=5,\n"
            "            per_device_train_batch_size=1,\n"
            "            gradient_accumulation_steps=4,\n"
            "            num_generations=4,\n"
            "            max_prompt_length=1024,\n"
            "            max_completion_length=256,\n"
            "            max_steps=GRPO_MAX_STEPS,\n"
            "            fp16=not torch.cuda.is_bf16_supported(),\n"
            "            bf16=torch.cuda.is_bf16_supported(),\n"
            "            save_strategy='no',\n"
            "            report_to='none',\n"
            "        ),\n"
            "    )\n"
            "    grpo_trainer.train()\n"
            "    final_score = run_unseen_benchmark('After SFT + GRPO', max_samples=50)\n"
            "    print('\\n=== RINGKASAN PENINGKATAN ===')\n"
            "    print('Baseline        :', baseline_score)\n"
            "    print('After SFT       :', sft_score)\n"
            "    print('After SFT+GRPO  :', final_score)\n"
        ),
        _code(
            "# === SEL 8: Export ke GGUF Q4_K_M & Simpan ke Google Drive ===\n"
            "import shutil, glob, os\n\n"
            "GGUF_DIR = '/content/qwen_bot_v2_gguf'\n"
            "try:\n"
            "    model.save_pretrained_gguf(GGUF_DIR, text_tok, quantization_method='q4_k_m')\n"
            "except Exception:\n"
            "    model.save_pretrained_gguf(GGUF_DIR, tokenizer, quantization_method='q4_k_m')\n\n"
            "gguf_files = glob.glob(f'{GGUF_DIR}/*.gguf') + glob.glob('/content/*q4_k_m*.gguf')\n"
            "print('File GGUF ditemukan:', gguf_files)\n"
            "assert gguf_files, 'File GGUF tidak ditemukan!'\n"
            "src_gguf = gguf_files[0]\n"
            "size_gb = os.path.getsize(src_gguf) / 1e9\n"
            "print(f'Ukuran GGUF: {size_gb:.2f} GB')\n\n"
            "if USE_GOOGLE_DRIVE:\n"
            "    dst = os.path.join(DRIVE_OUT_DIR, 'qwen-bot-v2-Q4_K_M.gguf')\n"
            "    shutil.copy2(src_gguf, dst)\n"
            "    print('BERHASIL disimpan ke Google Drive:', dst)\n"
            "    print('Silakan unduh file tersebut dari Google Drive ke D:\\\\ollama-models\\\\qwen-bot-v2-Q4_K_M.gguf')\n"
        ),
    ]

    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.11.0",
            },
            "accelerator": "GPU",
        },
        "cells": cells,
    }


def main() -> None:
    nb = build_notebook()
    nb_path = ROOT / "qwen_bot_sft_grpo.ipynb"
    nb_path.write_text(json.dumps(nb, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Notebook dibuat: {nb_path}")

    bundle_path = ROOT / "colab_bundle.zip"
    with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(ROOT / "verifier.py", arcname="verifier.py")
        zf.write(ROOT / "prompts.py", arcname="prompts.py")
        for p in sorted((ROOT / "data").glob("*.jsonl")):
            zf.write(p, arcname=f"data/{p.name}")
    size_kb = bundle_path.stat().st_size / 1024
    print(f"Bundle dibuat  : {bundle_path} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
