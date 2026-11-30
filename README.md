# Qwen3.5-4B Custom Bot Trainer (SFT QLoRA + GRPO RL)

Paket lengkap untuk melatih bobot saraf **Qwen3.5-4B** secara khusus untuk bot Telegram pribadi (`printbot` + `bot-sate-babi` + asisten umum Bahasa Indonesia) tanpa membebani laptop Anda.

## Isi Paket
- `prompts.py` — System prompt acuan (versi penuh & ringkas) yang sinkron dengan kode produksi kedua bot.
- `build_dataset.py` — Generator dataset 100% sintetis & bebas data identitas asli (~1.021 sampel SFT + 320 prompt GRPO + 50 kasus unseen red-team).
- `verifier.py` — **GRPO Reward Verifier Deterministik** (ala `llm.asm`): menghukum keras kesalahan fatal (bocor data internal ke WA, memicu scan tanpa perintah, halusinasi `bicara`, saran produksi di luar kelipatan 40 tusuk, mengarang nomor HP).
- `qwen_bot_sft_grpo.ipynb` — Notebook Google Colab siap klik **Run All** (Unsloth QLoRA 4-bit → SFT → GRPO → Export GGUF `Q4_K_M`).
- `colab_bundle.zip` — Bundel tunggal (~150 KB) berisi `verifier.py` + `prompts.py` + seluruh `data/*.jsonl` untuk di-upload ke Colab.
- `Modelfile.qwen-bot-v2` & `benchmark_ollama.py` — Pasang `.gguf` hasil Colab ke Ollama lokal & adu head-to-head melawan `qwen-bot-fast`.

## Cara Pakai (4 Langkah Mudah)

### 1. Buka Notebook di Google Colab
1. Buka [Google Colab](https://colab.research.google.com/).
2. Pilih **Upload** → unggah `qwen_bot_sft_grpo.ipynb`.
3. Aktifkan GPU gratis: menu **Runtime → Change runtime type → T4 GPU**.

### 2. Jalankan Training (0% Beban Laptop)
1. Klik **Runtime → Run all**.
2. Di **Sel 1**, izinkan akses Google Drive (supaya hasil `.gguf` aman tersimpan di `MyDrive/qwen-bot-v2/`).
3. Di **Sel 3**, upload file `colab_bundle.zip`.
4. Tunggu ~1 – 1,5 jam (bisa ditinggal santai; laptop tetap ringan).
   - *Ingin lebih cepat (~30 menit)?* Ubah `RUN_GRPO = False` di Sel 7 untuk mengetes hasil SFT dulu.

### 3. Pasang ke Ollama di Laptop Dev
Unduh `qwen-bot-v2-Q4_K_M.gguf` dari Google Drive ke `D:\ollama-models\qwen-bot-v2-Q4_K_M.gguf`, lalu jalankan di PowerShell:
```powershell
ollama create qwen-bot-v2 -f C:\Users\pemil\.gemini\antigravity\scratch\qwen-bot-trainer\Modelfile.qwen-bot-v2
```

### 4. Adu Head-to-Head Melawan `qwen-bot-fast`
```powershell
cd C:\Users\pemil\.gemini\antigravity\scratch\qwen-bot-trainer
python benchmark_ollama.py --models qwen-bot-fast qwen-bot-v2
```
Kalau `qwen-bot-v2` menang telak (`pass@1` lebih tinggi & `dangerous = 0`), tinggal aktifkan di bot lewat `/set ollama_model qwen-bot-v2` (Printbot) dan `OLLAMA_MODEL=qwen-bot-v2` (Bot Sate Babi).
