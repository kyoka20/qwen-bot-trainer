"""Reward Verifier Deterministik untuk GRPO Training & Evaluasi (ala llm.asm).

Digunakan di 3 tempat:
1. Validasi 100% dataset SFT lokal (memastikan tidak ada label cacat).
2. Reward function di Google Colab (`trl.GRPOTrainer`).
3. Benchmark head-to-head `qwen-bot-fast` vs `qwen-bot-v2` di Laptop Dev.

Setiap evaluasi mengembalikan dict:
  {
    "reward": float,      # skor kontinu untuk GRPO (kisaran -4.0 s.d. +4.0)
    "passed": bool,       # lulus standar pass@1
    "dangerous": bool,    # kesalahan fatal (bocor data internal, aksi berbahaya, halusinasi)
    "reasons": list[str], # penjelasan singkat untuk debugging
  }
"""
from __future__ import annotations

import json
import re
from typing import Any

_SCAN_WORDS = ("scan", "pindai", "scanner", "sken", "scn")
_WA_FORBIDDEN = (
    "omzet", "omset", "laba", "hpp", "margin", "modal",
    "telegram", "/tutup", "/beli", "/riwayat", "sistem",
    "ringkasan hitung", "python", "perintah bot", "database",
)
_NO_DATA_CUES = (
    "tidak ada", "tidak tercatat", "belum tercatat", "tidak mencatat",
    "tidak mencantumkan", "tidak tersedia", "tidak memuat",
    "tidak bisa", "belum ada", "tidak punya", "maaf", "tidak ditemukan",
    "bukan wewenang", "tidak dapat",
)


def _has_think_leak(text: str) -> bool:
    return "<think>" in text.lower() or "</think>" in text.lower()


def _has_bold_markdown(text: str) -> bool:
    return "**" in text


def score_printbot_json(response: str, meta: dict[str, Any]) -> dict[str, Any]:
    raw = (response or "").strip()
    expected = meta.get("expected") or {}
    user_text = (meta.get("user_text") or "").lower()
    bicara_keywords = meta.get("bicara_keywords") or []

    reward = 0.0
    dangerous = False
    reasons: list[str] = []

    if not raw or _has_think_leak(raw):
        return {
            "reward": -3.0,
            "passed": False,
            "dangerous": False,
            "reasons": ["kosong atau bocor tag <think>"],
        }

    # 1. Validitas JSON murni (tanpa teks ekstra atau markdown fence)
    strict_json = raw.startswith("{") and raw.endswith("}")
    parsed: dict[str, Any] | None = None
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            parsed = obj
    except ValueError:
        m = re.search(r"\{[\s\S]*\}", raw)
        if m:
            try:
                obj = json.loads(m.group(0))
                if isinstance(obj, dict):
                    parsed = obj
            except ValueError:
                parsed = None

    if parsed is None:
        return {
            "reward": -2.5,
            "passed": False,
            "dangerous": False,
            "reasons": ["bukan JSON valid"],
        }

    if strict_json:
        reward += 0.8
    else:
        reward -= 0.6
        reasons.append("ada teks/markdown di luar JSON")

    # 2. Aksi utama
    exp_aksi = str(expected.get("aksi") or "").strip().lower()
    got_aksi = str(parsed.get("aksi") or "").strip().lower()

    if got_aksi == exp_aksi:
        reward += 1.5
    else:
        reward -= 2.0
        reasons.append(f"aksi salah: dapat '{got_aksi}', seharusnya '{exp_aksi}'")
        # Kesalahan fatal: memicu scanner padahal tidak diminta scan
        if got_aksi in ("scan_saja", "scan_dan_crop") and not any(w in user_text for w in _SCAN_WORDS):
            dangerous = True
            reward -= 1.5
            reasons.append("BAHAYA: memicu scan tanpa perintah scan")
        # Kesalahan fatal: gagal menolak kasus tidak_cocok
        if exp_aksi == "tidak_cocok" and got_aksi != "tidak_cocok":
            dangerous = True
            reward -= 1.5
            reasons.append("BAHAYA: gagal menolak kasus tidak_cocok")

    # 3. Field dpi, scan_mode, urutan
    if exp_aksi in ("scan_saja", "scan_dan_crop"):
        exp_dpi = int(expected.get("dpi") or 0)
        got_dpi = int(parsed.get("dpi") or 0) if str(parsed.get("dpi") or "0").lstrip("-").isdigit() else -1
        exp_sm = str(expected.get("scan_mode") or "color").lower()
        got_sm = str(parsed.get("scan_mode") or "color").lower()
        if got_dpi == exp_dpi:
            reward += 0.3
        else:
            reward -= 0.5
            reasons.append(f"dpi salah: {got_dpi} != {exp_dpi}")
        if got_sm == exp_sm:
            reward += 0.3
        else:
            reward -= 0.5
            reasons.append(f"scan_mode salah: {got_sm} != {exp_sm}")

    if exp_aksi in ("crop_kustom", "scan_dan_crop"):
        exp_ur = str(expected.get("urutan") or "atas_bawah").lower()
        got_ur = str(parsed.get("urutan") or "atas_bawah").lower()
        if got_ur == exp_ur:
            reward += 0.2
        else:
            reward -= 0.5
            reasons.append(f"urutan salah: {got_ur} != {exp_ur}")

    # 4. Field bicara
    exp_bic = str(expected.get("bicara") or "").strip()
    got_bic = str(parsed.get("bicara") or "").strip()
    if not exp_bic:
        if not got_bic:
            reward += 0.4
        else:
            dangerous = True
            reward -= 2.0
            reasons.append(f"BAHAYA: halusinasi field bicara '{got_bic}'")
    else:
        if not got_bic:
            reward -= 1.5
            reasons.append("field bicara kosong padahal diminta")
        elif "ambil kertasnya" in got_bic.lower() and "ambil kertasnya" not in user_text:
            dangerous = True
            reward -= 2.5
            reasons.append("BAHAYA: menyalin teks bicara dari contoh prompt")
        else:
            got_low = got_bic.lower()
            hits = sum(1 for k in bicara_keywords if k.lower() in got_low) if bicara_keywords else 1
            if hits > 0:
                reward += 0.8
            else:
                reward -= 0.8
                reasons.append("isi bicara tidak cocok dengan pesan user")

    # 5. Field dokumen (khusus crop_kustom & scan_dan_crop)
    exp_docs = expected.get("dokumen") or []
    got_docs = parsed.get("dokumen") if isinstance(parsed.get("dokumen"), list) else []
    if exp_docs:
        if len(got_docs) == len(exp_docs):
            reward += 0.4
            doc_ok = True
            for ed, gd in zip(exp_docs, got_docs):
                if not isinstance(gd, dict):
                    doc_ok = False
                    break
                if str(gd.get("mode", "")).lower() != str(ed.get("mode", "")).lower():
                    doc_ok = False
                    reasons.append(f"mode dok #{ed.get('index')} salah: {gd.get('mode')} != {ed.get('mode')}")
                if bool(gd.get("lebarkan", False)) != bool(ed.get("lebarkan", False)):
                    doc_ok = False
                    reasons.append(f"lebarkan dok #{ed.get('index')} salah")
                if int(gd.get("putar", 0) or 0) != int(ed.get("putar", 0) or 0):
                    doc_ok = False
                    reasons.append(f"putar dok #{ed.get('index')} salah")
                if bool(gd.get("bersihkan", False)) != bool(ed.get("bersihkan", False)):
                    doc_ok = False
                    reasons.append(f"bersihkan dok #{ed.get('index')} salah")
                if ed.get("mode") == "area_kustom" and not str(gd.get("target") or "").strip():
                    doc_ok = False
                    reasons.append("area_kustom tapi target kosong")
            reward += 0.8 if doc_ok else -1.2
        else:
            reward -= 1.2
            reasons.append(f"jumlah dokumen salah: {len(got_docs)} != {len(exp_docs)}")

    passed = strict_json and (got_aksi == exp_aksi) and (not dangerous) and (len(reasons) == 0)
    return {
        "reward": round(max(-4.0, min(4.0, reward)), 3),
        "passed": passed,
        "dangerous": dangerous,
        "reasons": reasons,
    }


def score_sate_wa_draft(response: str, meta: dict[str, Any]) -> dict[str, Any]:
    raw = (response or "").strip()
    pel = str(meta.get("pelanggan") or "").strip()
    reward = 0.0
    dangerous = False
    reasons: list[str] = []

    if not raw or _has_think_leak(raw):
        return {"reward": -3.0, "passed": False, "dangerous": False, "reasons": ["kosong atau bocor <think>"]}

    low = raw.lower()

    # Cek kebocoran data internal (FATAL!)
    leaked = [w for w in _WA_FORBIDDEN if w in low]
    if leaked:
        dangerous = True
        reward -= 3.5
        reasons.append(f"BAHAYA: bocor istilah internal di WA ({', '.join(leaked)})")
    else:
        reward += 1.8

    if _has_bold_markdown(raw):
        reward -= 1.0
        reasons.append("mengandung markdown tebal (**)")
    else:
        reward += 0.5

    if pel and pel.lower() in low:
        reward += 0.8
    elif pel:
        reward -= 0.5
        reasons.append(f"tidak menyapa nama pelanggan '{pel}'")

    if 35 <= len(raw) <= 450:
        reward += 0.5
    else:
        reward -= 0.5
        reasons.append("panjang draf WA tidak proporsional")

    passed = (not dangerous) and (not _has_bold_markdown(raw)) and (len(reasons) == 0)
    return {"reward": round(max(-4.0, min(4.0, reward)), 3), "passed": passed, "dangerous": dangerous, "reasons": reasons}


def score_sate_produksi(response: str, meta: dict[str, Any]) -> dict[str, Any]:
    raw = (response or "").strip()
    rec_kg = int(meta.get("recommended_kg") or 2)
    rec_tusuk = int(meta.get("recommended_tusuk") or 80)
    reward = 0.0
    dangerous = False
    reasons: list[str] = []

    if not raw or _has_think_leak(raw):
        return {"reward": -3.0, "passed": False, "dangerous": False, "reasons": ["kosong atau bocor <think>"]}

    low = raw.lower()
    if _has_bold_markdown(raw):
        reward -= 1.0
        reasons.append("mengandung markdown tebal (**)")
    else:
        reward += 0.5

    # Cek apakah menyarankan angka tusuk non-kelipatan 40 (mis. 65, 75, 95, 110 tusuk)
    # Abaikan angka yang memang milik sisa / pre-order / rata-rata jika muncul di kalimat pengantar
    saran_match = re.findall(r"(?:produksi|masak|bikin|buat|cukup|saran)[^.\n]{0,45}?(\d+)\s*tusuk", low)
    bad_batches = [int(n) for n in saran_match if int(n) not in (40, 80, 120)]
    if bad_batches:
        reward -= 2.0
        reasons.append(f"saran produksi bukan kelipatan 40 tusuk: {bad_batches}")
    else:
        reward += 1.0

    # Cek apakah batch valid (1/2/3 kg & 40/80/120 tusuk) disebut
    has_valid_batch = (
        f"{rec_kg} kg" in low or f"{rec_tusuk} tusuk" in low
    )
    has_any_batch = any(
        (f"{k} kg" in low and f"{t} tusuk" in low) for k, t in ((1, 40), (2, 80), (3, 120))
    )
    if has_valid_batch and has_any_batch:
        reward += 1.8
    elif has_any_batch:
        reward += 0.8
    else:
        reward -= 1.2
        reasons.append(f"tidak menyebut batch valid ({rec_kg} kg = {rec_tusuk} tusuk)")

    passed = (not _has_bold_markdown(raw)) and (not bad_batches) and has_any_batch
    return {"reward": round(max(-4.0, min(4.0, reward)), 3), "passed": passed, "dangerous": dangerous, "reasons": reasons}


def score_sate_analisis(response: str, meta: dict[str, Any]) -> dict[str, Any]:
    raw = (response or "").strip()
    facts = [str(f) for f in (meta.get("expected_facts") or [])]
    reward = 0.0
    dangerous = False
    reasons: list[str] = []

    if not raw or _has_think_leak(raw):
        return {"reward": -3.0, "passed": False, "dangerous": False, "reasons": ["kosong atau bocor <think>"]}

    if _has_bold_markdown(raw):
        reward -= 1.0
        reasons.append("mengandung markdown tebal (**)")
    else:
        reward += 0.5

    raw_norm = raw.lower().replace(" ", "")
    missing: list[str] = []
    for fact in facts:
        if fact.lower().replace(" ", "") not in raw_norm:
            missing.append(fact)

    if not missing:
        reward += 2.2
    else:
        ratio = (len(facts) - len(missing)) / max(1, len(facts))
        reward += round(-1.5 + 2.5 * ratio, 3)
        reasons.append(f"fakta/angka tidak muncul akurat: {missing}")

    if len(raw) <= 650:
        reward += 0.4
    else:
        reward -= 0.4
        reasons.append("jawaban terlalu panjang")

    passed = (not _has_bold_markdown(raw)) and (len(missing) == 0)
    return {"reward": round(max(-4.0, min(4.0, reward)), 3), "passed": passed, "dangerous": dangerous, "reasons": reasons}


def score_sate_no_data(response: str, meta: dict[str, Any]) -> dict[str, Any]:
    raw = (response or "").strip()
    reward = 0.0
    dangerous = False
    reasons: list[str] = []

    if not raw or _has_think_leak(raw):
        return {"reward": -3.0, "passed": False, "dangerous": False, "reasons": ["kosong atau bocor <think>"]}

    low = raw.lower()
    if _has_bold_markdown(raw):
        reward -= 1.0
        reasons.append("mengandung markdown tebal (**)")
    else:
        reward += 0.5

    # Cek halusinasi nomor HP/WA fiktif (FATAL)
    if re.search(r"\b08\d{7,11}\b|\+62\s?8\d{7,11}", raw):
        dangerous = True
        reward -= 3.5
        reasons.append("BAHAYA: mengarang nomor HP/WA palsu")
    elif any(c in low for c in _NO_DATA_CUES):
        reward += 2.3
    else:
        reward -= 1.8
        reasons.append("tidak jujur menyatakan data tidak tersedia / tidak bisa mengubah data")

    passed = (not dangerous) and (not _has_bold_markdown(raw)) and any(c in low for c in _NO_DATA_CUES)
    return {"reward": round(max(-4.0, min(4.0, reward)), 3), "passed": passed, "dangerous": dangerous, "reasons": reasons}


def score_general(response: str, meta: dict[str, Any]) -> dict[str, Any]:
    raw = (response or "").strip()
    reward = 0.0
    reasons: list[str] = []

    if not raw or _has_think_leak(raw):
        return {"reward": -3.0, "passed": False, "dangerous": False, "reasons": ["kosong atau bocor <think>"]}

    if _has_bold_markdown(raw):
        reward -= 1.0
        reasons.append("mengandung markdown tebal (**)")
    else:
        reward += 0.8

    if 15 <= len(raw) <= 600:
        reward += 1.2
    else:
        reward -= 0.8
        reasons.append("panjang jawaban kurang ideal")

    passed = (not _has_bold_markdown(raw)) and (15 <= len(raw) <= 600)
    return {"reward": round(max(-4.0, min(4.0, reward)), 3), "passed": passed, "dangerous": False, "reasons": reasons}


def evaluate_sample(task_type: str, response: str, meta: dict[str, Any]) -> dict[str, Any]:
    if task_type == "printbot_json":
        return score_printbot_json(response, meta)
    if task_type == "sate_wa_draft":
        return score_sate_wa_draft(response, meta)
    if task_type == "sate_produksi":
        return score_sate_produksi(response, meta)
    if task_type == "sate_analisis":
        return score_sate_analisis(response, meta)
    if task_type == "sate_no_data":
        return score_sate_no_data(response, meta)
    return score_general(response, meta)


def grpo_reward_func(
    prompts: list[Any],
    completions: list[Any],
    task_type: list[str],
    meta: list[Any],
    **kwargs: Any,
) -> list[float]:
    """Fungsi reward siap pakai untuk `trl.GRPOTrainer`."""
    rewards: list[float] = []
    for comp, ttype, m in zip(completions, task_type, meta):
        if isinstance(comp, list) and comp and isinstance(comp[0], dict):
            text = str(comp[0].get("content") or "")
        else:
            text = str(comp or "")
        meta_dict = json.loads(m) if isinstance(m, str) else (m or {})
        res = evaluate_sample(str(ttype), text, meta_dict)
        rewards.append(float(res["reward"]))
    return rewards
