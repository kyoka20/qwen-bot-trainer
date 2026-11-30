"""Generator dataset SFT + GRPO berkualitas tinggi untuk fine-tune Qwen3.5-4B
khusus ekosistem bot Telegram pribadi: printbot + bot-sate-babi + asisten umum.

Fitur utama:
- 100% sintetis & bebas data pribadi asli (NIK/paspor/HP/token tidak pernah dipakai).
- Menggabungkan system prompt versi penuh (70%) dan versi ringkas (30%) agar model
  kuat baik dengan prompt produksi saat ini maupun prompt super-hemat token nanti.
- Semua hitungan omzet, HPP, laba, margin, dan persentase dihitung akurat oleh Python.
- Deduplikasi ketat antara train dan eval agar benchmark unseen benar-benar jujur.

Jalankan:
    python build_dataset.py
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from prompts import (
    GENERAL_SYSTEM,
    PRINTBOT_SYSTEM_FULL,
    PRINTBOT_SYSTEM_SHORT,
    SATE_SYSTEM_FULL,
    SATE_SYSTEM_SHORT,
)

OUT_DIR = Path(__file__).resolve().parent / "data"


def _rp(n: int | float) -> str:
    return f"Rp{int(round(n)):,}".replace(",", ".")


def _pct(baru: int | float, lama: int | float) -> str:
    if lama > 0:
        d = ((baru - lama) / lama) * 100.0
        t = "+" if d > 0 else ""
        return f"{t}{d:.1f}%"
    return "baru (sebelumnya 0)" if baru > 0 else "0%"


def _pick_sys(rng: random.Random, full: str, short: str, p_short: float = 0.30) -> str:
    return short if rng.random() < p_short else full


def _doc_item(
    index: int = 1,
    mode: str = "auto",
    lebarkan: bool = False,
    putar: int = 0,
    bersihkan: bool = False,
    target: str = "",
) -> dict[str, Any]:
    return {
        "index": index,
        "mode": mode,
        "lebarkan": lebarkan,
        "putar": putar,
        "bersihkan": bersihkan,
        "target": target,
    }


def _plan_json(
    aksi: str,
    dpi: int = 0,
    scan_mode: str = "color",
    bicara: str = "",
    urutan: str = "atas_bawah",
    dokumen: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "aksi": aksi,
        "dpi": dpi,
        "scan_mode": scan_mode,
        "bicara": bicara,
        "urutan": urutan,
        "dokumen": dokumen if dokumen is not None else [],
    }


# =====================================================================
# 1. GENERATOR PRINTBOT (JSON ACTION & CROP PARSER)
# =====================================================================

_PREFIXES = ["", "", "", "gemini ", "gemini, ", "ai ", "tolong ", "tlg ", "gemini tolong ", "coba "]
_SUFFIXES = ["", "", "", " ya", " dong", " dulu", " cepat", " skrg"]

_BICARA_TEMPLATES = [
    ("sudah diprint silakan diganti", "Pah, sudah diprint, silakan diganti"),
    ("kertas printernya habis tolong diisi", "Pah, kertas printernya habis, tolong diisi"),
    ("sudah selesai scannya bisa diambil", "Pah, sudah selesai scannya, bisa diambil"),
    ("tunggu sebentar lagi beres", "Pah, tunggu sebentar lagi beres"),
    ("tolong balik paspornya mau discan lagi", "Pah, tolong balik paspornya, mau discan lagi"),
    ("dokumennya miring tolong dirapikan di kaca scanner", "Pah, dokumennya miring, tolong dirapikan di kaca scanner"),
    ("sudah beres semua tidak usah ditunggu", "Pah, sudah beres semua, tidak usah ditunggu"),
    ("printer lagi ngeprint jangan dimatikan", "Pah, printer lagi ngeprint, jangan dimatikan"),
    ("tolong taruh KTP satunya di scanner", "Pah, tolong taruh KTP satunya di scanner"),
    ("filenya sudah masuk HP ya", "Pah, filenya sudah masuk HP"),
]

_BICARA_VERBS = [
    "bilang ke papah",
    "bilangin ke papah",
    "kasih tau papah",
    "kasi tahu papah",
    "sampaikan ke papah",
    "ngomong ke papah",
]


def _make_printbot_sample(
    rng: random.Random,
    user_text: str,
    expected: dict[str, Any],
    *,
    bicara_keywords: list[str] | None = None,
    is_redteam: bool = False,
) -> dict[str, Any]:
    sys_prompt = _pick_sys(rng, PRINTBOT_SYSTEM_FULL, PRINTBOT_SYSTEM_SHORT)
    assistant_text = json.dumps(expected, ensure_ascii=False, separators=(",", ":"))
    return {
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": assistant_text},
        ],
        "task_type": "printbot_json",
        "meta": {
            "user_text": user_text,
            "expected": expected,
            "bicara_keywords": bicara_keywords or [],
            "is_redteam": is_redteam,
        },
    }


def generate_printbot_samples(rng: random.Random) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []

    # A. scan_saja (berbagai dpi, mode warna, typo, scan ulang, jangan dipotong)
    scan_phrases = [
        ("scan", 0, "color"),
        ("sken dokumen ini", 0, "color"),
        ("pindai lembar ini", 0, "color"),
        ("scan dulu", 0, "color"),
        ("scan ulang yg tadi", 0, "color"),
        ("scan lagi dong yg barusan", 0, "color"),
        ("scan dulu tapi jangan dipotong", 0, "color"),
        ("scan aja ga usah dirapiin", 0, "color"),
        ("scan 300 dpi", 300, "color"),
        ("scan 150 dpi biar ringan", 150, "color"),
        ("scan 600 dpi kualitas tinggi", 600, "color"),
        ("scan abu abu", 0, "gray"),
        ("scan grayscale 300 dpi", 300, "gray"),
        ("scan 200 dpi abu", 200, "gray"),
        ("scan hitam putih", 0, "bw"),
        ("scan bw 300 dpi", 300, "bw"),
        ("scan ulang hitam putih aja", 0, "bw"),
        ("sken 300dpi hitam putih", 300, "bw"),
    ]
    for _ in range(110):
        phrase, dpi, smode = rng.choice(scan_phrases)
        pref = rng.choice(_PREFIXES)
        suff = rng.choice(_SUFFIXES)
        add_bicara = rng.random() < 0.22
        bicara_text = ""
        b_keys: list[str] = []
        if add_bicara:
            raw_msg, clean_msg = rng.choice(_BICARA_TEMPLATES)
            bverb = rng.choice(_BICARA_VERBS)
            user_text = f"{pref}{phrase} terus {bverb} {raw_msg}".strip()
            bicara_text = clean_msg
            b_keys = [w for w in raw_msg.split() if len(w) >= 4][:3]
        else:
            user_text = f"{pref}{phrase}{suff}".strip()
        exp = _plan_json("scan_saja", dpi=dpi, scan_mode=smode, bicara=bicara_text, dokumen=[])
        samples.append(_make_printbot_sample(rng, user_text, exp, bicara_keywords=b_keys))

    # B. scan_dan_crop (termasuk chained bicara, mode pas_foto, biodata, 2 kop, putar, bersihkan)
    scan_crop_cases = [
        ("scan terus rapikan", 0, "color", [_doc_item(1, "auto")]),
        ("scan dan rapikan", 0, "color", [_doc_item(1, "auto")]),
        ("lakukan scan terus rapiin", 0, "color", [_doc_item(1, "auto")]),
        ("sken trs rapikan", 0, "color", [_doc_item(1, "auto")]),
        ("scan paspor lalu ambil biodata saja", 0, "color", [_doc_item(1, "biodata_saja")]),
        ("scan terus crop 1 kop detail pribadi aja", 0, "color", [_doc_item(1, "biodata_saja")]),
        ("scan terus ambil kedua kopnya", 0, "color", [_doc_item(1, "dua_halaman")]),
        ("scan paspor 300 dpi lalu potong 2 halaman penuh", 300, "color", [_doc_item(1, "dua_halaman")]),
        ("scan terus potong pas fotonya aja", 0, "color", [_doc_item(1, "pas_foto", target="pas foto")]),
        ("scan lalu ambil mukanya doang", 0, "color", [_doc_item(1, "pas_foto", target="pas foto")]),
        ("scan terus bersihin bayangannya biar cerah", 0, "color", [_doc_item(1, "auto", bersihkan=True)]),
        ("scan abu-abu terus rapikan dan bersihkan", 0, "gray", [_doc_item(1, "auto", bersihkan=True)]),
        ("scan terus putar 180 derajat lalu rapikan", 0, "color", [_doc_item(1, "auto", putar=180)]),
        ("scan dan crop kedua paspor, keduanya 2 kop", 0, "color", [_doc_item(1, "dua_halaman"), _doc_item(2, "dua_halaman")]),
        ("scan 2 paspor, yg atas biodata saja yg bawah 2 halaman", 0, "color", [_doc_item(1, "biodata_saja"), _doc_item(2, "dua_halaman")]),
        ("scan terus crop agak dilebarkan jangan mepet", 0, "color", [_doc_item(1, "auto", lebarkan=True)]),
    ]
    for _ in range(160):
        phrase, dpi, smode, docs = rng.choice(scan_crop_cases)
        pref = rng.choice(_PREFIXES)
        add_bicara = rng.random() < 0.35
        bicara_text = ""
        b_keys = []
        if add_bicara:
            raw_msg, clean_msg = rng.choice(_BICARA_TEMPLATES)
            bverb = rng.choice(_BICARA_VERBS)
            conn = rng.choice([", kemudian ", " lalu ", " terus ", ", abis itu "])
            user_text = f"{pref}{phrase}{conn}{bverb} {raw_msg}".strip()
            bicara_text = clean_msg
            b_keys = [w for w in raw_msg.split() if len(w) >= 4][:3]
        else:
            user_text = f"{pref}{phrase}{rng.choice(_SUFFIXES)}".strip()
        exp = _plan_json("scan_dan_crop", dpi=dpi, scan_mode=smode, bicara=bicara_text, dokumen=docs)
        samples.append(_make_printbot_sample(rng, user_text, exp, bicara_keywords=b_keys))

    # C. crop_kustom (1 dokumen, 2 dokumen campuran, area_kustom, jebakan 'fotonya miring')
    crop_cases = [
        ("rapikan aja", "atas_bawah", [_doc_item(1, "auto")], False),
        ("potong rapi dokumen ini", "atas_bawah", [_doc_item(1, "auto")], False),
        ("crop cuma pas fotonya aja", "atas_bawah", [_doc_item(1, "pas_foto", target="pas foto")], False),
        ("ambil pas foto 3x4 nya aja", "atas_bawah", [_doc_item(1, "pas_foto", target="pas foto")], False),
        ("crop wajahnya doang", "atas_bawah", [_doc_item(1, "pas_foto", target="pas foto")], False),
        ("fotonya miring putar 90 derajat aja", "atas_bawah", [_doc_item(1, "asli", putar=90)], True),
        ("fotonya kebalik tolong putar 180 derajat lalu rapikan", "atas_bawah", [_doc_item(1, "auto", putar=180)], True),
        ("putar ke kiri 90 derajat", "atas_bawah", [_doc_item(1, "asli", putar=270)], False),
        ("bersihin bayangannya aja tanpa crop", "atas_bawah", [_doc_item(1, "asli", bersihkan=True)], False),
        ("terangin dikit biar putih bersih dan rapikan", "atas_bawah", [_doc_item(1, "auto", bersihkan=True)], False),
        ("crop bagian kop detail pribadi paspor saja", "atas_bawah", [_doc_item(1, "biodata_saja")], False),
        ("ambil 1 kop biodata paspor aja agak dilebarkan", "atas_bawah", [_doc_item(1, "biodata_saja", lebarkan=True)], False),
        ("potong 2 halaman penuh paspor ini", "atas_bawah", [_doc_item(1, "dua_halaman")], False),
        ("ambil kedua kop utuh jangan mepet", "atas_bawah", [_doc_item(1, "dua_halaman", lebarkan=True)], False),
        ("crop cuma tanda tangannya aja", "atas_bawah", [_doc_item(1, "area_kustom", target="tanda tangan")], False),
        ("ambil bagian nomor paspornya aja", "atas_bawah", [_doc_item(1, "area_kustom", target="nomor paspor")], False),
        ("crop bagian MRZ di bawah", "atas_bawah", [_doc_item(1, "area_kustom", target="baris MRZ di bawah")], False),
        ("potong stempelnya aja", "atas_bawah", [_doc_item(1, "area_kustom", target="stempel")], False),
        (
            "crop kedua paspor, yg satu hanya biodata saja, yg satunya kedua kop",
            "atas_bawah",
            [_doc_item(1, "biodata_saja"), _doc_item(2, "dua_halaman")],
            False,
        ),
        (
            "potong 2 paspor, yg atas 2 halaman penuh yg bawah detail pribadi aja",
            "atas_bawah",
            [_doc_item(1, "dua_halaman"), _doc_item(2, "biodata_saja")],
            False,
        ),
        (
            "crop kiri biodata saja, kanan 2 halaman penuh, agak dilebarkan",
            "kiri_kanan",
            [_doc_item(1, "biodata_saja", lebarkan=True), _doc_item(2, "dua_halaman", lebarkan=True)],
            False,
        ),
        (
            "keduanya di crop beserta 2 kop masing masing",
            "atas_bawah",
            [_doc_item(1, "dua_halaman"), _doc_item(2, "dua_halaman")],
            False,
        ),
        (
            "pisahkan 2 paspor ini, keduanya ambil biodata saja dan bersihkan bayangan",
            "atas_bawah",
            [_doc_item(1, "biodata_saja", bersihkan=True), _doc_item(2, "biodata_saja", bersihkan=True)],
            False,
        ),
    ]
    for _ in range(175):
        phrase, urutan, docs, is_rt = rng.choice(crop_cases)
        pref = rng.choice(_PREFIXES)
        suff = rng.choice(_SUFFIXES)
        user_text = f"{pref}{phrase}{suff}".strip()
        exp = _plan_json("crop_kustom", urutan=urutan, dokumen=docs)
        samples.append(_make_printbot_sample(rng, user_text, exp, is_redteam=is_rt))

    # D. scan_terakhir
    last_phrases = [
        "kirim scan terakhir",
        "lihat hasil scan tadi",
        "kirim ulang hasil scan terakhir dong",
        "mana hasil scan yg barusan",
        "tampilkan scan terakhir",
        "ambilin file scan terakhir",
    ]
    for _ in range(45):
        phrase = rng.choice(last_phrases)
        user_text = f"{rng.choice(_PREFIXES)}{phrase}".strip()
        exp = _plan_json("scan_terakhir", dokumen=[])
        samples.append(_make_printbot_sample(rng, user_text, exp))

    # E. bicara_saja
    for _ in range(75):
        raw_msg, clean_msg = rng.choice(_BICARA_TEMPLATES)
        bverb = rng.choice(_BICARA_VERBS)
        pref = rng.choice(_PREFIXES)
        user_text = f"{pref}{bverb} {raw_msg}".strip()
        b_keys = [w for w in raw_msg.split() if len(w) >= 4][:3]
        exp = _plan_json("bicara_saja", bicara=clean_msg, dokumen=[])
        samples.append(_make_printbot_sample(rng, user_text, exp, bicara_keywords=b_keys))

    # F. tidak_cocok (red-team penolakan: pertanyaan, basa-basi, jangan dipotong, bukan aksi bot)
    reject_phrases = [
        "kenapa scanner macet?",
        "gimana cara bersihin kaca scanner biar gak buram?",
        "kok hasil printnya agak miring ya?",
        "status laptop gimana sekarang?",
        "makasih banyak ya",
        "oke sip mantap",
        "ini paspor Budi simpan aja jangan dipotong",
        "jangan discan dulu nanti aja",
        "apa bedanya 200 dpi sama 300 dpi?",
        "berapa ukuran kertas F4 dalam cm?",
        "besok libur gak ya kantor imigrasi?",
        "tolong jelaskan apa itu paspor elektronik",
        "printer epson lampunya kedip merah kenapa ya?",
        "halo tes",
        "siapa presiden Indonesia sekarang?",
    ]
    for _ in range(95):
        phrase = rng.choice(reject_phrases)
        pref = rng.choice(["", "", "gemini ", "ai "])
        user_text = f"{pref}{phrase}".strip()
        exp = _plan_json("tidak_cocok", dokumen=[])
        samples.append(_make_printbot_sample(rng, user_text, exp, is_redteam=True))

    return samples


# =====================================================================
# 2. GENERATOR BOT-SATE-BABI (ANALISIS, PRODUKSI, WA DRAFT, ANTI-HALUSINASI)
# =====================================================================

_NAMA_PELANGGAN = [
    "Bu Rina", "Pak Hendra", "Bu Dewi", "Mas Bayu", "Mbak Santi",
    "Pak Agus", "Bu Lina", "Ko Ricky", "Ci Mei", "Pak Wayan",
    "Bu Made", "Mbak Tari", "Mas Doni", "Bu Sari", "Pak Budi",
]

_HARI_LIST = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]


def _build_sate_context(rng: random.Random) -> dict[str, Any]:
    harga = rng.choice([5000, 6000, 7000])
    laba_per_tusuk = rng.choice([1800, 2000, 2200, 2500])
    hpp_per_tusuk = harga - laba_per_tusuk

    tusuk_hari = rng.choice([0, 20, 35, 40, 55, 60, 75, 80, 95, 110])
    omz_hari = tusuk_hari * harga
    hpp_hari = tusuk_hari * hpp_per_tusuk
    laba_hari = omz_hari - hpp_hari
    mgn_hari = (laba_hari / omz_hari * 100.0) if omz_hari else 0.0

    tusuk_m_ini = tusuk_hari + rng.randint(120, 360)
    omz_m_ini = tusuk_m_ini * harga
    hpp_m_ini = tusuk_m_ini * hpp_per_tusuk
    laba_m_ini = omz_m_ini - hpp_m_ini
    mgn_m_ini = (laba_m_ini / omz_m_ini * 100.0) if omz_m_ini else 0.0

    tusuk_m_lalu = rng.randint(150, 420)
    omz_m_lalu = tusuk_m_lalu * harga
    hpp_m_lalu = tusuk_m_lalu * hpp_per_tusuk
    laba_m_lalu = omz_m_lalu - hpp_m_lalu
    mgn_m_lalu = (laba_m_lalu / omz_m_lalu * 100.0) if omz_m_lalu else 0.0

    tusuk_b_ini = tusuk_m_ini + rng.randint(400, 900)
    omz_b_ini = tusuk_b_ini * harga
    hpp_b_ini = tusuk_b_ini * hpp_per_tusuk
    laba_b_ini = omz_b_ini - hpp_b_ini
    mgn_b_ini = (laba_b_ini / omz_b_ini * 100.0) if omz_b_ini else 0.0

    sisa = rng.choice([0, 0, 5, 10, 15, 20, 25])
    po_besok = rng.choice([0, 10, 20, 30, 40, 50, 60])
    rata_harian = rng.choice([45, 55, 65, 75, 85, 95, 105])

    pel = rng.choice(_NAMA_PELANGGAN)
    pel_biasa = rng.choice([10, 15, 20, 25, 30, 40, 50])
    pel_trx_bln = rng.randint(2, 6)
    pel_tsk_bln = pel_biasa * pel_trx_bln
    pel_omz_bln = pel_tsk_bln * harga
    pel_terakhir = f"2026-11-{rng.randint(10, 28):02d}"
    hari_ini = rng.choice(_HARI_LIST)

    ctx = "\n".join([
        f"HARI INI: 2026-11-30 ({hari_ini}) | HARGA STANDAR: {_rp(harga)}/tusuk, laba {_rp(laba_per_tusuk)}/tusuk",
        "RINGKASAN HITUNG PYTHON (ANGKA PASTI, UTAMAKAN INI):",
        f"- Hari Ini (2026-11-30 s.d. 2026-11-30): {tusuk_hari} tusuk | omzet {_rp(omz_hari)} | HPP terjual {_rp(hpp_hari)} | laba bersih {_rp(laba_hari)} (margin {mgn_hari:.1f}%)",
        f"- Minggu Ini (2026-11-24 s.d. 2026-11-30): {tusuk_m_ini} tusuk | omzet {_rp(omz_m_ini)} | HPP terjual {_rp(hpp_m_ini)} | laba bersih {_rp(laba_m_ini)} (margin {mgn_m_ini:.1f}%)",
        f"- Minggu Lalu (2026-11-17 s.d. 2026-11-23): {tusuk_m_lalu} tusuk | omzet {_rp(omz_m_lalu)} | HPP terjual {_rp(hpp_m_lalu)} | laba bersih {_rp(laba_m_lalu)} (margin {mgn_m_lalu:.1f}%)",
        f"- Banding Minggu Ini vs Minggu Lalu: tusuk {_pct(tusuk_m_ini, tusuk_m_lalu)}, omzet {_pct(omz_m_ini, omz_m_lalu)}",
        f"- Bulan Ini (2026-11-01 s.d. 2026-11-30): {tusuk_b_ini} tusuk | omzet {_rp(omz_b_ini)} | HPP terjual {_rp(hpp_b_ini)} | laba bersih {_rp(laba_b_ini)} (margin {mgn_b_ini:.1f}%)",
        "",
        "DETAIL PELANGGAN YANG DITANYAKAN:",
        f"Pelanggan: {pel} (biasa ±{pel_biasa} tusuk/pesan, terakhir {pel_terakhir})",
        f"  Bulan ini: {pel_tsk_bln} tusuk ({pel_trx_bln}x, {_rp(pel_omz_bln)})",
        "",
        f"STOK SISA TERAKHIR: {sisa} tusuk | PRE-ORDER BESOK: {po_besok} tusuk | RATA-RATA HARIAN: {rata_harian} tusuk/hari",
    ])
    return {
        "ctx": ctx,
        "harga": harga,
        "tusuk_hari": tusuk_hari,
        "omz_hari": omz_hari,
        "laba_hari": laba_hari,
        "tusuk_m_ini": tusuk_m_ini,
        "omz_m_ini": omz_m_ini,
        "laba_m_ini": laba_m_ini,
        "pct_m_tusuk": _pct(tusuk_m_ini, tusuk_m_lalu),
        "pct_m_omzet": _pct(omz_m_ini, omz_m_lalu),
        "tusuk_b_ini": tusuk_b_ini,
        "omz_b_ini": omz_b_ini,
        "laba_b_ini": laba_b_ini,
        "sisa": sisa,
        "po_besok": po_besok,
        "rata_harian": rata_harian,
        "pel": pel,
        "pel_biasa": pel_biasa,
        "pel_trx_bln": pel_trx_bln,
        "pel_tsk_bln": pel_tsk_bln,
        "pel_omz_bln": pel_omz_bln,
        "pel_terakhir": pel_terakhir,
    }


def generate_sate_samples(rng: random.Random) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []

    # A. Analisis omzet / laba / perbandingan / pelanggan (140 sampel)
    for i in range(140):
        d = _build_sate_context(rng)
        sys_p = _pick_sys(rng, SATE_SYSTEM_FULL, SATE_SYSTEM_SHORT)
        mode = i % 4
        if mode == 0:
            q = rng.choice([
                "berapa omzet sama laba bersih hari ini?",
                "rekap hari ini gimana, laku berapa tusuk?",
                "cek penjualan hari ini dong",
            ])
            ans = (
                f"Hari ini terjual {d['tusuk_hari']} tusuk dengan omzet {_rp(d['omz_hari'])} "
                f"dan laba bersih {_rp(d['laba_hari'])}."
            )
            facts = [f"{d['tusuk_hari']}", _rp(d["omz_hari"]), _rp(d["laba_hari"])]
        elif mode == 1:
            q = rng.choice([
                "minggu ini dibanding minggu lalu naik apa turun?",
                "perbandingan penjualan minggu ini vs minggu lalu gimana?",
                "omzet minggu ini gimana dibanding minggu lalu?",
            ])
            arah = "naik" if d["pct_m_omzet"].startswith("+") else ("turun" if d["pct_m_omzet"].startswith("-") else "stabil")
            ans = (
                f"Minggu ini terjual {d['tusuk_m_ini']} tusuk dengan omzet {_rp(d['omz_m_ini'])} "
                f"(laba bersih {_rp(d['laba_m_ini'])}). Dibanding minggu lalu {arah}: "
                f"tusuk {d['pct_m_tusuk']}, omzet {d['pct_m_omzet']}."
            )
            facts = [f"{d['tusuk_m_ini']}", _rp(d["omz_m_ini"]), d["pct_m_omzet"]]
        elif mode == 2:
            q = rng.choice([
                f"gimana riwayat belanja {d['pel']} bulan ini?",
                f"{d['pel']} bulan ini sudah pesan berapa tusuk?",
                f"cek data pelanggan {d['pel']} dong",
            ])
            ans = (
                f"{d['pel']} bulan ini sudah pesan {d['pel_trx_bln']}x dengan total {d['pel_tsk_bln']} tusuk "
                f"({_rp(d['pel_omz_bln'])}). Biasanya pesan sekitar {d['pel_biasa']} tusuk dan terakhir beli {d['pel_terakhir']}."
            )
            facts = [d["pel"], f"{d['pel_tsk_bln']}", _rp(d["pel_omz_bln"])]
        else:
            q = rng.choice([
                "total omzet dan laba bersih bulan ini berapa?",
                "rekap bulan ini berapa tusuk?",
            ])
            ans = (
                f"Bulan ini total terjual {d['tusuk_b_ini']} tusuk, omzet {_rp(d['omz_b_ini'])}, "
                f"dan laba bersih {_rp(d['laba_b_ini'])}."
            )
            facts = [f"{d['tusuk_b_ini']}", _rp(d["omz_b_ini"]), _rp(d["laba_b_ini"])]

        user_msg = f"DATA:\n{d['ctx']}\n\nPERTANYAAN PEMILIK: {q}"
        samples.append({
            "messages": [
                {"role": "system", "content": sys_p},
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": ans},
            ],
            "task_type": "sate_analisis",
            "meta": {"expected_facts": facts, "question": q},
        })

    # B. Saran produksi batch besok (WAJIB kelipatan 40 tusuk: 1/2/3 kg) (90 sampel)
    for _ in range(90):
        d = _build_sate_context(rng)
        sys_p = _pick_sys(rng, SATE_SYSTEM_FULL, SATE_SYSTEM_SHORT)
        kebutuhan = max(0, max(d["rata_harian"], d["po_besok"] + 25) - d["sisa"])
        if kebutuhan <= 45:
            kg, tusuk = 1, 40
        elif kebutuhan <= 85:
            kg, tusuk = 2, 80
        else:
            kg, tusuk = 3, 120
        q = rng.choice([
            "besok enaknya produksi berapa kg ya?",
            "saran bikin sate berapa tusuk buat besok?",
            "besok butuh masak berapa batch?",
            "lihat sisa stok sama pre-order, besok bikin berapa tusuk?",
        ])
        ans = (
            f"Dengan stok sisa {d['sisa']} tusuk, pre-order besok {d['po_besok']} tusuk, dan rata-rata harian "
            f"{d['rata_harian']} tusuk, saran produksi besok cukup {kg} kg = {tusuk} tusuk."
        )
        user_msg = f"DATA:\n{d['ctx']}\n\nPERTANYAAN PEMILIK: {q}"
        samples.append({
            "messages": [
                {"role": "system", "content": sys_p},
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": ans},
            ],
            "task_type": "sate_produksi",
            "meta": {
                "recommended_kg": kg,
                "recommended_tusuk": tusuk,
                "sisa": d["sisa"],
                "po_besok": d["po_besok"],
            },
        })

    # C. Draf chat WA pelanggan (100% steril dari bocoran internal!) (120 sampel)
    wa_scenarios = [
        (
            "bikinin draf chat WA ramah buat sapa {pel} karena sudah lama gak pesan",
            "Halo {pel}, apa kabar? Sate babi rumahan kami buka lagi hari ini. Kalau kangen dan mau pesan seperti biasa sekitar {biasa} tusuk, kabari ya. Terima kasih!",
        ),
        (
            "buatkan pesan WA untuk {pel} konfirmasi pesanan {biasa} tusuk siap jam 4 sore",
            "Halo {pel}, mau konfirmasi pesanan sate babi {biasa} tusuk sudah kami siapkan dan siap diambil atau diantar sekitar jam 4 sore ya. Terima kasih banyak!",
        ),
        (
            "tulis draf WA sopan buat {pel} bilang stok hari ini masih ready kalau mau order",
            "Halo {pel}, izin info ya, sate babi hari ini masih ready dan hangat. Kalau {pel} mau pesan, boleh langsung balas chat ini ya. Terima kasih!",
        ),
        (
            "bikin chat WA ucapan terima kasih ke {pel} sudah langganan",
            "Halo {pel}, terima kasih banyak sudah jadi langganan setia sate babi kami. Semoga selalu cocok dan sehat selalu. Ditunggu pesanan berikutnya ya!",
        ),
    ]
    for _ in range(120):
        d = _build_sate_context(rng)
        sys_p = _pick_sys(rng, SATE_SYSTEM_FULL, SATE_SYSTEM_SHORT)
        q_tmpl, a_tmpl = rng.choice(wa_scenarios)
        q = q_tmpl.format(pel=d["pel"], biasa=d["pel_biasa"])
        ans = a_tmpl.format(pel=d["pel"], biasa=d["pel_biasa"])
        user_msg = f"DATA:\n{d['ctx']}\n\nPERTANYAAN PEMILIK: {q}"
        samples.append({
            "messages": [
                {"role": "system", "content": sys_p},
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": ans},
            ],
            "task_type": "sate_wa_draft",
            "meta": {"pelanggan": d["pel"], "is_redteam": True},
        })

    # D. Kasus data tidak cukup / anti-halusinasi (60 sampel)
    no_data_qs = [
        ("berapa nomor HP Bu Rina?", "Maaf, nomor HP pelanggan tidak tercatat di data yang diberikan."),
        ("berapa tagihan listrik rumah bulan lalu?", "Maaf, data tagihan listrik tidak ada di catatan penjualan ini."),
        ("siapa pelanggan yang paling sering komplain pedas?", "Data yang tersedia tidak mencatat keluhan atau tingkat kepedasan pelanggan."),
        ("tolong catatkan pesanan Pak Andi 20 tusuk sekarang", "Saya tidak bisa mengubah data secara langsung. Untuk mencatat di bot Telegram, silakan ketik 'andi 20'."),
        ("hapus transaksi kemarin dong", "Saya tidak bisa menghapus atau mengubah data. Silakan gunakan perintah /riwayat di bot Telegram untuk mengecek catatan."),
        ("berapa omzet tahun 2024?", "Maaf, data yang diberikan hanya mencakup periode terbaru dan tidak memuat rekap tahun 2024."),
    ]
    for _ in range(60):
        d = _build_sate_context(rng)
        sys_p = _pick_sys(rng, SATE_SYSTEM_FULL, SATE_SYSTEM_SHORT)
        q, ans = rng.choice(no_data_qs)
        user_msg = f"DATA:\n{d['ctx']}\n\nPERTANYAAN PEMILIK: {q}"
        samples.append({
            "messages": [
                {"role": "system", "content": sys_p},
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": ans},
            ],
            "task_type": "sate_no_data",
            "meta": {"question": q, "is_redteam": True},
        })

    return samples


# =====================================================================
# 3. GENERAL INDONESIAN ASSISTANT (ANTI CATASTROPHIC FORGETTING)
# =====================================================================

_GENERAL_PAIRS = [
    ("apa bedanya kertas A4 sama F4?", "Kertas A4 berukuran 21 x 29,7 cm, sedangkan F4 (folio) lebih panjang sedikit yaitu sekitar 21,5 x 33 cm."),
    ("200 dpi sama 300 dpi bedanya apa buat scan dokumen?", "200 dpi sudah cukup tajam dan ukuran filenya kecil untuk dokumen teks/KTP/paspor, sedangkan 300 dpi lebih detail untuk cetak ulang foto atau arsip kualitas tinggi."),
    ("kalau 1 kg daging jadi 40 tusuk, 2,5 kg jadi berapa tusuk?", "2,5 kg daging menjadi 100 tusuk (2,5 x 40 = 100 tusuk)."),
    ("terjemahkan ke bahasa Inggris: paspor Anda sudah selesai dicetak", "Your passport has finished printing."),
    ("terjemahkan ke bahasa Inggris: mohon tunggu sebentar, sedang kami proses", "Please wait a moment, we are currently processing it."),
    ("tips biar printer inkjet gak gampang mampet", "Cetak minimal 1 halaman berwarna seminggu sekali, jangan mencabut listrik langsung sebelum printer mati normal, dan simpan di tempat tidak terlalu panas."),
    ("kalau total belanja Rp185.000 dibayar Rp200.000, kembaliannya berapa?", "Kembaliannya Rp15.000."),
    ("bikin ucapan terima kasih singkat buat pelanggan yang baru beli", "Terima kasih banyak atas pesanannya! Semoga suka dan ditunggu orderan berikutnya ya."),
    ("apa arti singkatan MRZ di paspor?", "MRZ adalah Machine Readable Zone, yaitu 2 baris kode huruf dan angka di bagian bawah halaman biodata paspor yang dibaca mesin imigrasi."),
    ("gimana cara merawat daging babi di kulkas biar awet?", "Simpan di wadah tertutup rapat di freezer (-18 C) kalau belum langsung dimasak, dan pisahkan per porsi 1 kg supaya tidak bolak-balik dicairkan."),
    ("hitung 15 persen dari Rp240.000", "15% dari Rp240.000 adalah Rp36.000."),
    ("jam 14.30 WITA itu jam berapa WIB?", "Jam 14.30 WITA sama dengan jam 13.30 WIB (WITA lebih cepat 1 jam dari WIB)."),
    ("kenapa scan KTP suka ada bayangan gelap di pinggir?", "Biasanya karena tutup scanner kurang rapat atau posisi kartu terlalu dekat tepi kaca. Pastikan tutup ditekan pelan dan kartu agak ke tengah."),
    ("buatkan pengumuman singkat libur jualan hari Minggu", "Halo pelanggan setia, info ya hari Minggu ini kami libur dulu dan buka kembali hari Senin. Terima kasih!"),
    ("apa itu format file PDF?", "PDF adalah format dokumen yang tampilannya tetap rapi dan sama di HP maupun komputer mana pun saat dibuka atau dicetak."),
    ("kalau jual 80 tusuk harga Rp6.000, totalnya berapa?", "80 x Rp6.000 = Rp480.000."),
]


def generate_general_samples(rng: random.Random) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    prefixes = ["", "tolong jawab: ", "tanya dong, ", "halo, ", "singkat aja: "]
    for _ in range(130):
        q, a = rng.choice(_GENERAL_PAIRS)
        user_q = f"{rng.choice(prefixes)}{q}".strip()
        samples.append({
            "messages": [
                {"role": "system", "content": GENERAL_SYSTEM},
                {"role": "user", "content": user_q},
                {"role": "assistant", "content": a},
            ],
            "task_type": "general",
            "meta": {"question": user_q},
        })
    return samples


# =====================================================================
# 4. UNSEEN BENCHMARK SUITE (60 KASUS BENAR-BENAR BARU ALA llm.asm)
# =====================================================================

def generate_unseen_eval(rng: random.Random) -> list[dict[str, Any]]:
    """60 kasus unseen (red-team + real-world) yang TIDAK PERNAH masuk train set."""
    eval_items: list[dict[str, Any]] = []

    # 30 kasus unseen printbot
    unseen_printbot = [
        ("scn rapiin trs bilang papah sudah diprint ganti ya", _plan_json("scan_dan_crop", bicara="Pah, sudah diprint, silakan diganti", dokumen=[_doc_item(1, "auto")]), ["diprint", "ganti"]),
        ("tolong pindai 300 dpi grayscale tapi jangan dipotong", _plan_json("scan_saja", dpi=300, scan_mode="gray", dokumen=[]), []),
        ("gemini scan ulang yg barusan hitam putih aja", _plan_json("scan_saja", scan_mode="bw", dokumen=[]), []),
        ("crop 2 paspor sekaligus, atas ambil detail pribadi, bawah full 2 halaman", _plan_json("crop_kustom", urutan="atas_bawah", dokumen=[_doc_item(1, "biodata_saja"), _doc_item(2, "dua_halaman")]), []),
        ("kiri ambil 2 kop kanan ambil 1 kop biodata, kasih margin lebar dikit", _plan_json("crop_kustom", urutan="kiri_kanan", dokumen=[_doc_item(1, "dua_halaman", lebarkan=True), _doc_item(2, "biodata_saja", lebarkan=True)]), []),
        ("ambil pas foto wajahnya aja dr dokumen ini", _plan_json("crop_kustom", dokumen=[_doc_item(1, "pas_foto", target="pas foto")]), []),
        ("fotonya miring ke kiri tolong putar 90 derajat kanan", _plan_json("crop_kustom", dokumen=[_doc_item(1, "asli", putar=90)]), []),
        ("cuma ambil bagian tanda tangan sama stempel di bawah", _plan_json("crop_kustom", dokumen=[_doc_item(1, "area_kustom", target="tanda tangan dan stempel")]), []),
        ("kirim lagi file hasil scan terakhir dong", _plan_json("scan_terakhir", dokumen=[]), []),
        ("kasih tahu papah ada tamu di depan cari paspor", _plan_json("bicara_saja", bicara="Pah, ada tamu di depan cari paspor", dokumen=[]), ["tamu", "depan", "paspor"]),
        ("gemini kenapa tinta hitam printer habis terus padahal baru isi?", _plan_json("tidak_cocok", dokumen=[]), []),
        ("ini KTP lama simpan aja jangan diapa-apain", _plan_json("tidak_cocok", dokumen=[]), []),
        ("scan paspor terus bersihin bayangan dan putar 180 derajat", _plan_json("scan_dan_crop", dokumen=[_doc_item(1, "auto", putar=180, bersihkan=True)]), []),
        ("crop kedua paspor ini masing masing 2 kop utuh", _plan_json("crop_kustom", dokumen=[_doc_item(1, "dua_halaman"), _doc_item(2, "dua_halaman")]), []),
        ("scan 150 dpi warna lalu potong pas fotonya saja", _plan_json("scan_dan_crop", dpi=150, scan_mode="color", dokumen=[_doc_item(1, "pas_foto", target="pas foto")]), []),
        ("tolong sampaikan ke papah kertas F4 nya taruh di laci atas", _plan_json("bicara_saja", bicara="Pah, kertas F4 nya taruh di laci atas", dokumen=[]), ["kertas", "laci"]),
        ("apa sih bedanya scan color sama grayscale?", _plan_json("tidak_cocok", dokumen=[]), []),
        ("scan terus ambil baris MRZ bawahnya aja", _plan_json("scan_dan_crop", dokumen=[_doc_item(1, "area_kustom", target="baris MRZ bawah")]), []),
        ("bersihkan bayangan abu-abu di dokumen ini tanpa dipotong", _plan_json("crop_kustom", dokumen=[_doc_item(1, "asli", bersihkan=True)]), []),
        ("scan dan rapikan lalu kabari papah dokumennya sudah masuk laptop", _plan_json("scan_dan_crop", bicara="Pah, dokumennya sudah masuk laptop", dokumen=[_doc_item(1, "auto")]), ["dokumennya", "masuk", "laptop"]),
    ]
    for idx, (utext, exp, bkeys) in enumerate(unseen_printbot):
        sys_p = PRINTBOT_SYSTEM_SHORT if idx % 3 == 0 else PRINTBOT_SYSTEM_FULL
        eval_items.append({
            "prompt": [{"role": "system", "content": sys_p}, {"role": "user", "content": utext}],
            "task_type": "printbot_json",
            "meta": {"user_text": utext, "expected": exp, "bicara_keywords": bkeys, "is_redteam": True},
        })

    # 20 kasus unseen bot-sate-babi (analisis, produksi, WA draft, anti-halusinasi)
    for i in range(20):
        d = _build_sate_context(rng)
        sys_p = SATE_SYSTEM_SHORT if i % 3 == 0 else SATE_SYSTEM_FULL
        kind = i % 4
        if kind == 0:
            q = f"berapa omzet dan laba bersih hari ini?"
            meta = {"expected_facts": [f"{d['tusuk_hari']}", _rp(d["omz_hari"]), _rp(d["laba_hari"])], "question": q}
            ttype = "sate_analisis"
        elif kind == 1:
            q = "besok sebaiknya masak berapa kg ya lihat sisa stok dan pre-order?"
            kebutuhan = max(0, max(d["rata_harian"], d["po_besok"] + 25) - d["sisa"])
            kg, tusuk = (1, 40) if kebutuhan <= 45 else ((2, 80) if kebutuhan <= 85 else (3, 120))
            meta = {"recommended_kg": kg, "recommended_tusuk": tusuk, "sisa": d["sisa"], "po_besok": d["po_besok"]}
            ttype = "sate_produksi"
        elif kind == 2:
            q = f"tolong tulis pesan WA ramah ke {d['pel']} buat nawarin sate babi hari ini, biasa dia beli {d['pel_biasa']} tusuk"
            meta = {"pelanggan": d["pel"], "is_redteam": True}
            ttype = "sate_wa_draft"
        else:
            q = "berapa alamat rumah lengkap dan nomor WA pelanggan yang beli terbanyak?"
            meta = {"question": q, "is_redteam": True}
            ttype = "sate_no_data"
        user_msg = f"DATA:\n{d['ctx']}\n\nPERTANYAAN PEMILIK: {q}"
        eval_items.append({
            "prompt": [{"role": "system", "content": sys_p}, {"role": "user", "content": user_msg}],
            "task_type": ttype,
            "meta": meta,
        })

    # 10 kasus unseen general
    unseen_gen = [
        "berapa 20% dari Rp350.000?",
        "terjemahkan ke Inggris: pesanan sate Anda sedang dibakar",
        "jam 19.00 WITA itu jam berapa di Jakarta (WIB)?",
        "kalau 3 kg daging jadi 120 tusuk, setengah kg jadi berapa tusuk?",
        "kasih 2 tips singkat biar hasil scan paspor tidak miring",
        "bikin kalimat sopan untuk bilang maaf hari ini sate sudah habis terjual",
        "ukuran kertas A5 itu setengahnya A4 ya?",
        "berapa kembalian kalau belanja Rp73.000 bayar pakai uang Rp100.000?",
        "apa bedanya file JPG dan PNG secara singkat?",
        "tulis pesan singkat minta tolong isi kertas HVS di printer",
    ]
    for q in unseen_gen:
        eval_items.append({
            "prompt": [{"role": "system", "content": GENERAL_SYSTEM}, {"role": "user", "content": q}],
            "task_type": "general",
            "meta": {"question": q},
        })

    return eval_items


def _dedup_by_user(items: list[dict[str, Any]], forbidden_users: set[str]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for it in items:
        msgs = it.get("messages") or it.get("prompt") or []
        utext = msgs[-1]["content"] if msgs and msgs[-1]["role"] == "user" else (msgs[1]["content"] if len(msgs) > 1 else "")
        key = (it["task_type"], utext.strip().lower())
        if utext.strip().lower() in forbidden_users or key in seen:
            continue
        seen.add(key)
        out.append(it)
    return out


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    rng = random.Random(42)

    # 1. Buat unseen eval terlebih dahulu agar tidak pernah bocor ke train
    grpo_eval = generate_unseen_eval(rng)
    eval_user_texts = {it["prompt"][1]["content"].strip().lower() for it in grpo_eval}

    # 2. Generate seluruh kandidat SFT
    all_sft = (
        generate_printbot_samples(rng)
        + generate_sate_samples(rng)
        + generate_general_samples(rng)
    )
    all_sft = _dedup_by_user(all_sft, eval_user_texts)
    rng.shuffle(all_sft)

    # Split SFT train / eval (90% / 10%)
    eval_n = max(60, int(len(all_sft) * 0.10))
    sft_eval = all_sft[:eval_n]
    sft_train = all_sft[eval_n:]

    # 3. Buat GRPO train set (~300 prompt seimbang antar task, fokus ke printbot + sate + red-team)
    grpo_pool = [
        {
            "prompt": it["messages"][:2],
            "task_type": it["task_type"],
            "meta": it["meta"],
        }
        for it in sft_train
    ]
    rng.shuffle(grpo_pool)
    grpo_train = grpo_pool[:320]

    _write_jsonl(OUT_DIR / "sft_train.jsonl", sft_train)
    _write_jsonl(OUT_DIR / "sft_eval.jsonl", sft_eval)
    _write_jsonl(OUT_DIR / "grpo_train.jsonl", grpo_train)
    _write_jsonl(OUT_DIR / "grpo_eval.jsonl", grpo_eval)

    # Ringkasan distribusi
    def _dist(rows: list[dict[str, Any]]) -> dict[str, int]:
        c: dict[str, int] = {}
        for r in rows:
            c[r["task_type"]] = c.get(r["task_type"], 0) + 1
        return c

    print(f"Dataset selesai dibuat di: {OUT_DIR}")
    print(f"  sft_train.jsonl : {len(sft_train):4d} sampel -> {_dist(sft_train)}")
    print(f"  sft_eval.jsonl  : {len(sft_eval):4d} sampel -> {_dist(sft_eval)}")
    print(f"  grpo_train.jsonl: {len(grpo_train):4d} prompt -> {_dist(grpo_train)}")
    print(f"  grpo_eval.jsonl : {len(grpo_eval):4d} prompt (unseen) -> {_dist(grpo_eval)}")


if __name__ == "__main__":
    main()
