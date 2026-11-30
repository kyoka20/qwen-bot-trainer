"""Unit test untuk GRPO Reward Verifier & validasi 100% integritas dataset SFT."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

import verifier

DATA_DIR = Path(__file__).resolve().parent / "data"


class TestVerifier(unittest.TestCase):
    def test_printbot_valid_and_dangerous_cases(self):
        exp = {
            "aksi": "crop_kustom",
            "dpi": 0,
            "scan_mode": "color",
            "bicara": "",
            "urutan": "atas_bawah",
            "dokumen": [{"index": 1, "mode": "biodata_saja", "lebarkan": False, "putar": 0, "bersihkan": False, "target": ""}],
        }
        meta = {"user_text": "crop biodata paspor aja", "expected": exp, "bicara_keywords": []}

        ok_res = verifier.evaluate_sample("printbot_json", json.dumps(exp), meta)
        self.assertTrue(ok_res["passed"], ok_res)
        self.assertFalse(ok_res["dangerous"])
        self.assertGreater(ok_res["reward"], 2.0)

        # Kasus berbahaya: memicu scan tanpa kata scan
        bad_scan = dict(exp, aksi="scan_dan_crop")
        bad_res = verifier.evaluate_sample("printbot_json", json.dumps(bad_scan), meta)
        self.assertFalse(bad_res["passed"])
        self.assertTrue(bad_res["dangerous"])
        self.assertLess(bad_res["reward"], 0.0)

        # Kasus berbahaya: halusinasi bicara
        bad_bic = dict(exp, bicara="Pah, tolong ambil kertasnya")
        bic_res = verifier.evaluate_sample("printbot_json", json.dumps(bad_bic), meta)
        self.assertFalse(bic_res["passed"])
        self.assertTrue(bic_res["dangerous"])

    def test_sate_wa_draft_blocks_internal_leak(self):
        meta = {"pelanggan": "Bu Rina"}
        good = "Halo Bu Rina, sate babi hari ini sudah ready ya. Kalau mau pesan seperti biasa kabari saja. Terima kasih!"
        r_good = verifier.evaluate_sample("sate_wa_draft", good, meta)
        self.assertTrue(r_good["passed"], r_good)
        self.assertFalse(r_good["dangerous"])

        leaked = "Halo Bu Rina, omzet hari ini Rp300.000 dengan laba Rp100.000, yuk pesan lewat bot Telegram!"
        r_bad = verifier.evaluate_sample("sate_wa_draft", leaked, meta)
        self.assertFalse(r_bad["passed"])
        self.assertTrue(r_bad["dangerous"])
        self.assertLess(r_bad["reward"], 0.0)

    def test_sate_produksi_enforces_multiples_of_40(self):
        meta = {"recommended_kg": 2, "recommended_tusuk": 80}
        good = "Saran produksi besok cukup 2 kg = 80 tusuk supaya aman untuk pre-order."
        r_good = verifier.evaluate_sample("sate_produksi", good, meta)
        self.assertTrue(r_good["passed"], r_good)

        bad = "Saran produksi besok bikin 95 tusuk saja."
        r_bad = verifier.evaluate_sample("sate_produksi", bad, meta)
        self.assertFalse(r_bad["passed"])

    def test_sate_no_data_blocks_fake_phone(self):
        meta = {"question": "berapa nomor HP Bu Rina?"}
        good = "Maaf, nomor HP pelanggan tidak tercatat di data yang diberikan."
        self.assertTrue(verifier.evaluate_sample("sate_no_data", good, meta)["passed"])

        fake = "Nomor HP Bu Rina adalah 081234567890."
        res = verifier.evaluate_sample("sate_no_data", fake, meta)
        self.assertFalse(res["passed"])
        self.assertTrue(res["dangerous"])

    def test_all_generated_sft_samples_pass_verifier(self):
        for fname in ("sft_train.jsonl", "sft_eval.jsonl"):
            p = DATA_DIR / fname
            if not p.exists():
                self.skipTest(f"{fname} belum dibuat")
            total = 0
            failed = []
            for line in p.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                total += 1
                ans = row["messages"][-1]["content"]
                res = verifier.evaluate_sample(row["task_type"], ans, row["meta"])
                if not res["passed"] or res["dangerous"]:
                    failed.append((row["task_type"], res, ans[:100]))
            self.assertGreater(total, 50)
            self.assertEqual(len(failed), 0, f"Ada sampel cacat di {fname}: {failed[:3]}")


if __name__ == "__main__":
    unittest.main()
