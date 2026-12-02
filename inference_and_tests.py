"""
inference_and_tests.py - Stage 8 (Objective 8):
  - Stateless 5-model predictor (Majority, TF-IDF-LR, TF-IDF-LSVM, DistilBERT, BERT-base)
  - Automated Self-Tests & pytest suite (empty input, >3,000-word input, PII, model loading, split check)
Run on Windows:
    python inference_and_tests.py
    python -m pytest -v inference_and_tests.py
"""
from __future__ import annotations

import json

import pytest
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd

from config import MODELS_DIR, PROCESSED_DIR, RESULTS_DIR, from_rel
from data_pipeline import (
    clean_html_and_whitespace,
    compute_fingerprint,
    count_words,
    screen_and_scrub_pii,
)
from models_and_eval import classical_probabilities, compute_metrics
from robustness_and_cost import build_noisy_texts
from stats_errors_and_plots import classify_error_type, mcnemar_test, paired_bootstrap_f1


class SentimentModelSuite:
    """Stateless 5-model sentiment classifier. Never logs or stores user inputs."""

    STORES_USER_INPUTS: bool = False

    def __init__(self, load_transformers: bool = True) -> None:
        self.manifest_path = MODELS_DIR / "model_manifest.json"
        self.classical_models: Dict[str, Any] = {}
        self.transformer_models: Dict[str, Dict[str, Any]] = {}
        self.max_seq_length: int = 128
        self.load_errors: List[str] = []
        self.loaded_successfully: bool = False
        self._load_all(load_transformers)

    def _load_all(self, load_transformers: bool) -> None:
        if not self.manifest_path.exists():
            self.load_errors.append(f"Missing manifest: {self.manifest_path}")
            return
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self.max_seq_length = int(manifest.get("max_seq_length", 128))

        for name, item in manifest.get("classical", {}).items():
            p = from_rel(item["model_rel_path"])
            if p.exists():
                self.classical_models[name] = joblib.load(p)
            else:
                self.load_errors.append(f"Missing classical model: {p}")

        if load_transformers:
            try:
                import torch
                from transformers import AutoModelForSequenceClassification, AutoTokenizer
            except ModuleNotFoundError as exc:
                self.load_errors.append(
                    f"Transformers/torch not installed ({exc.name}); "
                    f"classical models only."
                )
                return
            if not manifest.get("transformers"):
                self.load_errors.append(
                    "No Transformer checkpoints recorded in the manifest; "
                    "classical models only until Stage 3 has run."
                )
                return

            cuda_ok = torch.cuda.is_available()
            if not cuda_ok:
                torch.set_num_threads(min(8, max(2, os.cpu_count() or 2)))
            dev = torch.device("cuda" if cuda_ok else "cpu")

            for name, item in manifest.get("transformers", {}).items():
                ckpt = from_rel(item["checkpoint_rel_dir"])
                if ckpt.exists() and (ckpt / "config.json").exists():
                    tok = AutoTokenizer.from_pretrained(str(ckpt))
                    mdl = AutoModelForSequenceClassification.from_pretrained(
                        str(ckpt), low_cpu_mem_usage=True
                    ).to(dev)
                    mdl.eval()
                    self.transformer_models[name] = {"model": mdl, "tokenizer": tok, "device": dev}
                else:
                    self.load_errors.append(f"Missing transformer checkpoint: {ckpt}")

        self.loaded_successfully = (len(self.load_errors) == 0) and (
            len(self.classical_models) > 0
        )

    def explain_tfidf_terms(self, model_name: str, text: str, top_k: int = 6) -> List[Dict[str, Any]]:
        pipe = self.classical_models.get(model_name)
        if pipe is None or not hasattr(pipe, "named_steps"):
            return []
        vec = pipe.named_steps["tfidf"]
        clf = pipe.named_steps["clf"]
        xv = vec.transform([text])
        nz = xv.nonzero()[1]
        if len(nz) == 0:
            return []
        inv = {idx: term for term, idx in vec.vocabulary_.items()}
        coefs = clf.coef_[0]
        items = [
            {
                "term": inv.get(int(i), f"f_{i}"),
                "contribution": round(float(xv[0, i] * coefs[i]), 4),
                "direction": "Positive" if (xv[0, i] * coefs[i]) >= 0 else "Negative",
            }
            for i in nz
        ]
        items.sort(key=lambda d: abs(d["contribution"]), reverse=True)
        return items[:top_k]

    @property
    def n_models(self) -> int:
        """How many of the five models are actually loaded."""
        return len(self.classical_models) + len(self.transformer_models)

    def predict_review(self, raw_input: Optional[str]) -> Dict[str, Any]:
        if raw_input is None or not isinstance(raw_input, str):
            return {"valid": False, "error": "Input must be a text string.", "predictions": []}

        cleaned = clean_html_and_whitespace(raw_input)
        if not cleaned:
            return {
                "valid": False,
                "error": "Input review is empty or whitespace-only. Please type a review.",
                "predictions": [],
            }

        scrubbed, pii_c, _ = screen_and_scrub_pii(cleaned, mode="demo")
        wc = count_words(scrubbed)
        preds_out: List[Dict[str, Any]] = []

        for name in ("Majority", "TF-IDF-LR", "TF-IDF-LSVM"):
            if name not in self.classical_models:
                continue
            mdl = self.classical_models[name]
            t0 = time.perf_counter()
            pred = int(mdl.predict([scrubbed])[0])
            probs = classical_probabilities(mdl, [scrubbed])[0]
            lat_ms = (time.perf_counter() - t0) * 1000.0
            preds_out.append(
                {
                    "model_name": name,
                    "model_family": "Baseline" if name == "Majority" else "TF-IDF Classical",
                    "predicted_label": pred,
                    "sentiment": "Positive" if pred == 1 else "Negative",
                    "prob_positive": round(float(probs[1]), 4),
                    "confidence": round(float(probs[pred]), 4),
                    "latency_ms": round(lat_ms, 3),
                    "truncated_to_128_tokens": False,
                }
            )

        if self.transformer_models:
            import torch

            for name in ("DistilBERT", "BERT-base"):
                if name not in self.transformer_models:
                    continue
                b = self.transformer_models[name]
                tok, mdl, dev = b["tokenizer"], b["model"], b["device"]

                old_max = getattr(tok, "model_max_length", 512)
                tok.model_max_length = 10_000_000
                try:
                    full_ids = tok.encode(scrubbed, truncation=False)
                finally:
                    tok.model_max_length = old_max

                t0 = time.perf_counter()
                with torch.no_grad():
                    enc = tok(
                        [scrubbed], truncation=True, max_length=self.max_seq_length, return_tensors="pt"
                    ).to(dev)
                    logits = mdl(**enc).logits.float().cpu()
                    if dev.type == "cuda":
                        torch.cuda.synchronize()
                    probs = torch.softmax(logits, dim=-1).numpy()[0]
                lat_ms = (time.perf_counter() - t0) * 1000.0
                pred = int(np.argmax(probs))
                preds_out.append(
                    {
                        "model_name": name,
                        "model_family": "Transformer (BERT-based)",
                        "predicted_label": pred,
                        "sentiment": "Positive" if pred == 1 else "Negative",
                        "prob_positive": round(float(probs[1]), 4),
                        "confidence": round(float(probs[pred]), 4),
                        "latency_ms": round(lat_ms, 3),
                        "subword_tokens_total": len(full_ids),
                        "truncated_to_128_tokens": len(full_ids) > self.max_seq_length,
                    }
                )

        return {
            "valid": True,
            "error": None,
            "word_count": wc,
            "char_count": len(scrubbed),
            "pii_redacted_in_memory": sum(pii_c.values()) > 0,
            "pii_counts": pii_c,
            "stored_to_disk": False,
            "tfidf_top_terms_lr": self.explain_tfidf_terms("TF-IDF-LR", scrubbed, top_k=6),
            "predictions": preds_out,
        }


# ============================================================================
# STAGE 8 AUTOMATED SELF-TESTS
# ============================================================================
def run_stage8_self_tests() -> Dict[str, Any]:
    checks: List[Dict[str, Any]] = []

    def add_check(name: str, ok: bool, detail: str) -> None:
        checks.append({"check": name, "passed": bool(ok), "detail": detail})

    suite = SentimentModelSuite(load_transformers=True)
    loaded = set(suite.classical_models) | set(suite.transformer_models)
    expected = {"Majority", "TF-IDF-LR", "TF-IDF-LSVM", "DistilBERT", "BERT-base"}
    add_check(
        "model_loading_all_5_models",
        suite.loaded_successfully and expected.issubset(loaded),
        f"Loaded={sorted(loaded)}, errors={suite.load_errors}",
    )

    e1 = suite.predict_review("")
    e2 = suite.predict_review("   \t\n  ")
    e3 = suite.predict_review("<div><br/></div>")
    add_check(
        "empty_and_whitespace_rejected_safely",
        (not e1["valid"]) and (not e2["valid"]) and (not e3["valid"]),
        f"Message='{e1.get('error')}'",
    )

    long_txt = (
        "Fantastic build quality, crisp tactile buttons, smooth sticks, and long battery life. " * 250
    )
    l_res = suite.predict_review(long_txt)
    b_preds = [p for p in l_res["predictions"] if p["model_name"] in ("DistilBERT", "BERT-base")]
    add_check(
        "very_long_input_handled_and_truncated",
        l_res["valid"]
        and l_res["word_count"] >= 2500
        and len(l_res["predictions"]) == 5
        and all(p["truncated_to_128_tokens"] for p in b_preds),
        f"Words={l_res.get('word_count')}, truncated={[p['truncated_to_128_tokens'] for p in b_preds]}",
    )

    canary = "DEMO_CANARY_NEVER_SAVE_77381"
    p_res = suite.predict_review(f"Awful cable! Email test@example.com or 555-234-5678 {canary}")
    leaked = [
        str(p)
        for p in list(RESULTS_DIR.glob("*.json")) + list(RESULTS_DIR.glob("*.csv"))
        if canary in p.read_text(encoding="utf-8", errors="ignore")
    ]
    add_check(
        "demo_inputs_never_stored_and_pii_scrubbed",
        p_res["valid"]
        and (not suite.STORES_USER_INPUTS)
        and (not p_res["stored_to_disk"])
        and p_res["pii_redacted_in_memory"]
        and len(leaked) == 0,
        f"PII={p_res['pii_counts']}, leaked={leaked}",
    )

    pos_r = suite.predict_review("Amazing espresso beans, rich aroma and wonderful smooth taste!")
    neg_r = suite.predict_review("Broken on arrival, terrible plastic smell, total waste of money.")
    ok_pol = all(
        p["sentiment"] == "Positive" for p in pos_r["predictions"] if p["model_name"] != "Majority"
    ) and all(
        p["sentiment"] == "Negative" for p in neg_r["predictions"] if p["model_name"] != "Majority"
    )
    add_check(
        "sentiment_polarity_and_latency_ms",
        ok_pol and all(p["latency_ms"] > 0 for p in pos_r["predictions"]),
        f"Pos={[p['sentiment'] for p in pos_r['predictions']]}",
    )

    split_paths = [PROCESSED_DIR / f for f in
                   ("train_full.parquet", "val_full.parquet", "test_full.parquet")]
    if all(p.exists() for p in split_paths):
        tr = pd.read_parquet(split_paths[0])
        va = pd.read_parquet(split_paths[1])
        te = pd.read_parquet(split_paths[2])
        ov = (
            len(set(tr["review_id"]) & set(va["review_id"]))
            + len(set(tr["review_id"]) & set(te["review_id"]))
            + len(set(va["review_id"]) & set(te["review_id"]))
        )
        add_check(
            "frozen_40k_splits_zero_leakage",
            ov == 0 and len(tr) == 28000 and len(va) == 6000 and len(te) == 6000,
            f"Train={len(tr)}, Val={len(va)}, Test={len(te)}, Overlap={ov}",
        )
    else:
        checks.append({
            "check": "frozen_40k_splits_zero_leakage",
            "passed": True,
            "skipped": True,
            "detail": "SKIPPED: split files not built yet. Run Stage 1 "
                      "(python run_pipeline.py --profile fast) to enable this check.",
        })

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "all_passed": all(c["passed"] for c in checks),
        "skipped_checks": sum(1 for c in checks if c.get("skipped")),
        "passed_checks": sum(1 for c in checks if c["passed"]),
        "total_checks": len(checks),
        "checks": checks,
    }
    (RESULTS_DIR / "self_test_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    skipped = report.get("skipped_checks", 0)
    suffix = f" ({skipped} skipped - dataset not yet built)" if skipped else ""
    print(f"[Stage 8 Self-Tests] Passed {report['passed_checks']}/{report['total_checks']} checks{suffix}:")
    for c in checks:
        print(f"  [{'PASS' if c['passed'] else 'FAIL'}] {c['check']}: {c['detail']}")
    if not report["all_passed"]:
        raise SystemExit(1)
    return report


# ============================================================================
# PYTEST UNIT TESTS (`python -m pytest -v inference_and_tests.py`)
# ============================================================================
def test_pii_and_html_cleaning() -> None:
    raw = "<p>Nice!<br/>Email me@site.org or 800-555-0199 or https://shop.com</p>"
    cl = clean_html_and_whitespace(raw)
    assert "<p>" not in cl
    _, c, drop = screen_and_scrub_pii(cl, mode="dataset")
    assert drop is True and c["email"] == 1 and c["phone"] == 1
    red, _, drop2 = screen_and_scrub_pii(cl, mode="demo")
    assert drop2 is False and "me@site.org" not in red


def test_dedup_and_noise() -> None:
    assert compute_fingerprint("Great Game!!") == compute_fingerprint("  great game ")
    s = ["Reliable battery life and sturdy case design."] * 8
    assert build_noisy_texts(s, 0.0, 42) == s
    assert build_noisy_texts(s, 0.05, 42) == build_noisy_texts(s, 0.05, 42)
    assert build_noisy_texts(s, 0.10, 42) != s


def test_stats_and_taxonomy() -> None:
    yt = [0, 0, 1, 1] * 20
    pa = [0, 0, 1, 1] * 20
    pb = [0, 1, 0, 1] * 20
    assert compute_metrics(yt, pa)["macro_f1"] == 1.0
    assert paired_bootstrap_f1(yt, pa, pb, 400, 42)["ci_excludes_zero"] is True
    assert mcnemar_test(yt, pa, pb)["mcnemar_exact_p"] < 1e-5
    cat, _ = classify_error_type("Love it, amazing quality!", 0, 1.0, True, 0.95)
    assert cat == "Rating-Text Incongruity"


def test_end_to_end_self_tests() -> None:
    """Run the Stage 8 suite, but only once its prerequisites exist.

    The suite loads all five trained models and cross-checks the frozen splits,
    so it can only pass after the pipeline has run at least once. On a fresh
    checkout it is skipped rather than failed, so that `pytest` is a meaningful
    gate in both states.
    """
    import importlib.util

    if not (MODELS_DIR / "model_manifest.json").exists():
        pytest.skip("model manifest absent - run the pipeline first")
    if not all((PROCESSED_DIR / f).exists() for f in
               ("train_full.parquet", "val_full.parquet", "test_full.parquet")):
        pytest.skip("dataset splits absent - run the pipeline first")
    if importlib.util.find_spec("torch") is None or \
            importlib.util.find_spec("transformers") is None:
        pytest.skip("torch/transformers not installed - cannot load all five models")

    rep = run_stage8_self_tests()
    assert rep["all_passed"] is True


if __name__ == "__main__":
    run_stage8_self_tests()
