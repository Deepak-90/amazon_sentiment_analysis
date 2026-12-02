"""
robustness_and_cost.py - Stages 4 & 5:
  - Stage 4 (Objective 5): Leave-One-Category-Out (LOCO), Typo Noise (0%, 5%, 10%), Length Bands
  - Stage 5 (Objective 6): Computational Cost Profiler (Training time, single/batch latency, RAM, size)
Built for Windows 10/11 (`python robustness_and_cost.py --profile cpu`).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import random
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from config import (
    CATEGORY_LABELS,
    set_seed,
    MODELS_DIR,
    PROCESSED_DIR,
    RESULTS_DIR,
    from_rel,
    get_config,
    get_hardware_info,
    get_peak_ram_mb,
)
from data_pipeline import _subsample_stratified, count_words, load_splits
from models_and_eval import (
    compute_metrics,
    fit_majority_baseline,
    predict_transformer,
    train_single_transformer,
    tune_and_fit_tfidf,
)

QWERTY_NEIGHBORS: Dict[str, str] = {
    "a": "qwsz", "b": "vghn", "c": "xdfv", "d": "serfcx", "e": "wsdr",
    "f": "drtgvc", "g": "ftyhbv", "h": "gyujnb", "i": "ujko", "j": "huikmn",
    "k": "jiolm", "l": "kop", "m": "njk", "n": "bhjm", "o": "iklp", "p": "ol",
    "q": "wa", "r": "edft", "s": "awedxz", "t": "rfgy", "u": "yhji", "v": "cfgb",
    "w": "qase", "x": "zsdc", "y": "tghu", "z": "asx",
}


def inject_character_noise(text: str, error_rate: float, rng: random.Random) -> str:
    if error_rate <= 0.0 or not text:
        return text
    chars = list(text)
    alpha_pos = [i for i, ch in enumerate(chars) if ch.isalpha()]
    if not alpha_pos:
        return text
    n_edits = int(round(len(alpha_pos) * error_rate))
    if n_edits == 0 and rng.random() < (len(alpha_pos) * error_rate):
        n_edits = 1
    if n_edits == 0:
        return text

    chosen = sorted(rng.sample(alpha_pos, k=min(n_edits, len(alpha_pos))), reverse=True)
    for idx in chosen:
        op = rng.choice(["substitute", "swap", "delete", "duplicate"])
        ch = chars[idx]
        low = ch.lower()
        if op == "substitute" and low in QWERTY_NEIGHBORS:
            rep = rng.choice(QWERTY_NEIGHBORS[low])
            chars[idx] = rep.upper() if ch.isupper() else rep
        elif op == "swap" and idx + 1 < len(chars) and chars[idx + 1].isalpha():
            chars[idx], chars[idx + 1] = chars[idx + 1], chars[idx]
        elif op == "delete" and len(chars) > 5:
            del chars[idx]
        else:
            chars.insert(idx, ch)
    return "".join(chars)


def build_noisy_texts(texts: List[str], rate: float, seed: int = 42) -> List[str]:
    rng = random.Random(seed + int(round(rate * 10000)))
    return [inject_character_noise(t, rate, rng) for t in texts]


def run_stage4_robustness(cfg: Dict[str, Any]) -> Dict[str, Any]:
    active_dir = PROCESSED_DIR / "active"
    tr_df = pd.read_parquet(active_dir / "train.parquet")
    va_df = pd.read_parquet(active_dir / "val.parquet")
    te_df = pd.read_parquet(active_dir / "test.parquet")

    cls_res = json.loads((RESULTS_DIR / "classical_results.json").read_text(encoding="utf-8"))
    tf_res = json.loads((RESULTS_DIR / "transformer_results.json").read_text(encoding="utf-8"))
    tf_cfg = cfg["transformers"]

    y_true = te_df["label"].to_numpy()
    orig_texts = te_df["text"].tolist()

    # ------------------------------------------------------------------------
    # 4.1 Performance Stratified by Review Length Band
    # ------------------------------------------------------------------------
    print("[Stage 4.1] Evaluating Performance Across Review Length Bands ...", flush=True)
    in_dom_preds = dict(cls_res["test_predictions"])
    for m_name, rec in tf_res.items():
        in_dom_preds[m_name] = rec["primary_test_predictions"]

    wcs = te_df["text"].map(count_words).to_numpy()
    length_rows: List[Dict[str, Any]] = []
    for label, min_w, max_w in cfg["length_bands"]:
        mask = (wcs >= int(min_w)) & (wcs <= int(max_w))
        if int(mask.sum()) == 0:
            continue
        yb = y_true[mask]
        for m_name, plist in in_dom_preds.items():
            pb = np.asarray(plist, dtype=int)[mask]
            cm = compute_metrics(yb, pb)
            length_rows.append(
                {
                    "model_name": m_name,
                    "length_band": label,
                    "min_words": int(min_w),
                    "max_words": int(max_w),
                    "n_reviews": int(mask.sum()),
                    "macro_f1": cm["macro_f1"],
                    "accuracy": cm["accuracy"],
                }
            )

    # ------------------------------------------------------------------------
    # 4.2 Leave-One-Category-Out (LOCO) Across All 4 Categories
    # ------------------------------------------------------------------------
    print("[Stage 4.2] Running Leave-One-Category-Out (LOCO) across 4 categories ...", flush=True)
    dev_pool = pd.concat([tr_df, va_df], ignore_index=True)
    loco_seed = int(tf_cfg["loco_seed"])
    loco_tmp = MODELS_DIR / "_loco_tmp"
    loco_rows: List[Dict[str, Any]] = []

    for held_cat in cfg["categories"]:
        print(f"  [LOCO] Target held-out category: {held_cat} ...", flush=True)
        src_pool = dev_pool[dev_pool["category"] != held_cat].reset_index(drop=True)
        strata = src_pool["category"].astype(str) + "__" + src_pool["label"].astype(str)
        n_val_src = int(round(len(src_pool) * (0.15 / 0.85)))
        src_tr, src_va = train_test_split(
            src_pool, test_size=n_val_src, random_state=loco_seed, stratify=strata
        )
        src_tr = src_tr.reset_index(drop=True)
        src_va = src_va.reset_index(drop=True)

        t_mask = (te_df["category"] == held_cat).to_numpy()
        target_te = te_df[t_mask].reset_index(drop=True)
        y_target = target_te["label"].to_numpy()

        id_f1_map = {
            m: compute_metrics(y_target, np.asarray(p, dtype=int)[t_mask])["macro_f1"]
            for m, p in in_dom_preds.items()
        }

        loco_tmp.mkdir(parents=True, exist_ok=True)
        _, mr, _, _ = fit_majority_baseline(src_tr, src_va, target_te, loco_tmp)
        _, lr_r, _, _ = tune_and_fit_tfidf(
            "TF-IDF-LR", "lr", src_tr, src_va, target_te, cfg["classical"], loco_seed, loco_tmp
        )
        _, sv_r, _, _ = tune_and_fit_tfidf(
            "TF-IDF-LSVM", "lsvm", src_tr, src_va, target_te, cfg["classical"], loco_seed, loco_tmp
        )
        shutil.rmtree(loco_tmp, ignore_errors=True)
        gc.collect()

        for r in (mr, lr_r, sv_r):
            mn = r["model_name"]
            ood = r["test_metrics"]["macro_f1"]
            idf = id_f1_map[mn]
            loco_rows.append(
                {
                    "held_out_category": held_cat,
                    "display_category": CATEGORY_LABELS.get(held_cat, held_cat),
                    "model_name": mn,
                    "n_test_reviews": int(len(target_te)),
                    "in_domain_macro_f1": round(idf, 6),
                    "ood_loco_macro_f1": round(ood, 6),
                    "macro_f1_drop": round(ood - idf, 6),
                    "ood_accuracy": r["test_metrics"]["accuracy"],
                }
            )

        for m_name, hf_id in tf_cfg["models"].items():
            sel_lr = float(tf_res[m_name]["selected_learning_rate"])
            tf_out = train_single_transformer(
                model_name=m_name,
                hf_id=hf_id,
                train_df=src_tr,
                val_df=src_va,
                test_df=target_te,
                lr=sel_lr,
                max_epochs=int(tf_cfg.get("loco_epochs", tf_cfg["max_epochs"])),
                patience=int(tf_cfg["early_stopping_patience"]),
                max_len=int(tf_cfg["max_seq_length"]),
                batch_size=int(tf_cfg["batch_size"]),
                eval_batch_size=int(tf_cfg["eval_batch_size"]),
                weight_decay=float(tf_cfg["weight_decay"]),
                warmup_ratio=float(tf_cfg["warmup_ratio"]),
                seed=loco_seed,
                save_dir=None,
            )
            ood = tf_out["test_metrics"]["macro_f1"]
            idf = id_f1_map[m_name]
            print(
                f"    -> {m_name:10s}: In-Domain F1={idf:.4f} | Unseen OOD F1={ood:.4f} (diff={ood - idf:+.4f})",
                flush=True,
            )
            loco_rows.append(
                {
                    "held_out_category": held_cat,
                    "display_category": CATEGORY_LABELS.get(held_cat, held_cat),
                    "model_name": m_name,
                    "n_test_reviews": int(len(target_te)),
                    "in_domain_macro_f1": round(idf, 6),
                    "ood_loco_macro_f1": round(ood, 6),
                    "macro_f1_drop": round(ood - idf, 6),
                    "ood_accuracy": tf_out["test_metrics"]["accuracy"],
                }
            )

    # ------------------------------------------------------------------------
    # 4.3 Controlled Typographical Noise (0%, 5%, 10% on test texts only)
    # ------------------------------------------------------------------------
    print("[Stage 4.3] Evaluating Controlled Typographical Noise (0%, 5%, 10%) ...", flush=True)
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    noise_rows: List[Dict[str, Any]] = []
    noisy_sets = {
        rate: build_noisy_texts(orig_texts, float(rate), seed=int(cfg["master_seed"]))
        for rate in cfg["noise_rates"]
    }

    for m_name, rec in cls_res["models"].items():
        mdl = joblib.load(from_rel(rec["model_rel_path"]))
        for rate, n_texts in noisy_sets.items():
            cm = compute_metrics(y_true, mdl.predict(n_texts))
            noise_rows.append(
                {
                    "model_name": m_name,
                    "noise_rate": float(rate),
                    "noise_pct": f"{int(round(float(rate) * 100))}%",
                    "macro_f1": cm["macro_f1"],
                    "accuracy": cm["accuracy"],
                    "neg_f1": cm["negative_class_0"]["f1"],
                    "pos_f1": cm["positive_class_1"]["f1"],
                }
            )
        del mdl
    gc.collect()

    cuda_ok = torch.cuda.is_available()
    device = torch.device("cuda" if cuda_ok else "cpu")
    for m_name, rec in tf_res.items():
        ckpt = from_rel(rec["checkpoint_rel_dir"])
        tok = AutoTokenizer.from_pretrained(str(ckpt))
        mdl = AutoModelForSequenceClassification.from_pretrained(
            str(ckpt), low_cpu_mem_usage=True
        ).to(device)
        for rate, n_texts in noisy_sets.items():
            preds, _ = predict_transformer(
                mdl, tok, n_texts, int(tf_cfg["max_seq_length"]), int(tf_cfg["eval_batch_size"])
            )
            cm = compute_metrics(y_true, preds)
            noise_rows.append(
                {
                    "model_name": m_name,
                    "noise_rate": float(rate),
                    "noise_pct": f"{int(round(float(rate) * 100))}%",
                    "macro_f1": cm["macro_f1"],
                    "accuracy": cm["accuracy"],
                    "neg_f1": cm["negative_class_0"]["f1"],
                    "pos_f1": cm["positive_class_1"]["f1"],
                }
            )
        del mdl, tok
        gc.collect()
        if cuda_ok:
            torch.cuda.empty_cache()

    bundle = {
        "profile": cfg["profile_name"],
        "noise_results": noise_rows,
        "length_band_results": length_rows,
        "loco_results": loco_rows,
    }
    (RESULTS_DIR / "robustness_results.json").write_text(
        json.dumps(bundle, indent=2), encoding="utf-8"
    )
    pd.DataFrame(noise_rows).to_csv(RESULTS_DIR / "robustness_noise.csv", index=False, encoding="utf-8")
    pd.DataFrame(length_rows).to_csv(RESULTS_DIR / "robustness_length_bands.csv", index=False, encoding="utf-8")
    pd.DataFrame(loco_rows).to_csv(RESULTS_DIR / "robustness_loco.csv", index=False, encoding="utf-8")
    print("[Stage 4 Complete] Saved robustness_results.json & CSV tables.")
    return bundle


def run_stage5_costs(cfg: Dict[str, Any]) -> Dict[str, Any]:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    te_df = pd.read_parquet(PROCESSED_DIR / "active" / "test.parquet")
    cls_res = json.loads((RESULTS_DIR / "classical_results.json").read_text(encoding="utf-8"))
    tf_res = json.loads((RESULTS_DIR / "transformer_results.json").read_text(encoding="utf-8"))

    c_cfg = cfg["cost"]
    n_single = min(int(c_cfg["single_samples"]), len(te_df))
    warmup = int(c_cfg["warmup_runs"])
    bsz = int(c_cfg["batch_size"])
    n_batch = int(c_cfg["batch_total"])

    single_txts = te_df["text"].iloc[:n_single].tolist()
    raw_txts = te_df["text"].tolist()
    batch_txts = (raw_txts * ((n_batch // len(raw_txts)) + 1))[:n_batch]

    hw = get_hardware_info()
    rows: List[Dict[str, Any]] = []

    print("[Stage 5] Profiling inference latency & memory on identical hardware ...", flush=True)
    for m_name in ("Majority", "TF-IDF-LR", "TF-IDF-LSVM"):
        rec = cls_res["models"][m_name]
        mdl = joblib.load(from_rel(rec["model_rel_path"]))
        for i in range(min(warmup, len(single_txts))):
            _ = mdl.predict([single_txts[i]])
        lats = []
        for t in single_txts:
            t0 = time.perf_counter()
            _ = mdl.predict([t])
            lats.append((time.perf_counter() - t0) * 1000.0)
        tb0 = time.perf_counter()
        for s in range(0, len(batch_txts), bsz):
            _ = mdl.predict(batch_txts[s : s + bsz])
        btot = time.perf_counter() - tb0
        arr = np.asarray(lats, dtype=float)
        rows.append(
            {
                "model_name": m_name,
                "model_family": rec["model_family"],
                "test_macro_f1": rec["test_metrics"]["macro_f1"],
                "test_accuracy": rec["test_metrics"]["accuracy"],
                "train_time_seconds": rec["train_time_seconds"],
                "peak_train_ram_mb": rec["peak_ram_mb"],
                "peak_train_gpu_vram_mb": 0.0,
                "num_parameters": rec["num_parameters"],
                "model_disk_mb": rec["model_disk_mb"],
                "single_latency_mean_ms": round(float(arr.mean()), 4),
                "single_latency_median_ms": round(float(np.median(arr)), 4),
                "single_latency_p95_ms": round(float(np.percentile(arr, 95)), 4),
                "batched_ms_per_review": round((btot * 1000.0) / len(batch_txts), 4),
                "batched_throughput_reviews_per_sec": round(len(batch_txts) / max(1e-9, btot), 2),
                "inference_ram_mb": get_peak_ram_mb(),
            }
        )
        del mdl
    gc.collect()

    cuda_ok = torch.cuda.is_available()
    device = torch.device("cuda" if cuda_ok else "cpu")
    max_len = int(cfg["transformers"]["max_seq_length"])

    for m_name in ("DistilBERT", "BERT-base"):
        rec = tf_res[m_name]
        ckpt = from_rel(rec["checkpoint_rel_dir"])
        tok = AutoTokenizer.from_pretrained(str(ckpt))
        mdl = AutoModelForSequenceClassification.from_pretrained(
            str(ckpt), low_cpu_mem_usage=True
        ).to(device)
        mdl.eval()

        with torch.no_grad():
            for i in range(min(warmup, len(single_txts))):
                enc = tok([single_txts[i]], truncation=True, max_length=max_len, return_tensors="pt").to(device)
                _ = mdl(**enc)
                if cuda_ok:
                    torch.cuda.synchronize()

            lats = []
            for t in single_txts:
                t0 = time.perf_counter()
                enc = tok([t], truncation=True, max_length=max_len, return_tensors="pt").to(device)
                _ = mdl(**enc)
                if cuda_ok:
                    torch.cuda.synchronize()
                lats.append((time.perf_counter() - t0) * 1000.0)

            tb0 = time.perf_counter()
            _, _ = predict_transformer(mdl, tok, batch_txts, max_len, bsz)
            if cuda_ok:
                torch.cuda.synchronize()
            btot = time.perf_counter() - tb0

        arr = np.asarray(lats, dtype=float)
        rows.append(
            {
                "model_name": m_name,
                "model_family": rec["model_family"],
                "test_macro_f1": rec["seed_summary"]["macro_f1_mean"],
                "test_accuracy": rec["seed_summary"]["accuracy_mean"],
                "train_time_seconds": rec["train_time_seconds"],
                "peak_train_ram_mb": rec["peak_ram_mb"],
                "peak_train_gpu_vram_mb": rec["peak_gpu_vram_mb"],
                "num_parameters": rec["num_parameters"],
                "model_disk_mb": rec["model_disk_mb"],
                "single_latency_mean_ms": round(float(arr.mean()), 4),
                "single_latency_median_ms": round(float(np.median(arr)), 4),
                "single_latency_p95_ms": round(float(np.percentile(arr, 95)), 4),
                "batched_ms_per_review": round((btot * 1000.0) / len(batch_txts), 4),
                "batched_throughput_reviews_per_sec": round(len(batch_txts) / max(1e-9, btot), 2),
                "inference_ram_mb": get_peak_ram_mb(),
            }
        )
        del mdl, tok
        gc.collect()
        if cuda_ok:
            torch.cuda.empty_cache()

    best_tfidf = max(
        (r for r in rows if r["model_family"] == "TF-IDF Classical"),
        key=lambda r: r["test_macro_f1"],
    )
    bert_r = next(r for r in rows if r["model_name"] == "BERT-base")
    for r in rows:
        r["delta_f1_pts_vs_best_tfidf"] = round(
            (r["test_macro_f1"] - best_tfidf["test_macro_f1"]) * 100.0, 3
        )
        r["latency_speedup_vs_bert_base"] = round(
            bert_r["single_latency_median_ms"] / max(1e-6, r["single_latency_median_ms"]), 2
        )
        r["train_speedup_vs_bert_base"] = round(
            bert_r["train_time_seconds"] / max(1e-6, r["train_time_seconds"]), 2
        )
        print(
            f"  -> {r['model_name']:12s}: F1={r['test_macro_f1']:.4f} | "
            f"Train={r['train_time_seconds']:.2f}s | "
            f"1-Rev Median={r['single_latency_median_ms']:.2f}ms | "
            f"Disk={r['model_disk_mb']:.2f}MB",
            flush=True,
        )

    report = {"hardware": hw, "best_tfidf_reference": best_tfidf["model_name"], "models": rows}
    (RESULTS_DIR / "cost_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "cost_comparison.csv", index=False, encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", default="cpu")
    args = parser.parse_args()
    c = get_config(args.profile)
    run_stage4_robustness(c)
    run_stage5_costs(c)

def run_stage4b_learning_curve(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Sweep classical training-set sizes to produce the learning curve.

    Reuses the hyperparameters selected on the validation split by Stage 2, so
    the curve reflects the tuned model rather than a fresh default. The test set
    is held fixed at the full 6,000-review partition, which keeps every point on
    the curve measured against identical reviews.
    """
    import time as _time

    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import LinearSVC
    from sklearn.metrics import accuracy_score, f1_score

    seed = int(cfg["master_seed"])
    set_seed(seed)
    _, _, te_df = load_splits(cfg, force_full=True)

    # recover the tuned classical configurations from the stage-2 artefacts
    stage2_path = RESULTS_DIR / "classical_results.json"
    if stage2_path.exists():
        saved = json.loads(stage2_path.read_text())
        best = {m: saved["models"][m].get("best_hyperparameters", {})
                for m in ("TF-IDF-LR", "TF-IDF-LSVM") if m in saved.get("models", {})}
    else:
        best = {}

    tr_full, _, _ = load_splits(cfg, force_full=True)
    sizes = [n for n in (500, 1000, 2000, 4000, 8000, 16000) if n < len(tr_full)]
    sizes.append(len(tr_full))

    print(f"[Stage 4b] Learning curve over {len(sizes)} training-set sizes "
          f"(test n={len(te_df):,}) ...", flush=True)

    rows: List[Dict[str, Any]] = []
    for n in sizes:
        sub = _subsample_stratified(tr_full, n, seed) if n < len(tr_full) else tr_full
        for name, hp in best.items():
            t0 = _time.perf_counter()
            vec = TfidfVectorizer(
                ngram_range=tuple(hp.get("ngram_range", (1, 2))),
                max_features=int(hp.get("max_features", 25000)),
                min_df=hp.get("min_df", 2),
                sublinear_tf=hp.get("sublinear_tf", True),
            )
            x_tr = vec.fit_transform(sub["text"])
            x_te = vec.transform(te_df["text"])
            if name.endswith("LR"):
                clf = LogisticRegression(C=float(hp.get("C", 1.0)), max_iter=2000,
                                         solver="liblinear", random_state=seed)
            else:
                clf = LinearSVC(C=float(hp.get("C", 1.0)), max_iter=5000,
                                random_state=seed)
            clf.fit(x_tr, sub["label"].to_numpy())
            pred = clf.predict(x_te)
            rows.append({
                "model": name,
                "n_train": int(len(sub)),
                "macro_f1": round(float(f1_score(te_df["label"], pred, average="macro")), 6),
                "accuracy": round(float(accuracy_score(te_df["label"], pred)), 6),
                "fit_seconds": round(_time.perf_counter() - t0, 3),
                "vocab": int(len(vec.vocabulary_)),
            })
            print(f"  -> {name:<12} n={len(sub):>6,}  "
                  f"F1={rows[-1]['macro_f1']:.4f}", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(RESULTS_DIR / "learning_curve_classical.csv", index=False)
    (RESULTS_DIR / "learning_curve_results.json").write_text(
        json.dumps({"n_test": int(len(te_df)), "sizes": sizes,
                    "rows": rows}, indent=2)
    )
    return {"n_rows": len(rows), "sizes": sizes}
