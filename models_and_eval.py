"""
models_and_eval.py - Stages 2 & 3:
  - Stage 2: Majority Baseline, TF-IDF + Logistic Regression, TF-IDF + Linear SVM
  - Stage 3: Fine-tuned DistilBERT & BERT-base (LR search + early stopping + 3 seeds)
Built for Windows 10/11 (`python models_and_eval.py --profile cpu`).
"""
from __future__ import annotations

import argparse
import gc
import itertools
import json
import math
import os
import shutil
import subprocess
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
import psutil
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from config import (
    MODELS_DIR,
    PROCESSED_DIR,
    RESULTS_DIR,
    from_rel,
    get_config,
    get_peak_ram_mb,
    set_seed,
    to_rel,
)
from data_pipeline import load_splits


# ============================================================================
# EVALUATION METRICS (Objective 4)
# ============================================================================
def compute_metrics(y_true: Sequence[int], y_pred: Sequence[int]) -> Dict[str, Any]:
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    acc = float(accuracy_score(yt, yp))
    macro_f1 = float(f1_score(yt, yp, average="macro", zero_division=0))
    prec, rec, f1s, sup = precision_recall_fscore_support(
        yt, yp, labels=[0, 1], zero_division=0
    )
    cm = confusion_matrix(yt, yp, labels=[0, 1])
    return {
        "n_samples": int(len(yt)),
        "macro_f1": round(macro_f1, 6),
        "accuracy": round(acc, 6),
        "negative_class_0": {
            "precision": round(float(prec[0]), 6),
            "recall": round(float(rec[0]), 6),
            "f1": round(float(f1s[0]), 6),
            "support": int(sup[0]),
        },
        "positive_class_1": {
            "precision": round(float(prec[1]), 6),
            "recall": round(float(rec[1]), 6),
            "f1": round(float(f1s[1]), 6),
            "support": int(sup[1]),
        },
        "confusion_matrix": {
            "labels": ["Negative (0)", "Positive (1)"],
            "matrix": cm.tolist(),
            "tn": int(cm[0, 0]),
            "fp": int(cm[0, 1]),
            "fn": int(cm[1, 0]),
            "tp": int(cm[1, 1]),
        },
    }


def aggregate_seeds(seed_runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    ddof = 1 if len(seed_runs) > 1 else 0
    f1s = [float(r["test_metrics"]["macro_f1"]) for r in seed_runs]
    accs = [float(r["test_metrics"]["accuracy"]) for r in seed_runs]
    times = [float(r["train_time_seconds"]) for r in seed_runs]
    rams = [float(r["peak_ram_mb"]) for r in seed_runs]

    out: Dict[str, Any] = {
        "n_seeds": len(seed_runs),
        "macro_f1_mean": round(float(np.mean(f1s)), 6),
        "macro_f1_std": round(float(np.std(f1s, ddof=ddof)), 6),
        "accuracy_mean": round(float(np.mean(accs)), 6),
        "accuracy_std": round(float(np.std(accs, ddof=ddof)), 6),
        "train_time_seconds_mean": round(float(np.mean(times)), 3),
        "train_time_seconds_std": round(float(np.std(times, ddof=ddof)), 3),
        "peak_ram_mb_max": round(float(np.max(rams)), 2),
        "per_seed": seed_runs,
    }
    for cls_k in ("negative_class_0", "positive_class_1"):
        out[cls_k] = {}
        for m_k in ("precision", "recall", "f1"):
            vals = [float(r["test_metrics"][cls_k][m_k]) for r in seed_runs]
            out[cls_k][f"{m_k}_mean"] = round(float(np.mean(vals)), 6)
            out[cls_k][f"{m_k}_std"] = round(float(np.std(vals, ddof=ddof)), 6)
    return out


# ============================================================================
# CLASSICAL MODELS (Objective 3)
# ============================================================================
def classical_probabilities(model: Any, texts: List[str]) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(texts), dtype=float)
    margins = np.asarray(model.decision_function(texts), dtype=float)
    pos = 1.0 / (1.0 + np.exp(-np.clip(margins, -30.0, 30.0)))
    return np.column_stack([1.0 - pos, pos])


def fit_majority_baseline(
    train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame, save_dir: Path
) -> Tuple[Any, Dict[str, Any], np.ndarray, np.ndarray]:
    save_dir.mkdir(parents=True, exist_ok=True)
    tracemalloc.start()
    t0 = time.perf_counter()
    model = DummyClassifier(strategy="most_frequent")
    model.fit(train_df["text"].tolist(), train_df["label"].to_numpy())
    train_s = time.perf_counter() - t0
    _, peak_tr = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    m_path = save_dir / "majority_baseline.joblib"
    joblib.dump(model, m_path, compress=3)
    disk_mb = m_path.stat().st_size / (1024 * 1024)

    val_p = model.predict(val_df["text"].tolist())
    test_p = model.predict(test_df["text"].tolist())
    test_pr = classical_probabilities(model, test_df["text"].tolist())[:, 1]

    rec = {
        "model_name": "Majority",
        "model_family": "Baseline",
        "best_hyperparameters": {"strategy": "most_frequent"},
        "train_time_seconds": round(train_s, 4),
        "tuning_wall_time_seconds": round(train_s, 4),
        "peak_ram_mb": get_peak_ram_mb(peak_tr / (1024 * 1024)),
        "num_parameters": 1,
        "vocab_size": 0,
        "model_disk_mb": round(disk_mb, 4),
        "model_rel_path": to_rel(m_path),
        "val_metrics": compute_metrics(val_df["label"], val_p),
        "test_metrics": compute_metrics(test_df["label"], test_p),
    }
    return model, rec, test_p, test_pr


def tune_and_fit_tfidf(
    model_name: str,
    clf_kind: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cls_cfg: Dict[str, Any],
    seed: int,
    save_dir: Path,
) -> Tuple[Pipeline, Dict[str, Any], np.ndarray, np.ndarray]:
    save_dir.mkdir(parents=True, exist_ok=True)
    x_tr, y_tr = train_df["text"].tolist(), train_df["label"].to_numpy()
    x_va, y_va = val_df["text"].tolist(), val_df["label"].to_numpy()
    x_te, y_te = test_df["text"].tolist(), test_df["label"].to_numpy()

    best_f1 = -1.0
    best_params: Dict[str, Any] = {}
    grid_log: List[Dict[str, Any]] = []
    t_tune0 = time.perf_counter()

    for ngr, max_f in itertools.product(cls_cfg["ngram_ranges"], cls_cfg["max_features_list"]):
        vec = TfidfVectorizer(
            ngram_range=tuple(ngr),
            max_features=int(max_f),
            min_df=int(cls_cfg["min_df"]),
            sublinear_tf=True,
            strip_accents="unicode",
            lowercase=True,
        )
        X_tr = vec.fit_transform(x_tr)
        X_va = vec.transform(x_va)
        for C in cls_cfg["C_grid"]:
            clf = (
                LogisticRegression(C=float(C), max_iter=1000, solver="lbfgs", random_state=seed)
                if clf_kind == "lr"
                else LinearSVC(C=float(C), dual="auto", max_iter=3000, random_state=seed)
            )
            clf.fit(X_tr, y_tr)
            vm = compute_metrics(y_va, clf.predict(X_va))
            trial = {
                "ngram_range": list(ngr),
                "max_features": int(max_f),
                "C": float(C),
                "val_macro_f1": vm["macro_f1"],
            }
            grid_log.append(trial)
            if vm["macro_f1"] > best_f1:
                best_f1 = vm["macro_f1"]
                best_params = dict(trial)

    tune_wall = time.perf_counter() - t_tune0

    tracemalloc.start()
    t0 = time.perf_counter()
    final_clf = (
        LogisticRegression(
            C=best_params["C"], max_iter=1000, solver="lbfgs", random_state=seed
        )
        if clf_kind == "lr"
        else LinearSVC(C=best_params["C"], dual="auto", max_iter=3000, random_state=seed)
    )
    pipe = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=tuple(best_params["ngram_range"]),
                    max_features=best_params["max_features"],
                    min_df=int(cls_cfg["min_df"]),
                    sublinear_tf=True,
                    strip_accents="unicode",
                    lowercase=True,
                ),
            ),
            ("clf", final_clf),
        ]
    )
    pipe.fit(x_tr, y_tr)
    train_s = time.perf_counter() - t0
    _, peak_tr = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    slug = model_name.lower().replace("-", "_")
    m_path = save_dir / f"{slug}.joblib"
    joblib.dump(pipe, m_path, compress=3)
    disk_mb = m_path.stat().st_size / (1024 * 1024)

    val_p = pipe.predict(x_va)
    test_p = pipe.predict(x_te)
    test_pr = classical_probabilities(pipe, x_te)[:, 1]
    clf_step = pipe.named_steps["clf"]
    n_params = int(clf_step.coef_.size + clf_step.intercept_.size)

    rec = {
        "model_name": model_name,
        "model_family": "TF-IDF Classical",
        "best_hyperparameters": {
            "ngram_range": best_params["ngram_range"],
            "max_features": best_params["max_features"],
            "min_df": int(cls_cfg["min_df"]),
            "C": best_params["C"],
        },
        "tuning_grid_log": grid_log,
        "train_time_seconds": round(train_s, 4),
        "tuning_wall_time_seconds": round(tune_wall, 4),
        "peak_ram_mb": get_peak_ram_mb(peak_tr / (1024 * 1024)),
        "num_parameters": n_params,
        "vocab_size": len(pipe.named_steps["tfidf"].vocabulary_),
        "model_disk_mb": round(disk_mb, 4),
        "model_rel_path": to_rel(m_path),
        "val_metrics": compute_metrics(y_va, val_p),
        "test_metrics": compute_metrics(y_te, test_p),
    }
    return pipe, rec, test_p, test_pr


def run_stage2_classical(cfg: Dict[str, Any]) -> Dict[str, Any]:
    seed = int(cfg["master_seed"])
    set_seed(seed)
    tr_df, va_df, te_df = load_splits(cfg)

    active_dir = PROCESSED_DIR / "active"
    active_dir.mkdir(parents=True, exist_ok=True)
    tr_df.to_parquet(active_dir / "train.parquet", index=False)
    va_df.to_parquet(active_dir / "val.parquet", index=False)
    te_df.to_parquet(active_dir / "test.parquet", index=False)

    print(
        f"[Stage 2] Training Majority, TF-IDF-LR, and TF-IDF-LSVM "
        f"(Train={len(tr_df):,}, Val={len(va_df):,}, Test={len(te_df):,}) ...",
        flush=True,
    )
    _, maj_r, maj_p, maj_pr = fit_majority_baseline(tr_df, va_df, te_df, MODELS_DIR)
    _, lr_r, lr_p, lr_pr = tune_and_fit_tfidf(
        "TF-IDF-LR", "lr", tr_df, va_df, te_df, cfg["classical"], seed, MODELS_DIR
    )
    _, svm_r, svm_p, svm_pr = tune_and_fit_tfidf(
        "TF-IDF-LSVM", "lsvm", tr_df, va_df, te_df, cfg["classical"], seed, MODELS_DIR
    )

    out = {
        "n_train": int(len(tr_df)),
        "n_val": int(len(va_df)),
        "n_test": int(len(te_df)),
        "models": {"Majority": maj_r, "TF-IDF-LR": lr_r, "TF-IDF-LSVM": svm_r},
        "test_predictions": {
            "Majority": maj_p.tolist(),
            "TF-IDF-LR": lr_p.tolist(),
            "TF-IDF-LSVM": svm_p.tolist(),
        },
        "test_probabilities": {
            "Majority": [round(float(x), 6) for x in maj_pr],
            "TF-IDF-LR": [round(float(x), 6) for x in lr_pr],
            "TF-IDF-LSVM": [round(float(x), 6) for x in svm_pr],
        },
    }
    (RESULTS_DIR / "classical_results.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )
    for m, rec in out["models"].items():
        print(
            f"  -> {m:12s}: Val F1={rec['val_metrics']['macro_f1']:.4f} | "
            f"Test F1={rec['test_metrics']['macro_f1']:.4f} | "
            f"Acc={rec['test_metrics']['accuracy']:.4f} | Train={rec['train_time_seconds']:.3f}s",
            flush=True,
        )

    # Also compute full 40,000-review classical results for reference
    full_path = RESULTS_DIR / "full_40k_classical_results.json"
    if cfg.get("benchmark_subsample_total") and not full_path.exists():
        f_tr, f_va, f_te = load_splits(cfg, force_full=True)
        print(
            f"[Stage 2 Bonus] Evaluating Classical Baselines on FULL 40,000-review split "
            f"(Train={len(f_tr):,}, Val={len(f_va):,}, Test={len(f_te):,}) ...",
            flush=True,
        )
        f_dir = MODELS_DIR / "full_40k"
        _, fm, fmp, fmpr = fit_majority_baseline(f_tr, f_va, f_te, f_dir)
        _, fl, flp, flpr = tune_and_fit_tfidf(
            "TF-IDF-LR", "lr", f_tr, f_va, f_te, cfg["classical"], seed, f_dir
        )
        _, fs, fsp, fspr = tune_and_fit_tfidf(
            "TF-IDF-LSVM", "lsvm", f_tr, f_va, f_te, cfg["classical"], seed, f_dir
        )
        full_out = {
            "n_train": int(len(f_tr)),
            "n_val": int(len(f_va)),
            "n_test": int(len(f_te)),
            "models": {"Majority": fm, "TF-IDF-LR": fl, "TF-IDF-LSVM": fs},
            "test_predictions": {
                "Majority": fmp.tolist(),
                "TF-IDF-LR": flp.tolist(),
                "TF-IDF-LSVM": fsp.tolist(),
            },
        }
        full_path.write_text(json.dumps(full_out, indent=2), encoding="utf-8")
        for m, rec in full_out["models"].items():
            print(
                f"  -> [Full 40k] {m:12s}: Test F1={rec['test_metrics']['macro_f1']:.4f} | "
                f"Acc={rec['test_metrics']['accuracy']:.4f} | Train={rec['train_time_seconds']:.2f}s",
                flush=True,
            )

    _write_manifest(cfg, classical_models=out["models"], transformer_models=None)
    return out


# ============================================================================
# TRANSFORMER MODELS (Objective 3 & 4: DistilBERT & BERT-base)
# ============================================================================
def _length_bucket_batches(
    seqs: List[List[int]], batch_size: int, seed: int, shuffle: bool = True
) -> List[List[int]]:
    n = len(seqs)
    idx = np.arange(n)
    if not shuffle:
        order = sorted(idx.tolist(), key=lambda i: len(seqs[i]))
        return [order[i : i + batch_size] for i in range(0, n, batch_size)]

    rng = np.random.default_rng(seed)
    rng.shuffle(idx)
    pool = batch_size * 8
    batches: List[List[int]] = []
    for s in range(0, n, pool):
        chunk = idx[s : s + pool].tolist()
        chunk.sort(key=lambda i: len(seqs[i]))
        sub_b = [chunk[j : j + batch_size] for j in range(0, len(chunk), batch_size)]
        rng.shuffle(sub_b)
        batches.extend(sub_b)
    return batches


def _collate(
    b_idx: List[int],
    seqs: List[List[int]],
    labels: Optional[np.ndarray],
    pad_id: int,
    device: Any,
    torch_mod: Any,
) -> Dict[str, Any]:
    max_l = max(len(seqs[i]) for i in b_idx)
    bsz = len(b_idx)
    ids = torch_mod.full((bsz, max_l), pad_id, dtype=torch_mod.long)
    mask = torch_mod.zeros((bsz, max_l), dtype=torch_mod.long)
    for r, i in enumerate(b_idx):
        s = seqs[i]
        ids[r, : len(s)] = torch_mod.tensor(s, dtype=torch_mod.long)
        mask[r, : len(s)] = 1
    out = {"input_ids": ids.to(device), "attention_mask": mask.to(device)}
    if labels is not None:
        out["labels"] = torch_mod.tensor(labels[b_idx], dtype=torch_mod.long, device=device)
    return out


def predict_transformer(
    model: Any,
    tokenizer: Any,
    texts: List[str],
    max_seq_length: int = 128,
    batch_size: int = 32,
) -> Tuple[np.ndarray, np.ndarray]:
    import torch

    if not texts:
        return np.array([], dtype=int), np.array([], dtype=float)

    device = next(model.parameters()).device
    model.eval()
    enc = tokenizer(
        texts, truncation=True, max_length=max_seq_length, padding=False, return_attention_mask=False
    )["input_ids"]
    batches = _length_bucket_batches(enc, batch_size=batch_size, seed=0, shuffle=False)
    probs_pos = np.zeros(len(texts), dtype=np.float64)
    preds = np.zeros(len(texts), dtype=np.int64)
    use_amp = device.type == "cuda"

    with torch.no_grad():
        for b_idx in batches:
            batch = _collate(b_idx, enc, None, tokenizer.pad_token_id or 0, device, torch)
            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits = model(**batch).logits
            else:
                logits = model(**batch).logits
            p = torch.softmax(logits.float().cpu(), dim=-1).numpy()
            pr = np.argmax(p, axis=-1)
            for li, oi in enumerate(b_idx):
                probs_pos[oi] = float(p[li, 1])
                preds[oi] = int(pr[li])
    return preds, probs_pos


def _train_single_transformer_impl(
    model_name: str,
    hf_id: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: Optional[pd.DataFrame],
    lr: float,
    max_epochs: int,
    patience: int,
    max_len: int,
    batch_size: int,
    eval_batch_size: int,
    weight_decay: float,
    warmup_ratio: float,
    seed: int,
    save_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    import torch
    from transformers import (
        Adafactor,
        AutoModelForSequenceClassification,
        AutoTokenizer,
        get_linear_schedule_with_warmup,
    )

    set_seed(seed)
    cuda_ok = torch.cuda.is_available()
    total_ram_gb = psutil.virtual_memory().total / (1024**3)
    low_ram_host = (not cuda_ok) and (total_ram_gb < 3.5)

    if not cuda_ok:
        phys = psutil.cpu_count(logical=False) or 0
        logi = os.cpu_count() or 4
        n_threads = phys if phys >= 2 else max(2, logi)
        torch.set_num_threads(min(12, n_threads))

    device = torch.device("cuda" if cuda_ok else "cpu")
    print(
        f"    [{model_name} | seed={seed} | lr={lr:.1e}] Loading pretrained weights ({hf_id}) on {device.type.upper()} ...",
        flush=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(hf_id)
    model = AutoModelForSequenceClassification.from_pretrained(
        hf_id, num_labels=2, low_cpu_mem_usage=True
    )

    if low_ram_host:
        micro_bs = min(2, batch_size)
        eval_bs = min(8, eval_batch_size)
        base_enc = getattr(model, "bert", None) or getattr(model, "distilbert", None)
        if base_enc is not None and hasattr(base_enc, "embeddings"):
            for p in base_enc.embeddings.parameters():
                p.requires_grad = False
        try:
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()
            if hasattr(model, "gradient_checkpointing_enable"):
                model.gradient_checkpointing_enable()
        except ValueError:
            pass
    else:
        micro_bs = batch_size
        eval_bs = eval_batch_size

    model.to(device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    if cuda_ok:
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    train_enc = tokenizer(
        train_df["text"].tolist(),
        truncation=True,
        max_length=max_len,
        padding=False,
        return_attention_mask=False,
    )["input_ids"]
    y_train = train_df["label"].to_numpy(dtype=np.int64)

    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
    param_groups = [
        {
            "params": [
                p for n, p in model.named_parameters() if p.requires_grad and not any(nd in n for nd in no_decay)
            ],
            "weight_decay": weight_decay,
        },
        {
            "params": [
                p for n, p in model.named_parameters() if p.requires_grad and any(nd in n for nd in no_decay)
            ],
            "weight_decay": 0.0,
        },
    ]
    optimizer = (
        Adafactor(param_groups, lr=lr, scale_parameter=False, relative_step=False, warmup_init=False)
        if low_ram_host
        else torch.optim.AdamW(param_groups, lr=lr)
    )

    steps_per_ep = math.ceil(len(train_enc) / batch_size)
    total_steps = max(1, steps_per_ep * max_epochs)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(round(total_steps * warmup_ratio)), total_steps
    )
    scaler = torch.amp.GradScaler("cuda") if cuda_ok else None

    best_val_f1 = -1.0
    best_epoch = 0
    no_imp = 0
    best_cpu_state: Optional[Dict[str, Any]] = None
    history: List[Dict[str, Any]] = []
    tracked_rss = 0.0

    for ep in range(1, max_epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        batches = _length_bucket_batches(train_enc, batch_size, seed + ep * 17, shuffle=True)
        ep_loss = 0.0
        log_every = max(1, len(batches) // 3)
        for bi, b_idx in enumerate(batches, start=1):
            optimizer.zero_grad(set_to_none=(not low_ram_host))
            chunks = [b_idx[k : k + micro_bs] for k in range(0, len(b_idx), micro_bs)]
            step_loss = 0.0
            for sub in chunks:
                w = len(sub) / float(len(b_idx))
                batch = _collate(sub, train_enc, y_train, tokenizer.pad_token_id or 0, device, torch)
                if cuda_ok and scaler is not None:
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        loss = model(**batch).loss * w
                    scaler.scale(loss).backward()
                else:
                    loss = model(**batch).loss * w
                    loss.backward()
                step_loss += float(loss.detach().cpu().item())

            if cuda_ok and scaler is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, foreach=(False if low_ram_host else None)
                )
                optimizer.step()
            scheduler.step()
            ep_loss += step_loss

            if bi == 1 or bi % log_every == 0 or bi == len(batches):
                print(
                    f"    [{model_name} | seed={seed} | ep {ep}/{max_epochs} | "
                    f"batch {bi}/{len(batches)}] loss={ep_loss / bi:.4f} ({time.perf_counter() - t_ep:.1f}s)",
                    flush=True,
                )

        tracked_rss = max(tracked_rss, psutil.Process().memory_info().rss / (1024 * 1024))
        val_p, _ = predict_transformer(model, tokenizer, val_df["text"].tolist(), max_len, eval_bs)
        vm = compute_metrics(val_df["label"], val_p)
        vf1 = float(vm["macro_f1"])
        history.append(
            {
                "epoch": ep,
                "train_loss": round(ep_loss / max(1, len(batches)), 5),
                "val_macro_f1": vf1,
                "val_accuracy": vm["accuracy"],
                "epoch_seconds": round(time.perf_counter() - t_ep, 2),
            }
        )

        if vf1 > best_val_f1 + 1e-6:
            best_val_f1 = vf1
            best_epoch = ep
            no_imp = 0
            if ep < max_epochs and not low_ram_host:
                best_cpu_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            no_imp += 1
            if no_imp > patience:
                break

    train_s = time.perf_counter() - t0
    optimizer.zero_grad(set_to_none=True)
    del optimizer, scheduler
    gc.collect()

    if best_cpu_state is not None and best_epoch < len(history):
        model.load_state_dict({k: v.to(device) for k, v in best_cpu_state.items()})
    del best_cpu_state

    peak_ram = get_peak_ram_mb(tracked_rss)
    peak_vram = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2) if cuda_ok else 0.0

    val_p, _ = predict_transformer(model, tokenizer, val_df["text"].tolist(), max_len, eval_bs)
    val_metrics = compute_metrics(val_df["label"], val_p)

    test_metrics, test_preds, test_probs = None, None, None
    if test_df is not None:
        tp, tpr = predict_transformer(model, tokenizer, test_df["text"].tolist(), max_len, eval_bs)
        test_metrics = compute_metrics(test_df["label"], tp)
        test_preds = tp.tolist()
        test_probs = [round(float(x), 6) for x in tpr]

    disk_mb = round((total_params * 4) / (1024 * 1024) + 0.9, 2)
    rel_ckpt = None
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(save_dir)
        tokenizer.save_pretrained(save_dir)
        disk_mb = round(
            sum(f.stat().st_size for f in save_dir.rglob("*") if f.is_file()) / (1024 * 1024), 2
        )
        rel_ckpt = to_rel(save_dir)

    del model, tokenizer
    gc.collect()
    if cuda_ok:
        torch.cuda.empty_cache()

    return {
        "model_name": model_name,
        "hf_model_id": hf_id,
        "seed": seed,
        "learning_rate": lr,
        "best_epoch": best_epoch,
        "epoch_history": history,
        "train_time_seconds": round(train_s, 3),
        "peak_ram_mb": peak_ram,
        "peak_gpu_vram_mb": peak_vram,
        "num_parameters": int(total_params),
        "trainable_parameters": int(trainable_params),
        "model_disk_mb": disk_mb,
        "checkpoint_rel_dir": rel_ckpt,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "test_predictions": test_preds,
        "test_probabilities": test_probs,
    }


def train_single_transformer(
    model_name: str,
    hf_id: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: Optional[pd.DataFrame],
    lr: float,
    max_epochs: int,
    patience: int,
    max_len: int,
    batch_size: int,
    eval_batch_size: int,
    weight_decay: float,
    warmup_ratio: float,
    seed: int,
    save_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Execute each Transformer run in a clean Python worker process using sys.executable
    so Windows/CPU memory is 100% released back to the OS after every seed or fold.
    """
    work_dir = MODELS_DIR / "_worker_io"
    shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    try:
        tr_p = work_dir / "train.parquet"
        va_p = work_dir / "val.parquet"
        te_p = work_dir / "test.parquet"
        res_p = work_dir / "result.json"
        job_p = work_dir / "job.json"

        train_df.to_parquet(tr_p, index=False)
        val_df.to_parquet(va_p, index=False)
        if test_df is not None:
            test_df.to_parquet(te_p, index=False)

        job_spec = {
            "model_name": model_name,
            "hf_id": hf_id,
            "train_parquet": str(tr_p),
            "val_parquet": str(va_p),
            "test_parquet": str(te_p) if test_df is not None else None,
            "result_json": str(res_p),
            "lr": float(lr),
            "max_epochs": int(max_epochs),
            "patience": int(patience),
            "max_len": int(max_len),
            "batch_size": int(batch_size),
            "eval_batch_size": int(eval_batch_size),
            "weight_decay": float(weight_decay),
            "warmup_ratio": float(warmup_ratio),
            "seed": int(seed),
            "save_dir": str(save_dir) if save_dir is not None else None,
        }
        job_p.write_text(json.dumps(job_spec), encoding="utf-8")

        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        proc = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--worker-job", str(job_p)],
            cwd=str(Path(__file__).resolve().parent),
            env=env,
        )
        if proc.returncode != 0 or not res_p.exists():
            raise RuntimeError(
                f"Transformer worker failed for {model_name} (seed={seed}, code={proc.returncode})."
            )
        return json.loads(res_p.read_text(encoding="utf-8"))
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def run_stage3_transformers(cfg: Dict[str, Any], force: bool = False) -> Dict[str, Any]:
    active_dir = PROCESSED_DIR / "active"
    if not (active_dir / "train.parquet").exists():
        run_stage2_classical(cfg)

    tr_df = pd.read_parquet(active_dir / "train.parquet")
    va_df = pd.read_parquet(active_dir / "val.parquet")
    te_df = pd.read_parquet(active_dir / "test.parquet")

    tf_cfg = cfg["transformers"]
    out_path = RESULTS_DIR / "transformer_results.json"
    results: Dict[str, Any] = {}
    if out_path.exists() and not force:
        results = json.loads(out_path.read_text(encoding="utf-8"))

    for m_name, hf_id in tf_cfg["models"].items():
        slug = m_name.lower().replace("-", "_")
        ckpt_dir = MODELS_DIR / "transformers" / slug
        if (
            not force
            and m_name in results
            and (ckpt_dir / "config.json").exists()
        ):
            print(f"[Stage 3] Verified existing checkpoint for {m_name} at {to_rel(ckpt_dir)}")
            continue

        print(f"\n[Stage 3] {m_name} ({hf_id}) - Validation LR search over {tf_cfg['lr_grid']} ...", flush=True)
        t_tune0 = time.perf_counter()
        best_lr = float(tf_cfg["lr_grid"][0])
        best_lr_f1 = -1.0
        lr_trials: List[Dict[str, Any]] = []

        for lr in tf_cfg["lr_grid"]:
            tr_res = train_single_transformer(
                model_name=m_name,
                hf_id=hf_id,
                train_df=tr_df,
                val_df=va_df,
                test_df=None,
                lr=float(lr),
                max_epochs=int(tf_cfg["lr_search_epochs"]),
                patience=int(tf_cfg["early_stopping_patience"]),
                max_len=int(tf_cfg["max_seq_length"]),
                batch_size=int(tf_cfg["batch_size"]),
                eval_batch_size=int(tf_cfg["eval_batch_size"]),
                weight_decay=float(tf_cfg["weight_decay"]),
                warmup_ratio=float(tf_cfg["warmup_ratio"]),
                seed=int(tf_cfg["seeds"][0]),
                save_dir=None,
            )
            vf1 = float(tr_res["val_metrics"]["macro_f1"])
            print(f"  [LR={lr:.1e}] Val Macro F1={vf1:.4f} ({tr_res['train_time_seconds']:.1f}s)", flush=True)
            lr_trials.append({"learning_rate": float(lr), "val_macro_f1": vf1})
            if vf1 > best_lr_f1:
                best_lr_f1 = vf1
                best_lr = float(lr)

        tune_wall = round(time.perf_counter() - t_tune0, 3)
        print(f"  -> Selected LR={best_lr:.1e} for {m_name}. Training 3 random seeds {tf_cfg['seeds']} ...", flush=True)

        seed_runs: List[Dict[str, Any]] = []
        best_seed_vf1 = -1.0
        best_disk_mb = 0.0

        for idx, sd in enumerate(tf_cfg["seeds"]):
            cand_dir = ckpt_dir if idx == 0 else (MODELS_DIR / "transformers" / f"_tmp_{slug}")
            if cand_dir.exists():
                shutil.rmtree(cand_dir, ignore_errors=True)

            sr = train_single_transformer(
                model_name=m_name,
                hf_id=hf_id,
                train_df=tr_df,
                val_df=va_df,
                test_df=te_df,
                lr=best_lr,
                max_epochs=int(tf_cfg["max_epochs"]),
                patience=int(tf_cfg["early_stopping_patience"]),
                max_len=int(tf_cfg["max_seq_length"]),
                batch_size=int(tf_cfg["batch_size"]),
                eval_batch_size=int(tf_cfg["eval_batch_size"]),
                weight_decay=float(tf_cfg["weight_decay"]),
                warmup_ratio=float(tf_cfg["warmup_ratio"]),
                seed=int(sd),
                save_dir=cand_dir,
            )
            vf1 = float(sr["val_metrics"]["macro_f1"])
            tf1 = float(sr["test_metrics"]["macro_f1"])
            print(
                f"  -> Seed {sd}: Val F1={vf1:.4f} | Test F1={tf1:.4f} | "
                f"Time={sr['train_time_seconds']:.1f}s | RAM={sr['peak_ram_mb']:.0f}MB",
                flush=True,
            )
            if idx == 0:
                best_seed_vf1 = vf1
                best_disk_mb = sr["model_disk_mb"]
            else:
                if vf1 > best_seed_vf1:
                    best_seed_vf1 = vf1
                    best_disk_mb = sr["model_disk_mb"]
                    shutil.rmtree(ckpt_dir, ignore_errors=True)
                    shutil.copytree(cand_dir, ckpt_dir, dirs_exist_ok=True)
                shutil.rmtree(cand_dir, ignore_errors=True)

            sr["checkpoint_rel_dir"] = to_rel(ckpt_dir)
            seed_runs.append(sr)

        agg = aggregate_seeds(seed_runs)
        prim = seed_runs[0]
        results[m_name] = {
            "model_name": m_name,
            "model_family": "Transformer (BERT-based)",
            "hf_model_id": hf_id,
            "selected_learning_rate": best_lr,
            "lr_tuning_trials": lr_trials,
            "tuning_wall_time_seconds": tune_wall,
            "checkpoint_rel_dir": to_rel(ckpt_dir),
            "num_parameters": prim["num_parameters"],
            "trainable_parameters": prim["trainable_parameters"],
            "model_disk_mb": best_disk_mb,
            "train_time_seconds": agg["train_time_seconds_mean"],
            "train_time_seconds_std": agg["train_time_seconds_std"],
            "peak_ram_mb": agg["peak_ram_mb_max"],
            "peak_gpu_vram_mb": max(float(r["peak_gpu_vram_mb"]) for r in seed_runs),
            "val_metrics": prim["val_metrics"],
            "test_metrics": prim["test_metrics"],
            "seed_summary": agg,
            "primary_test_predictions": prim["test_predictions"],
            "primary_test_probabilities": prim["test_probabilities"],
        }
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    cls_res = json.loads((RESULTS_DIR / "classical_results.json").read_text(encoding="utf-8"))
    _write_manifest(cfg, classical_models=cls_res["models"], transformer_models=results)
    return results


def _write_manifest(
    cfg: Dict[str, Any],
    classical_models: Dict[str, Any],
    transformer_models: Optional[Dict[str, Any]],
) -> None:
    manifest_path = MODELS_DIR / "model_manifest.json"
    manifest: Dict[str, Any] = {}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    manifest["profile"] = cfg["profile_name"]
    manifest["max_seq_length"] = int(cfg["transformers"]["max_seq_length"])
    manifest["classical"] = {
        k: {
            "model_rel_path": v["model_rel_path"],
            "best_hyperparameters": v["best_hyperparameters"],
            "test_macro_f1": v["test_metrics"]["macro_f1"],
        }
        for k, v in classical_models.items()
    }
    if transformer_models is not None:
        manifest["transformers"] = {
            k: {
                "hf_model_id": v["hf_model_id"],
                "checkpoint_rel_dir": v["checkpoint_rel_dir"],
                "selected_learning_rate": v["selected_learning_rate"],
                "test_macro_f1_mean": v["seed_summary"]["macro_f1_mean"],
                "test_macro_f1_std": v["seed_summary"]["macro_f1_std"],
            }
            for k, v in transformer_models.items()
        }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", default="cpu")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--worker-job", default=None)
    args = parser.parse_args()
    if args.worker_job:
        spec = json.loads(Path(args.worker_job).read_text(encoding="utf-8"))
        out = _train_single_transformer_impl(
            model_name=spec["model_name"],
            hf_id=spec["hf_id"],
            train_df=pd.read_parquet(spec["train_parquet"]),
            val_df=pd.read_parquet(spec["val_parquet"]),
            test_df=pd.read_parquet(spec["test_parquet"]) if spec["test_parquet"] else None,
            lr=float(spec["lr"]),
            max_epochs=int(spec["max_epochs"]),
            patience=int(spec["patience"]),
            max_len=int(spec["max_len"]),
            batch_size=int(spec["batch_size"]),
            eval_batch_size=int(spec["eval_batch_size"]),
            weight_decay=float(spec["weight_decay"]),
            warmup_ratio=float(spec["warmup_ratio"]),
            seed=int(spec["seed"]),
            save_dir=Path(spec["save_dir"]) if spec["save_dir"] else None,
        )
        Path(spec["result_json"]).write_text(json.dumps(out), encoding="utf-8")
    else:
        c = get_config(args.profile)
        run_stage2_classical(c)
        run_stage3_transformers(c, force=args.force)
