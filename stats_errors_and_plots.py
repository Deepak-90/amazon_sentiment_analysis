"""
stats_errors_and_plots.py - Stages 6 & 7:
  - Stage 6 (Objective 7): Paired Bootstrap 95% CIs, McNemar's Tests, Error Taxonomy
  - Stage 7: Generate all 7 300-DPI PNG Figures & Master Experiment Log
Run on Windows:  python stats_errors_and_plots.py --profile cpu
"""
from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import binomtest
from sklearn.metrics import f1_score

from config import AUDIT_DIR, FIGURES_DIR, PROCESSED_DIR, RESULTS_DIR, get_config
from data_pipeline import count_words

PALETTE = {
    "Majority": "#94a3b8",
    "TF-IDF-LR": "#0284c7",
    "TF-IDF-LSVM": "#0d9488",
    "DistilBERT": "#f59e0b",
    "BERT-base": "#7c3aed",
}
MODEL_ORDER = ["Majority", "TF-IDF-LR", "TF-IDF-LSVM", "DistilBERT", "BERT-base"]


# ============================================================================
# STAGE 6: PAIRED BOOTSTRAP, MCNEMAR & ERROR TAXONOMY
# ============================================================================
def paired_bootstrap_f1(
    y_true: Sequence[int],
    pred_a: Sequence[int],
    pred_b: Sequence[int],
    n_resamples: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    yt = np.asarray(y_true, dtype=int)
    pa = np.asarray(pred_a, dtype=int)
    pb = np.asarray(pred_b, dtype=int)
    n = len(yt)
    obs_a = float(f1_score(yt, pa, average="macro", zero_division=0))
    obs_b = float(f1_score(yt, pb, average="macro", zero_division=0))

    rng = np.random.default_rng(seed)
    diffs = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        diffs[i] = f1_score(yt[idx], pa[idx], average="macro", zero_division=0) - f1_score(
            yt[idx], pb[idx], average="macro", zero_division=0
        )

    ci_low = float(np.percentile(diffs, 2.5))
    ci_high = float(np.percentile(diffs, 97.5))
    p_boot = min(1.0, 2.0 * min(float(np.mean(diffs <= 0.0)), float(np.mean(diffs >= 0.0))))
    return {
        "macro_f1_a": round(obs_a, 6),
        "macro_f1_b": round(obs_b, 6),
        "delta_macro_f1": round(obs_a - obs_b, 6),
        "ci_low": round(ci_low, 6),
        "ci_high": round(ci_high, 6),
        "bootstrap_p_value": round(p_boot, 6),
        "ci_excludes_zero": bool(ci_low > 0.0 or ci_high < 0.0),
    }


def mcnemar_test(
    y_true: Sequence[int], pred_a: Sequence[int], pred_b: Sequence[int]
) -> Dict[str, Any]:
    yt = np.asarray(y_true, dtype=int)
    ca = np.asarray(pred_a, dtype=int) == yt
    cb = np.asarray(pred_b, dtype=int) == yt
    n11 = int(np.sum(ca & cb))
    b = int(np.sum(ca & (~cb)))
    c = int(np.sum((~ca) & cb))
    n00 = int(np.sum((~ca) & (~cb)))
    disc = b + c
    if disc == 0:
        p_ex, chi2 = 1.0, 0.0
    else:
        p_ex = float(binomtest(min(b, c), n=disc, p=0.5, alternative="two-sided").pvalue)
        chi2 = float(((abs(b - c) - 1.0) ** 2) / disc)
    return {
        "both_correct_n11": n11,
        "a_only_correct_b": b,
        "b_only_correct_c": c,
        "both_wrong_n00": n00,
        "discordant_pairs": disc,
        "chi2_cc": round(chi2, 4),
        "mcnemar_exact_p": round(p_ex, 6),
    }


def pairwise_tests(
    y_true: Sequence[int], preds: Dict[str, Sequence[int]], n_resamples: int, seed: int
) -> List[Dict[str, Any]]:
    pairs = [
        ("BERT-base", "DistilBERT"),
        ("BERT-base", "TF-IDF-LSVM"),
        ("BERT-base", "TF-IDF-LR"),
        ("DistilBERT", "TF-IDF-LSVM"),
        ("DistilBERT", "TF-IDF-LR"),
        ("TF-IDF-LSVM", "TF-IDF-LR"),
        ("TF-IDF-LR", "Majority"),
    ]
    rows: List[Dict[str, Any]] = []
    for i, (ma, mb) in enumerate(pairs):
        if ma not in preds or mb not in preds:
            continue
        bt = paired_bootstrap_f1(y_true, preds[ma], preds[mb], n_resamples, seed + i * 31)
        mc = mcnemar_test(y_true, preds[ma], preds[mb])
        rows.append({"model_a": ma, "model_b": mb, "comparison": f"{ma} vs {mb}", **bt, **mc})

    m = len(rows)
    order = sorted(range(m), key=lambda k: rows[k]["mcnemar_exact_p"])
    run_max = 0.0
    for rank, idx in enumerate(order):
        adj = rows[idx]["mcnemar_exact_p"] * (m - rank)
        run_max = max(run_max, min(1.0, adj))
        rows[idx]["mcnemar_p_holm"] = round(run_max, 6)
        rows[idx]["significant_0_05"] = bool(run_max < 0.05)
    return rows


CONTRAST_RE = re.compile(
    r"\b(?:but|however|although|though|except|yet|unfortunately|despite|pros|cons|otherwise)\b",
    re.I,
)
SARCASM_RE = re.compile(
    r"(?:\boh\s+great\b|\bthanks\s+a\s+lot\b|\bwhat\s+a\s+joke\b|\byeah\s+right\b|\bgenius\b|\"great\"|\"quality\")",
    re.I,
)
NEGATION_RE = re.compile(
    r"\b(?:not|never|no|nothing|neither|nor|hardly|barely|wasn't|isn't|didn't|doesn't|don't|won't|can't)\b",
    re.I,
)
POS_RE = re.compile(r"\b(?:love|loved|great|excellent|perfect|amazing|awesome|fantastic|best)\b", re.I)
NEG_RE = re.compile(r"\b(?:terrible|horrible|awful|worst|broken|waste|garbage|trash|useless|refund)\b", re.I)


def classify_error_type(
    text: str, true_label: int, rating: float, all_wrong: bool, avg_prob_pos: float
) -> Tuple[str, str]:
    wc = count_words(text)
    has_p = bool(POS_RE.search(text))
    has_n = bool(NEG_RE.search(text))
    if all_wrong and (
        (true_label == 0 and avg_prob_pos >= 0.80 and has_p and not has_n)
        or (true_label == 1 and avg_prob_pos <= 0.20 and has_n and not has_p)
    ):
        return (
            "Rating-Text Incongruity",
            f"{rating:.0f}-star rating conflicts with overt review sentiment.",
        )
    if SARCASM_RE.search(text) or (true_label == 0 and "!" in text and has_p and not CONTRAST_RE.search(text)):
        return ("Sarcasm or Irony", "Ironic praise or exclamation in negative review.")
    if CONTRAST_RE.search(text) and (has_p or has_n):
        return ("Mixed Sentiment / Contrast", "Competing positive and negative clauses.")
    if wc <= 15:
        return ("Short / Context-Dependent", f"Brief text ({wc} words) with sparse cues.")
    if NEGATION_RE.search(text):
        return ("Negation / Compositional Scope", "Polarity depends on negation scope.")
    return ("Implicit / Domain-Specific Nuance", "Pragmatic or domain-specific phrasing.")


def run_stage6_stats_and_errors(cfg: Dict[str, Any]) -> Dict[str, Any]:
    te_df = pd.read_parquet(PROCESSED_DIR / "active" / "test.parquet")
    cls_res = json.loads((RESULTS_DIR / "classical_results.json").read_text(encoding="utf-8"))
    tf_res = json.loads((RESULTS_DIR / "transformer_results.json").read_text(encoding="utf-8"))

    preds = dict(cls_res["test_predictions"])
    probs = dict(cls_res["test_probabilities"])
    for m, rec in tf_res.items():
        preds[m] = rec["primary_test_predictions"]
        probs[m] = rec["primary_test_probabilities"]

    stat_rows = pairwise_tests(
        te_df["label"].to_numpy(),
        preds,
        int(cfg["bootstrap_resamples"]),
        int(cfg["master_seed"]),
    )

    core = [m for m in ("TF-IDF-LR", "TF-IDF-LSVM", "DistilBERT", "BERT-base") if m in preds]
    yt = te_df["label"].to_numpy(dtype=int)
    pmat = np.column_stack([np.asarray(preds[m], dtype=int) for m in core])
    prmat = np.column_stack([np.asarray(probs[m], dtype=float) for m in core])
    wmat = pmat != yt[:, None]
    err_indices = np.where(wmat.any(axis=1))[0]

    err_rows: List[Dict[str, Any]] = []
    for idx in err_indices:
        row = te_df.iloc[idx]
        nw = int(wmat[idx].sum())
        ecat, enote = classify_error_type(
            str(row["text"]), int(row["label"]), float(row["rating"]), nw == len(core), float(prmat[idx].mean())
        )
        tw = any(int(preds[m][idx]) != int(row["label"]) for m in ("TF-IDF-LR", "TF-IDF-LSVM"))
        bw = any(int(preds[m][idx]) != int(row["label"]) for m in ("DistilBERT", "BERT-base"))
        pat = (
            "TF-IDF Wrong / BERT Right"
            if (tw and not bw)
            else ("BERT Wrong / TF-IDF Right" if (bw and not tw) else "Both Families Wrong")
        )
        rec_d: Dict[str, Any] = {
            "review_id": row["review_id"],
            "category": row["category"],
            "year": int(row["year"]),
            "rating": float(row["rating"]),
            "true_label": int(row["label"]),
            "word_count": count_words(str(row["text"])),
            "error_category": ecat,
            "disagreement_pattern": pat,
            "models_wrong_count": nw,
            "diagnostic_note": enote,
            "text": str(row["text"]),
        }
        for m in core:
            rec_d[f"pred_{m}"] = int(preds[m][idx])
            rec_d[f"prob_pos_{m}"] = round(float(probs[m][idx]), 4)
        err_rows.append(rec_d)

    err_df = pd.DataFrame(err_rows)
    samp_n = int(cfg["error_sample_size"])
    if len(err_df) <= samp_n or err_df.empty:
        samp_df = err_df.copy().reset_index(drop=True)
    else:
        parts = []
        for _, grp in err_df.groupby("error_category", sort=True):
            k = max(1, int(round(samp_n * len(grp) / len(err_df))))
            parts.append(grp.sample(n=min(len(grp), k), random_state=int(cfg["master_seed"])))
        samp_df = pd.concat(parts, ignore_index=True).head(samp_n).reset_index(drop=True)

    err_summary = {
        "total_test_reviews": int(len(te_df)),
        "total_reviews_with_any_error": int(len(err_df)),
        "static_sample_size": int(len(samp_df)),
        "error_category_distribution": (
            {str(k): int(v) for k, v in err_df["error_category"].value_counts().items()}
            if not err_df.empty
            else {}
        ),
        "disagreement_pattern_distribution": (
            {str(k): int(v) for k, v in err_df["disagreement_pattern"].value_counts().items()}
            if not err_df.empty
            else {}
        ),
    }

    full_40k_stats = None
    f40_p = RESULTS_DIR / "full_40k_classical_results.json"
    if f40_p.exists():
        f40 = json.loads(f40_p.read_text(encoding="utf-8"))
        f_te = pd.read_parquet(PROCESSED_DIR / "test_full.parquet")
        full_40k_stats = pairwise_tests(
            f_te["label"].to_numpy(),
            f40["test_predictions"],
            int(cfg["bootstrap_resamples"]),
            int(cfg["master_seed"]),
        )

    out = {
        "pairwise_tests": stat_rows,
        "full_40k_classical_pairwise_tests": full_40k_stats,
        "error_analysis_summary": err_summary,
    }
    (RESULTS_DIR / "statistical_and_error_results.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )
    pd.DataFrame(stat_rows).to_csv(RESULTS_DIR / "pairwise_significance_tests.csv", index=False, encoding="utf-8")
    samp_df.to_csv(RESULTS_DIR / "misclassified_reviews_sample.csv", index=False, encoding="utf-8")

    print("[Stage 6 Complete] Pairwise Bootstrap & McNemar Results:")
    for r in stat_rows:
        print(
            f"  -> {r['comparison']:26s}: dF1={r['delta_macro_f1']:+.4f} "
            f"[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] | McNemar p={r['mcnemar_exact_p']:.4f}",
            flush=True,
        )
    return out


# ============================================================================
# STAGE 7: 300-DPI PUBLICATION FIGURES & MASTER LOG
# ============================================================================
def run_stage7_plots_and_log(cfg: Dict[str, Any]) -> Dict[str, Any]:
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)
    plt.rcParams["savefig.dpi"] = 300
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    audit = json.loads((AUDIT_DIR / "data_audit_log.json").read_text(encoding="utf-8"))
    cls_res = json.loads((RESULTS_DIR / "classical_results.json").read_text(encoding="utf-8"))
    tf_res = json.loads((RESULTS_DIR / "transformer_results.json").read_text(encoding="utf-8"))
    rob = json.loads((RESULTS_DIR / "robustness_results.json").read_text(encoding="utf-8"))
    costs = json.loads((RESULTS_DIR / "cost_results.json").read_text(encoding="utf-8"))
    stats_e = json.loads((RESULTS_DIR / "statistical_and_error_results.json").read_text(encoding="utf-8"))

    summary_rows: List[Dict[str, Any]] = []
    cms: Dict[str, List[List[int]]] = {}
    for m in ("Majority", "TF-IDF-LR", "TF-IDF-LSVM"):
        tm = cls_res["models"][m]["test_metrics"]
        cms[m] = tm["confusion_matrix"]["matrix"]
        summary_rows.append(
            {
                "model_name": m,
                "model_family": cls_res["models"][m]["model_family"],
                "seeds": 1,
                "macro_f1": tm["macro_f1"],
                "macro_f1_std": 0.0,
                "accuracy": tm["accuracy"],
                "accuracy_std": 0.0,
                "neg_precision": tm["negative_class_0"]["precision"],
                "neg_recall": tm["negative_class_0"]["recall"],
                "neg_f1": tm["negative_class_0"]["f1"],
                "pos_precision": tm["positive_class_1"]["precision"],
                "pos_recall": tm["positive_class_1"]["recall"],
                "pos_f1": tm["positive_class_1"]["f1"],
            }
        )
    for m in ("DistilBERT", "BERT-base"):
        ss = tf_res[m]["seed_summary"]
        cms[m] = tf_res[m]["test_metrics"]["confusion_matrix"]["matrix"]
        summary_rows.append(
            {
                "model_name": m,
                "model_family": tf_res[m]["model_family"],
                "seeds": ss["n_seeds"],
                "macro_f1": ss["macro_f1_mean"],
                "macro_f1_std": ss["macro_f1_std"],
                "accuracy": ss["accuracy_mean"],
                "accuracy_std": ss["accuracy_std"],
                "neg_precision": ss["negative_class_0"]["precision_mean"],
                "neg_recall": ss["negative_class_0"]["recall_mean"],
                "neg_f1": ss["negative_class_0"]["f1_mean"],
                "pos_precision": ss["positive_class_1"]["precision_mean"],
                "pos_recall": ss["positive_class_1"]["recall_mean"],
                "pos_f1": ss["positive_class_1"]["f1_mean"],
            }
        )

    sdf = pd.DataFrame(summary_rows)
    sdf.to_csv(RESULTS_DIR / "test_metrics_summary.csv", index=False, encoding="utf-8")

    # Fig 01: Core Macro F1 & Accuracy
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    x = np.arange(len(sdf))
    cols = [PALETTE[m] for m in sdf["model_name"]]
    for ax, col, sd_col, ttl in (
        (axes[0], "macro_f1", "macro_f1_std", "Held-Out Test Macro F1"),
        (axes[1], "accuracy", "accuracy_std", "Held-Out Test Accuracy"),
    ):
        v = sdf[col].to_numpy(float)
        s = sdf[sd_col].to_numpy(float)
        bars = ax.bar(x, v, yerr=s, capsize=5, color=cols, edgecolor="#1e293b", width=0.62)
        ax.set_xticks(x)
        ax.set_xticklabels(sdf["model_name"], rotation=15, ha="right")
        ax.set_ylim(0.0, 1.07)
        ax.set_title(ttl, fontweight="bold")
        for b, val, sd in zip(bars, v, s):
            lbl = f"{val:.3f}" + (f"\n+/-{sd:.3f}" if sd > 0 else "")
            ax.text(b.get_x() + b.get_width() / 2, min(1.04, val + sd + 0.015), lbl, ha="center", fontsize=8.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig01_test_accuracy_macro_f1.png", bbox_inches="tight")
    plt.close(fig)

    # Fig 02: Confusion Matrices
    fig, axes = plt.subplots(1, len(MODEL_ORDER), figsize=(15.5, 3.4))
    for ax, m in zip(axes, MODEL_ORDER):
        mat = np.asarray(cms[m], dtype=int)
        rs = mat.sum(axis=1, keepdims=True)
        norm = np.divide(mat, rs, out=np.zeros_like(mat, dtype=float), where=rs > 0)
        ann = np.array([[f"{mat[r, c]}\n({norm[r, c]*100:.1f}%)" for c in range(2)] for r in range(2)])
        sns.heatmap(
            norm, annot=ann, fmt="", cmap="Blues", vmin=0, vmax=1, cbar=False,
            xticklabels=["Pred Neg", "Pred Pos"],
            yticklabels=["True Neg", "True Pos"] if ax is axes[0] else False, ax=ax,
        )
        ax.set_title(m, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig02_confusion_matrices.png", bbox_inches="tight")
    plt.close(fig)

    # Fig 03: LOCO
    ldf_loco = pd.DataFrame(rob["loco_results"])
    ldf_loco = ldf_loco[ldf_loco["model_name"] != "Majority"]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    sns.barplot(
        data=ldf_loco, x="display_category", y="ood_loco_macro_f1", hue="model_name",
        hue_order=[m for m in MODEL_ORDER if m != "Majority"], palette=PALETTE, ax=axes[0],
    )
    axes[0].set_ylim(0.5, 1.04)
    axes[0].tick_params(axis="x", rotation=15)
    axes[0].set_title("Cross-Category (LOCO) Out-of-Domain Macro F1", fontweight="bold")
    agg_l = (
        ldf_loco.groupby("model_name")[["in_domain_macro_f1", "ood_loco_macro_f1", "macro_f1_drop"]]
        .mean()
        .reindex([m for m in MODEL_ORDER if m != "Majority"])
        .reset_index()
    )
    xl = np.arange(len(agg_l))
    axes[1].bar(xl - 0.18, agg_l["in_domain_macro_f1"], width=0.36, label="In-Domain F1", color="#334155")
    axes[1].bar(xl + 0.18, agg_l["ood_loco_macro_f1"], width=0.36, label="LOCO Unseen F1", color="#e11d48")
    axes[1].set_xticks(xl)
    axes[1].set_xticklabels(agg_l["model_name"], rotation=15, ha="right")
    axes[1].set_ylim(0.5, 1.05)
    axes[1].set_title("Domain Shift Penalty (In-Domain vs LOCO)", fontweight="bold")
    axes[1].legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig03_robustness_loco.png", bbox_inches="tight")
    plt.close(fig)

    # Fig 04: Typo Noise
    ndf = pd.DataFrame(rob["noise_results"])
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for m in MODEL_ORDER:
        sub = ndf[ndf["model_name"] == m].sort_values("noise_rate")
        ax.plot(sub["noise_rate"] * 100, sub["macro_f1"], marker="o", linewidth=2.4, label=m, color=PALETTE[m])
    ax.set_xticks([0, 5, 10])
    ax.set_xticklabels(["0% (Clean)", "5% Char Error", "10% Char Error"])
    ax.set_ylim(0.25, 1.02)
    ax.set_ylabel("Test Macro F1")
    ax.set_title("Robustness to Character-Level Typographical Noise", fontweight="bold")
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig04_robustness_noise.png", bbox_inches="tight")
    plt.close(fig)

    # Fig 05: Review Length Bands
    bdf = pd.DataFrame(rob["length_band_results"])
    bdf = bdf[bdf["model_name"] != "Majority"]
    if not bdf.empty:
        fig, ax = plt.subplots(figsize=(9.5, 4.8))
        sns.barplot(
            data=bdf, x="length_band", y="macro_f1", hue="model_name",
            hue_order=[m for m in MODEL_ORDER if m != "Majority"], palette=PALETTE, ax=ax,
        )
        ax.set_ylim(0.5, 1.08)
        ax.legend(title="Model", loc="upper left", ncol=2)
        ax.set_title("Performance by Review Length Band (128-Token BERT Truncation)", fontweight="bold")
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / "fig05_robustness_length_bands.png", bbox_inches="tight")
        plt.close(fig)

    # Fig 06: Cost Pareto
    cdf = pd.DataFrame(costs["models"])
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    offsets = {"Majority": (8, 6), "TF-IDF-LR": (-8, 10), "TF-IDF-LSVM": (8, -14), "DistilBERT": (-12, -16), "BERT-base": (-18, 11)}
    has = {"Majority": "left", "TF-IDF-LR": "right", "TF-IDF-LSVM": "left", "DistilBERT": "right", "BERT-base": "center"}
    for ax, (xc, xl_txt) in zip(
        axes,
        (
            ("train_time_seconds", "Training Time (s, log scale)"),
            ("single_latency_median_ms", "Single-Review Latency (ms, log scale)"),
            ("model_disk_mb", "Saved Model Disk Size (MB, log scale)"),
        ),
    ):
        xvs = [max(1e-4, float(v)) for v in cdf[xc]]
        for _, r in cdf.iterrows():
            mn = r["model_name"]
            xv = max(1e-4, float(r[xc]))
            yv = float(r["test_macro_f1"])
            ax.scatter(xv, yv, s=165, color=PALETTE[mn], edgecolors="#0f172a", zorder=4)
            ax.annotate(mn, (xv, yv), textcoords="offset points", xytext=offsets[mn], ha=has[mn], fontsize=9, fontweight="bold")
        ax.set_xscale("log")
        ax.set_xlim(min(xvs) * 0.25, max(xvs) * 6.0)
        ax.set_ylim(0.26, 1.03)
        ax.set_xlabel(xl_txt)
        if ax is axes[0]:
            ax.set_ylabel("Test Macro F1")
        ax.grid(True, which="both", linestyle="--", alpha=0.5)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig06_cost_vs_accuracy_pareto.png", bbox_inches="tight")
    plt.close(fig)

    # Fig 07: Bootstrap & Error Taxonomy
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    st_df = pd.DataFrame([r for r in stats_e["pairwise_tests"] if "Majority" not in r["comparison"]])
    if not st_df.empty:
        y = np.arange(len(st_df))
        d = st_df["delta_macro_f1"].to_numpy(float)
        lo = d - st_df["ci_low"].to_numpy(float)
        hi = st_df["ci_high"].to_numpy(float) - d
        axes[0].axvline(0.0, color="#dc2626", linestyle="--", linewidth=1.4)
        axes[0].errorbar(d, y, xerr=[lo, hi], fmt="o", color="#0f172a", capsize=5)
        axes[0].set_yticks(y)
        axes[0].set_yticklabels(st_df["comparison"])
        axes[0].invert_yaxis()
        axes[0].set_xlabel("dMacro F1 (Model A - Model B) with 95% Bootstrap CI")
        axes[0].set_title("Paired Bootstrap Significance Comparisons", fontweight="bold")

    edist = stats_e["error_analysis_summary"].get("error_category_distribution", {})
    if edist:
        ys = np.arange(len(edist))
        axes[1].barh(ys, list(edist.values()), color="#0284c7", edgecolor="#1e293b")
        axes[1].set_yticks(ys)
        axes[1].set_yticklabels(list(edist.keys()))
        axes[1].invert_yaxis()
        axes[1].set_title("Qualitative Misclassification Taxonomy", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig07_bootstrap_ci_and_errors.png", bbox_inches="tight")
    plt.close(fig)

    master = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "active_profile": cfg["profile_name"],
        "hardware": costs["hardware"],
        "dataset_total_40k": audit["total_reviews"],
        "active_split_sizes": {
            "train": cls_res["n_train"],
            "val": cls_res["n_val"],
            "test": cls_res["n_test"],
        },
        "test_performance_summary": summary_rows,
        "cost_summary": costs["models"],
        "pairwise_significance": stats_e["pairwise_tests"],
        "error_analysis_summary": stats_e["error_analysis_summary"],
        "figures_generated": sorted(f.name for f in FIGURES_DIR.glob("*.png")),
    }
    (RESULTS_DIR / "master_experiment_log.json").write_text(
        json.dumps(master, indent=2), encoding="utf-8"
    )
    print(f"[Stage 7 Complete] Generated {len(master['figures_generated'])} PNG figures & master_experiment_log.json.")
    return master


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", default="cpu")
    args = parser.parse_args()
    c = get_config(args.profile)
    run_stage6_stats_and_errors(c)
    run_stage7_plots_and_log(c)
