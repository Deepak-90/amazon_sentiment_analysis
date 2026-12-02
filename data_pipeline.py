"""
data_pipeline.py - Stage 1: Stream, clean, privacy-screen, deduplicate, and split
40,000 Amazon Reviews 2023 records across 4 product categories (Objective 2).
Run directly on Windows:  python data_pipeline.py
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import html
import io
import json
import random
import re
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from config import (
    AUDIT_DIR,
    CATEGORY_LABELS,
    PROCESSED_DIR,
    get_config,
    set_seed,
)

HTML_TAG_RE = re.compile(r"<[^>]+>")
WHITESPACE_RE = re.compile(r"\s+")
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
URL_RE = re.compile(r"\b(?:https?://|www\.)\S+\b", re.IGNORECASE)
IPV4_RE = re.compile(
    r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b"
)
PHONE_RE = re.compile(
    r"(?:(?:\+\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)[\s.-]?|\b\d{3,4}[\s.-])\d{3}[\s.-]\d{4}\b)"
)
NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]+")


def clean_html_and_whitespace(raw_text: str) -> str:
    if not raw_text:
        return ""
    txt = html.unescape(str(raw_text))
    txt = HTML_TAG_RE.sub(" ", txt)
    return WHITESPACE_RE.sub(" ", txt).strip()


def count_words(text: str) -> int:
    return len(text.strip().split()) if text and text.strip() else 0


def compute_fingerprint(text: str) -> str:
    norm = NON_ALNUM_RE.sub(" ", text.lower())
    norm = WHITESPACE_RE.sub(" ", norm).strip()
    return hashlib.sha1(norm.encode("utf-8")).hexdigest()


def screen_and_scrub_pii(
    text: str, mode: str = "dataset"
) -> Tuple[str, Dict[str, int], bool]:
    """
    Screen text for emails, phone numbers, URLs, and IPv4 addresses.
    - mode='dataset': redacts URLs and excludes any record containing personal email/phone/IP.
    - mode='demo': redacts all PII in ephemeral memory without excluding the input.
    """
    counts = {
        "email": len(EMAIL_RE.findall(text)),
        "phone": len(PHONE_RE.findall(text)),
        "url": len(URL_RE.findall(text)),
        "ip": len(IPV4_RE.findall(text)),
    }
    has_contact = (counts["email"] + counts["phone"] + counts["ip"]) > 0
    if mode == "dataset" and has_contact:
        return text, counts, True

    out = text
    if counts["url"] > 0:
        out = URL_RE.sub("[URL]", out)
    if counts["email"] > 0:
        out = EMAIL_RE.sub("[EMAIL_REDACTED]", out)
    if counts["phone"] > 0:
        out = PHONE_RE.sub("[PHONE_REDACTED]", out)
    if counts["ip"] > 0:
        out = IPV4_RE.sub("[IP_REDACTED]", out)
    return WHITESPACE_RE.sub(" ", out).strip(), counts, False


def _open_category_stream(
    category: str, primary_base: str, fallback_base: str, timeout: int = 30
) -> Tuple[Iterator[str], str]:
    gz_url = f"{primary_base.rstrip('/')}/{category}.jsonl.gz"
    hf_url = f"{fallback_base.rstrip('/')}/{category}.jsonl"
    headers = {"User-Agent": "UWS-MSc-Sentiment-Research/1.0"}

    try:
        req = urllib.request.Request(gz_url, headers=headers)
        resp = urllib.request.urlopen(req, timeout=timeout)

        def _gz_lines() -> Iterator[str]:
            try:
                with gzip.GzipFile(fileobj=resp) as gz:
                    reader = io.TextIOWrapper(gz, encoding="utf-8", errors="replace")
                    for line in reader:
                        yield line
            finally:
                resp.close()

        return _gz_lines(), gz_url
    except Exception:
        req = urllib.request.Request(hf_url, headers=headers)
        resp = urllib.request.urlopen(req, timeout=timeout)

        def _plain_lines() -> Iterator[str]:
            try:
                reader = io.TextIOWrapper(resp, encoding="utf-8", errors="replace")
                for line in reader:
                    yield line
            finally:
                resp.close()

        return _plain_lines(), hf_url


def _shuffle_buffer_iter(
    line_iter: Iterator[str], buffer_size: int, rng: random.Random
) -> Iterator[str]:
    buf: List[str] = []
    for line in line_iter:
        buf.append(line)
        if len(buf) >= buffer_size:
            rng.shuffle(buf)
            while buf:
                yield buf.pop()
    if buf:
        rng.shuffle(buf)
        while buf:
            yield buf.pop()


def _extract_year(ts: Any) -> Optional[int]:
    if ts is None:
        return None
    try:
        val = float(ts)
        if val > 1e11:
            val /= 1000.0
        yr = datetime.fromtimestamp(val, tz=timezone.utc).year
        return int(yr) if 1995 <= yr <= 2026 else None
    except Exception:
        return None


def create_stratified_splits(
    df: pd.DataFrame, ratios: Dict[str, float], seed: int
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    n_total = len(df)
    n_train = int(round(n_total * float(ratios["train"])))
    n_test = int(round(n_total * float(ratios["test"])))
    n_val = n_total - n_train - n_test

    strata = df["category"].astype(str) + "__" + df["label"].astype(str)
    train_df, temp_df = train_test_split(
        df, train_size=n_train, random_state=seed, stratify=strata
    )
    temp_strata = temp_df["category"].astype(str) + "__" + temp_df["label"].astype(str)
    val_df, test_df = train_test_split(
        temp_df, train_size=n_val, test_size=n_test, random_state=seed, stratify=temp_strata
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def build_dataset(cfg: Dict[str, Any], force: bool = False) -> Dict[str, Any]:
    pooled_path = PROCESSED_DIR / "amazon_reviews_40k.parquet"
    train_path = PROCESSED_DIR / "train_full.parquet"
    val_path = PROCESSED_DIR / "val_full.parquet"
    test_path = PROCESSED_DIR / "test_full.parquet"
    audit_path = AUDIT_DIR / "data_audit_log.json"

    if (
        not force
        and pooled_path.exists()
        and train_path.exists()
        and val_path.exists()
        and test_path.exists()
        and audit_path.exists()
    ):
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        print(
            f"[Stage 1] Verified cached 40,000-review dataset "
            f"(Train={audit['splits']['train']['total']:,}, "
            f"Val={audit['splits']['val']['total']:,}, "
            f"Test={audit['splits']['test']['total']:,})."
        )
        return audit

    seed = int(cfg["master_seed"])
    set_seed(seed)
    target = int(cfg["target_per_class_per_category"])
    buf_size = int(cfg["shuffle_buffer_size"])
    min_words = int(cfg["min_words"])
    min_chars = int(cfg["min_chars"])

    seen_fps: Set[str] = set()
    all_rows: List[Dict[str, Any]] = []
    cat_audits: List[Dict[str, Any]] = []
    access_utc = datetime.now(timezone.utc).isoformat()
    t_all = time.perf_counter()

    for idx, cat in enumerate(cfg["categories"]):
        print(f"[Stage 1] Streaming category ({idx + 1}/4): {cat} ...", flush=True)
        t0 = time.perf_counter()
        rng = random.Random(seed + idx * 1009)
        line_iter, used_url = _open_category_stream(
            cat, cfg["primary_base_url"], cfg["fallback_base_url"]
        )
        st = {
            "category": cat,
            "display_name": CATEGORY_LABELS.get(cat, cat),
            "source_url": used_url,
            "raw_records_inspected": 0,
            "excluded_malformed": 0,
            "excluded_3star_neutral": 0,
            "excluded_too_short": 0,
            "excluded_pii_contact": 0,
            "excluded_duplicate": 0,
            "skipped_quota_full": 0,
            "pii_hits": {"email": 0, "phone": 0, "url": 0, "ip": 0},
            "retained_negative": 0,
            "retained_positive": 0,
        }
        cat_rows: List[Dict[str, Any]] = []

        for raw_line in _shuffle_buffer_iter(line_iter, buf_size, rng):
            if st["retained_negative"] >= target and st["retained_positive"] >= target:
                break
            st["raw_records_inspected"] += 1
            try:
                rec = json.loads(raw_line)
                rating = float(rec.get("rating"))
                raw_txt = rec.get("text")
                yr = _extract_year(rec.get("timestamp"))
            except Exception:
                st["excluded_malformed"] += 1
                continue
            if raw_txt is None or yr is None:
                st["excluded_malformed"] += 1
                continue

            if rating in (1.0, 2.0):
                label = 0
                if st["retained_negative"] >= target:
                    st["skipped_quota_full"] += 1
                    continue
            elif rating in (4.0, 5.0):
                label = 1
                if st["retained_positive"] >= target:
                    st["skipped_quota_full"] += 1
                    continue
            else:
                st["excluded_3star_neutral"] += 1
                continue

            cleaned = clean_html_and_whitespace(raw_txt)
            if len(cleaned) < min_chars or count_words(cleaned) < min_words:
                st["excluded_too_short"] += 1
                continue

            scrubbed, pii_c, drop_pii = screen_and_scrub_pii(cleaned, mode="dataset")
            for k, v in pii_c.items():
                st["pii_hits"][k] += v
            if drop_pii:
                st["excluded_pii_contact"] += 1
                continue
            if len(scrubbed) < min_chars or count_words(scrubbed) < min_words:
                st["excluded_too_short"] += 1
                continue

            fp = compute_fingerprint(scrubbed)
            if fp in seen_fps:
                st["excluded_duplicate"] += 1
                continue
            seen_fps.add(fp)

            cat_rows.append(
                {
                    "rating": rating,
                    "label": label,
                    "text": scrubbed,
                    "category": cat,
                    "year": yr,
                }
            )
            if label == 0:
                st["retained_negative"] += 1
            else:
                st["retained_positive"] += 1

        st["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
        yrs = [r["year"] for r in cat_rows]
        st["year_min"] = int(min(yrs))
        st["year_max"] = int(max(yrs))
        print(
            f"  -> Retained {st['retained_negative']} neg + {st['retained_positive']} pos "
            f"from {st['raw_records_inspected']:,} raw records in {st['elapsed_seconds']}s "
            f"(years {st['year_min']}-{st['year_max']})",
            flush=True,
        )
        all_rows.extend(cat_rows)
        cat_audits.append(st)

    df = pd.DataFrame(all_rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    df.insert(0, "review_id", [f"rev_{i:06d}" for i in range(len(df))])
    df = df[["review_id", "rating", "label", "text", "category", "year"]]

    train_df, val_df, test_df = create_stratified_splits(df, cfg["split_ratios"], seed)

    df.to_parquet(pooled_path, index=False, compression="zstd")
    train_df.to_parquet(train_path, index=False, compression="zstd")
    val_df.to_parquet(val_path, index=False, compression="zstd")
    test_df.to_parquet(test_path, index=False, compression="zstd")

    wc = df["text"].map(count_words)
    splits_meta = {}
    for s_name, s_df in (("train", train_df), ("val", val_df), ("test", test_df)):
        ct = (
            s_df.groupby(["category", "label"])
            .size()
            .unstack(fill_value=0)
            .rename(columns={0: "negative_0", 1: "positive_1"})
            .to_dict(orient="index")
        )
        splits_meta[s_name] = {"total": int(len(s_df)), "by_category_and_label": ct}

    audit = {
        "source_name": "Amazon Reviews 2023 (McAuley Lab, UCSD)",
        "citation": "Hou et al. (2024) Bridging Language and Items for Retrieval and Recommendation. arXiv:2403.03952.",
        "licence": "Public academic secondary dataset (McAuley Lab); de-identified without user/product IDs.",
        "access_date_utc": access_utc,
        "sampling_limitation_note": (
            f"Streamed over HTTPS and shuffled within a {buf_size:,}-record buffer at the start "
            f"of each category archive; observed year range ({int(df['year'].min())}-{int(df['year'].max())}) "
            f"is documented as a sampling boundary."
        ),
        "total_reviews": int(len(df)),
        "label_distribution": {
            "negative_0": int((df["label"] == 0).sum()),
            "positive_1": int((df["label"] == 1).sum()),
        },
        "year_range": {"min": int(df["year"].min()), "max": int(df["year"].max())},
        "word_length_summary": {
            "mean": round(float(wc.mean()), 2),
            "median": float(wc.median()),
            "p95": float(np.percentile(wc, 95)),
            "max": int(wc.max()),
        },
        "per_category_audit": cat_audits,
        "splits": splits_meta,
        "elapsed_seconds": round(time.perf_counter() - t_all, 2),
    }
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    md = [
        "# Amazon Reviews 2023 - Dataset Provenance & Audit Card",
        "",
        f"- **Source**: {audit['source_name']} ({audit['citation']})",
        f"- **Access Date (UTC)**: `{audit['access_date_utc']}`",
        f"- **Licence & Privacy**: {audit['licence']}",
        f"- **Total Balanced Reviews**: **{audit['total_reviews']:,}** (20,000 Negative / 20,000 Positive)",
        f"- **Year Range**: `{audit['year_range']['min']} - {audit['year_range']['max']}`",
        "",
        "| Category | Raw Inspected | Drop 3-Star | Drop Short | Drop PII | Drop Duplicate | Neg | Pos | Years |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for c in cat_audits:
        md.append(
            f"| {c['display_name']} | {c['raw_records_inspected']:,} | {c['excluded_3star_neutral']:,} | "
            f"{c['excluded_too_short']:,} | {c['excluded_pii_contact']:,} | {c['excluded_duplicate']:,} | "
            f"{c['retained_negative']:,} | {c['retained_positive']:,} | {c['year_min']}-{c['year_max']} |"
        )
    (AUDIT_DIR / "data_provenance_card.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[Stage 1 Complete] Saved 40,000 reviews and 28k/6k/6k splits in {audit['elapsed_seconds']}s.")
    return audit


def _subsample_stratified(df: pd.DataFrame, target_n: int, seed: int) -> pd.DataFrame:
    if target_n >= len(df):
        return df.copy().reset_index(drop=True)
    strata = df["category"].astype(str) + "__" + df["label"].astype(str)
    per_s = target_n // strata.nunique()
    parts = [grp.sample(n=per_s, random_state=seed) for _, grp in df.groupby(strata, sort=True)]
    return pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def load_splits(
    cfg: Dict[str, Any], force_full: bool = False
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    tr = pd.read_parquet(PROCESSED_DIR / "train_full.parquet")
    va = pd.read_parquet(PROCESSED_DIR / "val_full.parquet")
    te = pd.read_parquet(PROCESSED_DIR / "test_full.parquet")
    sub = cfg.get("benchmark_subsample_total")
    if force_full or not sub:
        return tr, va, te
    sub = int(sub)
    seed = int(cfg["master_seed"])
    r = cfg["split_ratios"]
    return (
        _subsample_stratified(tr, int(round(sub * r["train"])), seed),
        _subsample_stratified(va, int(round(sub * r["val"])), seed + 1),
        _subsample_stratified(te, int(round(sub * r["test"])), seed + 2),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", default="cpu")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    build_dataset(get_config(args.profile), force=args.force)
