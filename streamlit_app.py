"""
streamlit_app.py - Interactive MSc Demonstration & Results Explorer (Objective 8).
Launch on Windows:
    python -m streamlit run streamlit_app.py
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import pandas as pd
import plotly.express as px
import streamlit as st

from config import AUDIT_DIR, FIGURES_DIR, RESULTS_DIR
from inference_and_tests import SentimentModelSuite

st.set_page_config(
    page_title="Amazon Review Sentiment - TF-IDF vs BERT",
    page_icon="📊",
    layout="wide",
)

PRESET_REVIEWS: Dict[str, str] = {
    "Custom (Type your own review)": "",
    "Clear Positive (Video Games)": (
        "Hands down one of the best RPGs I have played on console! Frame rates stay smooth, "
        "the soundtrack is unforgettable, and every quest feels rewarding."
    ),
    "Clear Negative (Cell Phones & Accessories)": (
        "Complete waste of money. The charging cable frayed within four days, overheats my phone, "
        "and stopped fast-charging altogether."
    ),
    "Contrastive / Mixed Sentiment": (
        "The packaging looked lovely and delivery was fast, however the serum smells strongly like "
        "rubbing alcohol and left my skin dry and irritated."
    ),
    "Negation & Compositional Scope": (
        "I really wanted to love this Dark Roast blend and expected something rich, "
        "but it is not fresh at all and tastes nothing like real espresso."
    ),
    "Typographical Noise (10% Character Errors)": (
        "Absolutley terribl headphnes!! Teh left earpeice stoppd wrking aftr jsut twoo days."
    ),
    "Very Long Review (>160 Words - Tests 128-Token BERT Truncation)": (
        "At first glance when I unboxed this tempered glass screen protector kit, everything seemed "
        "well designed: the alignment tray snapped onto my phone cleanly, the cloth and dust stickers "
        "were neatly packed, and installation took under three minutes with zero bubbles. For the first "
        "week I genuinely thought I had found a great bargain accessory because the coating felt smooth. "
        "Unfortunately that initial impression vanished by week two when the adhesive along the curved "
        "edge began lifting on its own without any drops at all. Dust crept right over the front camera, "
        "ruining photos with a blurry haze, and a crack appeared across the middle just from sliding the "
        "phone into my pocket. Terrible durability and very disappointing quality."
    ),
}


@st.cache_resource(show_spinner="Loading all 5 models (Majority, TF-IDF-LR, TF-IDF-LSVM, DistilBERT, BERT-base)...")
def load_suite() -> SentimentModelSuite:
    return SentimentModelSuite(load_transformers=True)


def read_json(p: Path) -> Dict[str, Any]:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def main() -> None:
    st.title("📊 TF-IDF vs. BERT-Based Sentiment Analysis Benchmark")
    st.caption(
        "**MSc IT with Data Analytics (University of the West of Scotland)** — "
        "Evaluating Accuracy, Robustness & Computational Cost on Amazon Reviews 2023"
    )
    st.info(
        "🔒 **Privacy Notice**: Demo inputs are evaluated strictly in temporary memory, "
        "screened for PII, and **never stored to disk**."
    )

    suite = load_suite()
    master = read_json(RESULTS_DIR / "master_experiment_log.json")
    rob = read_json(RESULTS_DIR / "robustness_results.json")
    costs = read_json(RESULTS_DIR / "cost_results.json")
    stats = read_json(RESULTS_DIR / "statistical_and_error_results.json")
    f40 = read_json(RESULTS_DIR / "full_40k_classical_results.json")
    stests = read_json(RESULTS_DIR / "self_test_report.json")

    tabs = st.tabs(
        [
            "⚡ Live 5-Model Classifier",
            "🎯 Accuracy & Confusion Matrices",
            "🛡️ Robustness (LOCO, Noise, Length)",
            "⏱️ Computational Cost vs. F1",
            "📐 Statistical Tests & Errors",
            "🗂️ 40k Data Audit & Self-Tests",
        ]
    )

    with tabs[0]:
        if not suite.loaded_successfully:
            st.warning(
                f"Only {suite.n_models} of 5 models are loaded, so results below are "
                f"partial. Run `python run_pipeline.py --profile fast` to train the "
                f"Transformer models. Details: {suite.load_errors}"
            )
        else:
            st.success(f"All {suite.n_models} models loaded.")
        choice = st.selectbox("Select a preset test case or type your own:", list(PRESET_REVIEWS.keys()), index=1)
        txt = st.text_area("Product Review Text:", value=PRESET_REVIEWS[choice], height=130)
        if st.button("Classify Across All 5 Models", type="primary") or PRESET_REVIEWS[choice]:
            res = suite.predict_review(txt)
            if not res["valid"]:
                st.warning(res["error"])
            else:
                st.caption(
                    f"Words: `{res['word_count']}` | Chars: `{res['char_count']}` | "
                    f"Stored to Disk: `{res['stored_to_disk']}` | "
                    f"PII Redacted: `{res['pii_redacted_in_memory']}`"
                )
                preds = res["predictions"]
                cols = st.columns(max(1, len(preds)))
                bert_ms = next((p["latency_ms"] for p in preds if p["model_name"] == "BERT-base"), None)
                for col, p in zip(cols, preds):
                    with col:
                        icon = "🟢" if p["sentiment"] == "Positive" else "🔴"
                        st.markdown(f"#### {p['model_name']}")
                        st.metric("Prediction", f"{icon} {p['sentiment']}", f"Conf: {p['confidence']*100:.1f}%")
                        sp = (
                            f" ({bert_ms / p['latency_ms']:.0f}x faster)"
                            if (bert_ms and p["latency_ms"] > 0 and bert_ms / p["latency_ms"] >= 1.5)
                            else ""
                        )
                        st.markdown(f"⏱️ `{p['latency_ms']:.2f} ms`{sp}")
                        st.progress(float(p["prob_positive"]), text=f"P(Pos)={p['prob_positive']:.3f}")
                        if p.get("truncated_to_128_tokens"):
                            st.caption(f"Truncated {p.get('subword_tokens_total')} -> 128 tokens")

                c1, c2 = st.columns(2)
                with c1:
                    if preds:
                        fig_l = px.bar(
                            pd.DataFrame(preds), x="model_name", y="latency_ms", color="model_family",
                            log_y=True, text="latency_ms", title="Live Prediction Latency (ms, Log Scale)",
                        )
                        fig_l.update_traces(texttemplate="%{text:.2f} ms", textposition="outside")
                        st.plotly_chart(fig_l, use_container_width=True)
                with c2:
                    terms = res.get("tfidf_top_terms_lr", [])
                    if terms:
                        fig_t = px.bar(
                            pd.DataFrame(terms), x="contribution", y="term", color="direction",
                            orientation="h", title="Top Active TF-IDF-LR Features",
                            color_discrete_map={"Positive": "#16a34a", "Negative": "#dc2626"},
                        )
                        fig_t.update_layout(yaxis={"categoryorder": "total ascending"})
                        st.plotly_chart(fig_t, use_container_width=True)

    with tabs[1]:
        if master.get("test_performance_summary"):
            st.dataframe(pd.DataFrame(master["test_performance_summary"]), use_container_width=True, hide_index=True)
        if f40.get("models"):
            st.markdown("#### Full 40,000-Review Classical Baseline Reference (`Test N = 6,000`)")
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Model": k,
                            "Test Macro F1": v["test_metrics"]["macro_f1"],
                            "Test Accuracy": v["test_metrics"]["accuracy"],
                            "Train Time (s)": v["train_time_seconds"],
                        }
                        for k, v in f40["models"].items()
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )
        p1, p2 = FIGURES_DIR / "fig01_test_accuracy_macro_f1.png", FIGURES_DIR / "fig02_confusion_matrices.png"
        if p1.exists():
            st.image(str(p1), use_container_width=True)
        if p2.exists():
            st.image(str(p2), use_container_width=True)

    with tabs[2]:
        for fn in ("fig03_robustness_loco.png", "fig04_robustness_noise.png", "fig05_robustness_length_bands.png"):
            fp = FIGURES_DIR / fn
            if fp.exists():
                st.image(str(fp), use_container_width=True)
        if rob:
            st.dataframe(pd.DataFrame(rob.get("loco_results", [])), use_container_width=True, hide_index=True)

    with tabs[3]:
        p6 = FIGURES_DIR / "fig06_cost_vs_accuracy_pareto.png"
        if p6.exists():
            st.image(str(p6), use_container_width=True)
        if costs.get("models"):
            st.dataframe(pd.DataFrame(costs["models"]), use_container_width=True, hide_index=True)

    with tabs[4]:
        p7 = FIGURES_DIR / "fig07_bootstrap_ci_and_errors.png"
        if p7.exists():
            st.image(str(p7), use_container_width=True)
        if stats.get("pairwise_tests"):
            st.dataframe(pd.DataFrame(stats["pairwise_tests"]), use_container_width=True, hide_index=True)
        err_csv = RESULTS_DIR / "misclassified_reviews_sample.csv"
        if err_csv.exists():
            st.markdown("#### Categorised Sample of Misclassified Reviews")
            st.dataframe(pd.read_csv(err_csv), use_container_width=True, hide_index=True)

    with tabs[5]:
        if stests:
            st.success(f"Self-Tests Passing: {stests.get('passed_checks')}/{stests.get('total_checks')}")
            st.dataframe(pd.DataFrame(stests.get("checks", [])), use_container_width=True, hide_index=True)
        card = AUDIT_DIR / "data_provenance_card.md"
        if card.exists():
            st.markdown(card.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
