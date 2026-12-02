"""
run_pipeline.py - Master 1-Command Windows Pipeline Runner.
Executes all 9 MSc project stages sequentially in pure Windows Python.

Usage on Windows:
    python run_pipeline.py                  (Default CPU benchmark + 40k dataset & classical baseline)
    python run_pipeline.py --profile full   (Full 40,000-review 3-seed run, recommended with GPU)
"""
from __future__ import annotations

import argparse
import time

from config import get_config, get_hardware_info
from data_pipeline import build_dataset
from inference_and_tests import run_stage8_self_tests
from models_and_eval import run_stage2_classical, run_stage3_transformers
from robustness_and_cost import (run_stage4_robustness, run_stage4b_learning_curve,
                                 run_stage5_costs)
from stats_errors_and_plots import run_stage6_stats_and_errors, run_stage7_plots_and_log


def main() -> None:
    parser = argparse.ArgumentParser(description="Run complete MSc sentiment analysis pipeline.")
    parser.add_argument(
        "--profile",
        default="cpu",
        help="Use 'cpu' for Windows CPU benchmark or 'full' for full 40,000-review GPU run.",
    )
    parser.add_argument("--force", action="store_true", help="Force retraining cached models.")
    args = parser.parse_args()

    cfg = get_config(args.profile)
    hw = get_hardware_info()
    print("=" * 78)
    print("MSc Sentiment Analysis Research Pipeline (TF-IDF vs DistilBERT vs BERT-base)")
    print(f"Active Profile : {cfg['profile_name']}")
    print(
        f"System Hardware: {hw['os']} | {hw['cpu_logical_cores']} vCPUs | "
        f"{hw['ram_total_gb']} GB RAM | GPU={hw['gpu_name'] or 'None (CPU mode)'}"
    )
    print("=" * 78, flush=True)

    t0 = time.perf_counter()

    print("\n>>> STAGE 1/9: Build & Audit 40,000-Review Amazon 2023 Dataset")
    build_dataset(cfg, force=False)

    print("\n>>> STAGE 2/9: Train & Tune Classical Models (Majority, TF-IDF-LR, TF-IDF-LSVM)")
    run_stage2_classical(cfg)

    print("\n>>> STAGE 3/9: Fine-Tune DistilBERT & BERT-base (LR Search + 3 Random Seeds)")
    run_stage3_transformers(cfg, force=args.force)

    print("\n>>> STAGE 4/9: Run Robustness Suite (LOCO, Typo Noise, Length Bands)")
    run_stage4_robustness(cfg)

    print("\n>>> STAGE 5/9: Supplementary Learning Curve (classical, seven training-set sizes)")
    run_stage4b_learning_curve(cfg)

    print("\n>>> STAGE 6/9: Measure Computational Costs on Identical Hardware")
    run_stage5_costs(cfg)

    print("\n>>> STAGE 7/9: Run Paired Bootstrap CIs, McNemar Tests & Error Taxonomy")
    run_stage6_stats_and_errors(cfg)

    print("\n>>> STAGE 8/9: Generate 300-DPI Figures & Master Experiment Log")
    run_stage7_plots_and_log(cfg)

    print("\n>>> STAGE 9/9: Run Automated End-to-End Self-Tests")
    run_stage8_self_tests()

    mins = (time.perf_counter() - t0) / 60.0
    print("\n" + "=" * 78)
    print(f"ALL 9 STAGES COMPLETED SUCCESSFULLY IN {mins:.2f} MINUTES!")
    print("Launch the Streamlit demo with:  python -m streamlit run streamlit_app.py")
    print("=" * 78)


if __name__ == "__main__":
    main()
