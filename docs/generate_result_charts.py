"""
generate_result_charts.py — Generate publication-grade result figures strictly
from eval_gbm_report.json, cnn_audit_report.json, and saved test predictions.
"""

import json
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, roc_curve, auc
from sklearn.calibration import calibration_curve

ROOT = Path(__file__).resolve().parents[1]
ML_MODELS = ROOT / "flood_project" / "ml_training" / "saved_models"
PROC_V4 = ROOT / "flood_project" / "ml_training" / "data" / "processed_v4"
OUT_DIR = ROOT / "docs" / "results_charts"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.facecolor": "#0f172a",
    "axes.facecolor": "#1e293b",
    "axes.edgecolor": "#475569",
    "axes.labelcolor": "#e2e8f0",
    "text.color": "#e2e8f0",
    "xtick.color": "#cbd5e1",
    "ytick.color": "#cbd5e1",
    "grid.color": "#334155",
    "font.size": 10,
})


def plot_cnn_confusion_matrices(cnn_report: dict):
    cal = cnn_report["cnn_classifier"]["metrics_calibrated"]
    splits = [
        ("Test Split (88 chips, 814 patches)", cal["test"]),
        ("Bolivia Holdout (15 chips, 132 patches)", cal["bolivia"]),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    fig.suptitle("Satellite CNN Classifier (cnn_v2_best.keras) — Confusion Matrices", fontsize=14, fontweight="bold", y=0.98)

    for ax, (title, m) in zip(axes, splits):
        cm = np.array(m["confusion_matrix"])
        total = cm.sum()
        im = ax.imshow(cm, cmap="Blues", aspect="auto")
        ax.set_title(f"{title}\nAcc={m['accuracy']*100:.2f}% | F1={m['f1']:.3f} | PR-AUC={m['pr_auc']:.3f}", fontsize=10.5, pad=10)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred: No Flood", "Pred: Flood"])
        ax.set_yticklabels(["Actual: No Flood", "Actual: Flood"])

        thresh = cm.max() / 2.0
        for i in range(2):
            for j in range(2):
                val = cm[i, j]
                pct = 100.0 * val / total
                color = "white" if val > thresh else "#0f172a"
                ax.text(j, i, f"{val}\n({pct:.1f}%)", ha="center", va="center", color=color, fontsize=12, fontweight="bold")

    plt.tight_layout()
    out = OUT_DIR / "cnn_confusion_matrices.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", out)


def plot_cnn_event_generalization(cnn_report: dict):
    ev_data = cnn_report["cnn_classifier"]["leave_one_event_out"]
    events = sorted(ev_data.keys(), key=lambda e: ev_data[e]["pr_auc"] or 0.0)
    accs = [ev_data[e]["accuracy"] for e in events]
    f1s = [ev_data[e]["f1"] for e in events]
    prs = [ev_data[e]["pr_auc"] for e in events]
    oracle_ths = [ev_data[e]["oracle_best_threshold"] for e in events]

    y = np.arange(len(events))
    h = 0.26
    fig, ax = plt.subplots(figsize=(11, 6.2))
    ax.barh(y - h, accs, height=h, label="Accuracy (th=0.60)", color="#38bdf8")
    ax.barh(y, f1s, height=h, label="F1 Score (th=0.60)", color="#a78bfa")
    ax.barh(y + h, prs, height=h, label="PR-AUC", color="#34d399")

    for idx, (e, pr, th) in enumerate(zip(events, prs, oracle_ths)):
        ax.text(min(max(pr, accs[idx], f1s[idx]) + 0.015, 0.99), idx, f"oracle th={th:.2f}", va="center", fontsize=8.5, color="#fbbf24")

    ax.set_yticks(y)
    ax.set_yticklabels([f"{e} ({ev_data[e]['n_chips']} chips)" for e in events])
    ax.set_xlim(0, 1.16)
    ax.set_xlabel("Score")
    ax.set_title("CNN 11-Event Leave-One-Event-Out Generalization & Oracle Thresholds", fontsize=13, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", facecolor="#0f172a", edgecolor="#475569")
    plt.tight_layout()
    out = OUT_DIR / "cnn_event_generalization.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", out)


def plot_gbm_benchmark_mae(gbm_report: dict):
    res = gbm_report["residual_models"]
    names = [
        ("Predict 0\n(Primary Baseline)", "Predict 0 (Primary Baseline)"),
        ("Tuned XGBoost\n(L1)", "Tuned XGBoost (L1 / AbsErr)"),
        ("LightGBM\n(Q50 Median)", "LightGBM Median (Q50)"),
        ("Train Mean\nExcess", "Baseline (Train Mean)"),
    ]
    tr = [res[k]["train"]["MAE"] for _, k in names]
    va = [res[k]["val"]["MAE"] for _, k in names]
    te = [res[k]["test"]["MAE"] for _, k in names]

    x = np.arange(len(names))
    w = 0.25
    fig, ax = plt.subplots(figsize=(10, 5.2))
    b1 = ax.bar(x - w, tr, width=w, label="Train MAE", color="#64748b")
    b2 = ax.bar(x, va, width=w, label="Val MAE", color="#f59e0b")
    b3 = ax.bar(x + w, te, width=w, label="Test MAE (Unseen Gauges)", color="#06b6d4")

    for bars in (b1, b2, b3):
        for bar in bars:
            val = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.25, f"{val:.2f}", ha="center", va="bottom", fontsize=8.5)

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for lbl, _ in names])
    ax.set_ylabel("Mean Absolute Error (metres)")
    ax.set_title("River Gauge Residual Models — Train vs. Val vs. Test MAE (metres)", fontsize=13, fontweight="bold")
    ax.set_ylim(0, max(va) + 2.2)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(facecolor="#0f172a", edgecolor="#475569")
    plt.tight_layout()
    out = OUT_DIR / "gbm_benchmark_mae.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", out)


def plot_exceedance_curves(gbm_report: dict):
    df = pd.read_csv(PROC_V4 / "events_tabular_v4.csv")
    with open(ML_MODELS / "feature_spec.json") as f:
        feats = json.load(f)["features"]
    calibrator = joblib.load(ML_MODELS / "calibrator.pkl")

    te = df[df["is_test"] == 1]
    X_te = te[feats].to_numpy(dtype=np.float32)
    y_te = te["exceeds_danger"].astype(int).to_numpy()
    probs = calibrator.predict_proba(X_te)[:, 1]

    base_rate = float(np.mean(y_te))
    prec, rec, _ = precision_recall_curve(y_te, probs)
    pr_auc = auc(rec, prec)
    fpr, tpr, _ = roc_curve(y_te, probs)
    roc_auc = auc(fpr, tpr)
    prob_true, prob_pred = calibration_curve(y_te, probs, n_bins=8, strategy="quantile")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    fig.suptitle("Danger-Exceedance Classifier — Test Set (22 Unseen Gauges, 549 Events)", fontsize=13.5, fontweight="bold", y=1.02)

    # PR Curve
    axes[0].plot(rec, prec, color="#06b6d4", lw=2.2, label=f"XGBoost + Isotonic (PR-AUC={pr_auc:.3f})")
    axes[0].axhline(base_rate, color="#f59e0b", linestyle="--", lw=1.6, label=f"No-Skill Base Rate ({base_rate:.3f})")
    axes[0].set_xlabel("Recall")
    axes[0].set_ylabel("Precision")
    axes[0].set_title("Precision-Recall Curve")
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend(loc="upper right", fontsize=8.5, facecolor="#0f172a")

    # ROC Curve
    axes[1].plot(fpr, tpr, color="#34d399", lw=2.2, label=f"ROC-AUC = {roc_auc:.3f}")
    axes[1].plot([0, 1], [0, 1], color="#64748b", linestyle="--", lw=1.4, label="Random (0.500)")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].set_title("ROC Curve")
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].legend(loc="lower right", fontsize=8.5, facecolor="#0f172a")

    # Reliability Curve
    brier = gbm_report["exceedance_classifier"]["brier_score"]
    axes[2].plot(prob_pred, prob_true, "o-", color="#a78bfa", lw=2.2, label=f"Calibrated (Brier={brier:.3f})")
    axes[2].plot([0, 1], [0, 1], color="#64748b", linestyle="--", lw=1.4, label="Perfect Calibration")
    axes[2].set_xlabel("Mean Predicted Probability")
    axes[2].set_ylabel("Fraction of Positives")
    axes[2].set_title("Calibration (Reliability) Curve")
    axes[2].grid(True, linestyle="--", alpha=0.35)
    axes[2].legend(loc="upper left", fontsize=8.5, facecolor="#0f172a")

    plt.tight_layout()
    out = OUT_DIR / "gbm_exceedance_pr_roc_cal.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", out)


def plot_conformal_comparison(gbm_report: dict):
    cc = gbm_report["conformal_coverage"]
    gg = cc["gauge_grouped_recalibration"]

    labels = ["Event-Pooled\n(±1.882 m, width 3.76 m)", "Gauge-Grouped (Shipped)\n(±2.516 m, width 5.03 m)"]
    ev_cov = [cc["empirical_coverage_pct"], gg["event_coverage_pct"]]
    ev_err = [
        [cc["empirical_coverage_pct"] - cc["empirical_coverage_ci_95"][0], gg["event_coverage_pct"] - gg["event_coverage_ci_95"][0]],
        [cc["empirical_coverage_ci_95"][1] - cc["empirical_coverage_pct"], gg["event_coverage_ci_95"][1] - gg["event_coverage_pct"]],
    ]
    g_cov = [cc["gauge_mean_coverage_pct"], gg["gauge_mean_coverage_pct"]]
    g_err = [
        [cc["gauge_mean_coverage_pct"] - cc["gauge_mean_coverage_ci_95"][0], gg["gauge_mean_coverage_pct"] - gg["gauge_mean_coverage_ci_95"][0]],
        [cc["gauge_mean_coverage_ci_95"][1] - cc["gauge_mean_coverage_pct"], gg["gauge_mean_coverage_ci_95"][1] - gg["gauge_mean_coverage_pct"]],
    ]

    x = np.arange(len(labels))
    w = 0.30
    fig, ax = plt.subplots(figsize=(9, 5))
    b1 = ax.bar(x - w / 2, ev_cov, width=w, yerr=ev_err, capsize=5, label="Event-Level Coverage %", color="#06b6d4")
    b2 = ax.bar(x + w / 2, g_cov, width=w, yerr=g_err, capsize=5, label="Gauge-Mean Coverage %", color="#a78bfa")
    ax.axhline(80.0, color="#f59e0b", linestyle="--", lw=1.8, label="Nominal Target (80%)")

    for bars in (b1, b2):
        for bar in bars:
            val = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, val + 1.5, f"{val:.1f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(50, 105)
    ax.set_ylabel("Empirical Test Coverage (%)")
    ax.set_title("Conformal 80% Interval Coverage (with 95% Gauge-Bootstrap CIs)", fontsize=12.5, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", facecolor="#0f172a", edgecolor="#475569")
    plt.tight_layout()
    out = OUT_DIR / "conformal_coverage_comparison.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", out)


def main():
    with open(ML_MODELS / "cnn_audit_report.json") as f:
        cnn_report = json.load(f)
    with open(ML_MODELS / "eval_gbm_report.json") as f:
        gbm_report = json.load(f)

    plot_cnn_confusion_matrices(cnn_report)
    plot_cnn_event_generalization(cnn_report)
    plot_gbm_benchmark_mae(gbm_report)
    plot_exceedance_curves(gbm_report)
    plot_conformal_comparison(gbm_report)

    shap_src = ML_MODELS / "gbm_shap.png"
    if shap_src.exists():
        shutil.copy2(shap_src, OUT_DIR / "gbm_shap.png")
        print("Copied:", OUT_DIR / "gbm_shap.png")


if __name__ == "__main__":
    main()
