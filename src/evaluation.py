"""Metrics, per-typology recall, ROI model and figures."""
from __future__ import annotations
import json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from . import config as C
from .forensics import BENFORD, benford_stats


def metrics(y, pred, score=None):
    y, pred = np.asarray(y), np.asarray(pred)
    tp = int(((y == 1) & (pred == 1)).sum()); fp = int(((y == 0) & (pred == 1)).sum())
    tn = int(((y == 0) & (pred == 0)).sum()); fn = int(((y == 1) & (pred == 0)).sum())
    div = lambda a, b: a / b if b else 0.0
    prec, rec = div(tp, tp + fp), div(tp, tp + fn)
    return dict(TP=tp, FP=fp, TN=tn, FN=fn, accuracy=div(tp + tn, len(y)), precision=prec, recall=rec,
                FPR=div(fp, fp + tn), F1=div(2 * tp, 2 * tp + fp + fn),
                AUC=float(roc_auc_score(y, score)) if score is not None else float("nan"))

def typology_recall(test_df, pred):
    df = test_df.assign(pred=pred); out = []
    for ft, name in C.FRAUD_NAMES.items():
        s = df[df.fraud_type == ft]
        out.append(dict(ID=ft, typology=name, test_cases=len(s), detected=int(s.pred.sum()),
                        missed=int(len(s) - s.pred.sum()), recall=float(s.pred.mean()) if len(s) else 0.0))
    return pd.DataFrame(out)

def roi_model(tp, fp, scale, avg_leakage, n_docs):
    R = C.ROI
    flagged, caught, false_esc = (tp + fp) * scale, tp * scale, fp * scale
    review = flagged * R["auditor_cost_per_doc"]; infer = n_docs * R["llm_cost_per_doc"]; cloud = R["cloud_monthly"] * 12
    y1_cost = R["setup_cost"] + cloud + infer + review
    prevented = caught * avg_leakage
    net = prevented - y1_cost
    return dict(flagged_docs=flagged, fraud_prevented_docs=caught, false_escalations=false_esc,
                review_cost=review, wasted_review_cost=false_esc * R["auditor_cost_per_doc"], inference_cost=infer, cloud_cost=cloud,
                setup_cost=R["setup_cost"], year1_cost=y1_cost, leakage_prevented=prevented, year1_net_savings=net,
                year1_roi_pct=100 * net / y1_cost if y1_cost else 0, payback_months=y1_cost / (prevented / 12) if prevented else float("inf"),
                year2_net_savings=prevented - R["ongoing_annual_cost"], auto_clear_pct=100 * (1 - flagged / n_docs))

# ----------------------------------------------------------------------------- figures
def fig_benford(docs, path):
    h = [d["billed_total"] for d in docs if d["label"] == 0]; f = [d["billed_total"] for d in docs if d["label"] == 1]
    bh, bf = benford_stats(h), benford_stats(f)
    x = np.arange(1, 10); w = 0.27
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(x - w, BENFORD * 100, w, label="Benford expected", color="#9aa5b8")
    ax.bar(x, bh["obs"] * 100, w, label=f"Honest (N={len(h):,})", color="#1b7a3d")
    ax.bar(x + w, bf["obs"] * 100, w, label=f"Fraudulent (N={len(f)})", color="#c0282d")
    ax.set_xlabel("Leading digit"); ax.set_ylabel("Frequency (%)"); ax.set_xticks(x); ax.legend()
    ax.set_title(f"Benford first-digit distribution | honest MAD={bh['mad']:.4f}, fraud MAD={bf['mad']:.4f}, fraud chi2={bf['chi2']:.1f}")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
    return dict(honest_mad=bh["mad"], honest_chi2=bh["chi2"], fraud_mad=bf["mad"], fraud_chi2=bf["chi2"])

def fig_benchmark(bench, cm, path):
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1, 2]})
    M = np.array([[cm["TN"], cm["FP"]], [cm["FN"], cm["TP"]]])
    axs[0].imshow(M, cmap="Blues"); axs[0].set_xticks([0, 1], ["Pred honest", "Pred fraud"]); axs[0].set_yticks([0, 1], ["Actual honest", "Actual fraud"])
    for i in range(2):
        for j in range(2): axs[0].text(j, i, f"{M[i, j]:,}", ha="center", va="center", color="white" if M[i, j] > M.max() / 2 else "black", fontsize=14)
    axs[0].set_title("Hybrid auditor confusion matrix")
    names = list(bench); x = np.arange(len(names)); w = 0.27
    for k, (m, c) in enumerate([("accuracy", "#9aa5b8"), ("recall", "#14897b"), ("F1", "#16294d")]):
        axs[1].bar(x + (k - 1) * w, [bench[n][m] * 100 for n in names], w, label=m, color=c)
    axs[1].set_xticks(x, [n.replace(" ", "\n", 1) for n in names], fontsize=8); axs[1].legend(); axs[1].set_ylim(0, 105)
    axs[1].set_title("Benchmark across five architectures (held-out test)")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)

def fig_typology_roi(tdf, roi, path):
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.5))
    axs[0].barh([f"{r.ID}: {r.typology}" for r in tdf.itertuples()][::-1], tdf.recall.values[::-1] * 100, color="#16294d")
    for i, v in enumerate(tdf.recall.values[::-1]): axs[0].text(v * 100 + 0.5, i, f"{v*100:.1f}%", va="center", fontsize=8)
    axs[0].set_xlim(0, 110); axs[0].set_xlabel("Recall (%)"); axs[0].set_title("Per-typology recall")
    vals = [roi["leakage_prevented"], roi["year1_cost"], roi["year1_net_savings"], roi["year2_net_savings"]]
    axs[1].bar(["Fraud prevented", "Year-1 cost", "Year-1 net", "Year-2+ net"], [v / 1e3 for v in vals], color=["#1b5fa8", "#c0282d", "#1b7a3d", "#14897b"])
    axs[1].set_ylabel("USD thousands"); axs[1].set_title("Annual financial impact")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)

def fig_shap(model, X, path):
    import shap
    sv = model.shap_values(X)
    plt.figure(); shap.summary_plot(sv, X, show=False, max_display=15); plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()
