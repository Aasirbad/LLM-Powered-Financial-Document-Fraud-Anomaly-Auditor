"""End-to-end pipeline: corpus -> forensics -> RAG-LLM -> LightGBM fusion -> benchmark -> ROI -> figures.

Usage:
    python run_pipeline.py                         # full 10,000-doc run, offline simulated LLM
    python run_pipeline.py --n-docs 2000           # quick run
    python run_pipeline.py --llm anthropic --n-docs 600   # real Claude calls (costs money; cached on disk)
"""
import argparse, json, time
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from src import config as C
from src.generate_corpus import generate_corpus, save_corpus, corpus_stats
from src.forensics import extract_symbolic_features
from src.rag import PolicyRetriever
from src.llm_auditor import SimulatedLLM, AnthropicLLM, llm_feature_frame
from src.meta_fusion import MetaFusion, FEATURES
from src.baselines import legacy_erp_rules, TfidfRF
from src import evaluation as E


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-docs", type=int, default=C.N_DOCS)
    ap.add_argument("--llm", choices=["simulated", "anthropic"], default=C.LLM_BACKEND_DEFAULT)
    ap.add_argument("--seed", type=int, default=C.SEED)
    a = ap.parse_args()
    t0 = time.time(); step = lambda m: print(f"[{time.time() - t0:6.1f}s] {m}")

    step(f"1/7 Generating synthetic corpus ({a.n_docs:,} docs)")
    docs, master = generate_corpus(a.n_docs, a.seed); save_corpus(docs, master)
    stats = corpus_stats(docs); print(json.dumps({k: v for k, v in stats.items() if not isinstance(v, dict)}, indent=1))

    step("2/7 Deterministic forensics (arithmetic, split/duplicate, vendor graph, Benford, metadata)")
    F = extract_symbolic_features(docs, master)

    step(f"3/7 RAG + LLM semantic audit [{a.llm}]")
    rag = PolicyRetriever()
    grounded = SimulatedLLM(rag, grounded=True, seed=a.seed) if a.llm == "simulated" else AnthropicLLM(rag)
    L = llm_feature_frame(docs, grounded)
    zs = llm_feature_frame(docs, SimulatedLLM(None, grounded=False, seed=a.seed))   # zero-shot baseline (no retrieval)
    F = F.merge(L, on="doc_id")
    F["zs_semantic_risk"] = zs.set_index("doc_id").loc[F.doc_id, "llm_semantic_risk"].values
    F.to_csv(C.DATA_DIR / "features.csv", index=False)
    L.to_csv(C.DATA_DIR / "llm_audits.csv", index=False)

    step("4/7 Stratified 70/10/20 split")
    strata = np.where(F.label == 0, "H", F.fraud_type)
    idx = np.arange(len(F))
    n = len(F); n_te, n_val = int(round(n * C.TEST_FRAC)), int(round(n * C.VAL_FRAC))
    rest, te = train_test_split(idx, test_size=n_te, stratify=strata, random_state=a.seed)
    tr, val = train_test_split(rest, test_size=n_val, stratify=strata[rest], random_state=a.seed)
    Ftr, Fval, Fte = F.iloc[tr], F.iloc[val], F.iloc[te]
    split_tbl = pd.DataFrame([dict(partition=n, docs=len(s), honest=int((s.label == 0).sum()), fraud=int(s.label.sum()),
                                   prevalence=f"{s.label.mean():.2%}") for n, s in [("train", Ftr), ("val", Fval), ("test", Fte)]])
    print(split_tbl.to_string(index=False))
    docs_by_id = {d["doc_id"]: d for d in docs}

    step("5/7 Training calibrated LightGBM meta-classifier (SMOTE-Tomek on train fold only)")
    mf = MetaFusion(a.seed).fit(Ftr[FEATURES], Ftr.label, Fval[FEATURES], Fval.label)
    print(f"   decision threshold tau = {mf.threshold:.2f}  | features = {len(FEATURES)}")
    mf.save()

    step("6/7 Benchmarking five architectures on the held-out test set")
    y = Fte.label.values
    rf = TfidfRF().fit([docs_by_id[i] for i in Ftr.doc_id], Ftr.label.values)
    p_rf = rf.predict_proba([docs_by_id[i] for i in Fte.doc_id])
    p_h = mf.predict_proba(Fte[FEATURES]); pred_h = (p_h >= mf.threshold).astype(int)
    bench = {
        "Legacy ERP Rules": E.metrics(y, legacy_erp_rules(Fte), Fte[["math_mismatch_flag", "price_over_contract_flag", "duplicate_flag", "near_threshold_flag", "vendor_unverified_flag", "meta_tamper_flag"]].sum(axis=1)),
        "TF-IDF + RF": E.metrics(y, p_rf >= 0.5, p_rf),
        "Zero-Shot LLM": E.metrics(y, Fte.zs_semantic_risk >= 0.5, Fte.zs_semantic_risk),
        "Standalone RAG-LLM": E.metrics(y, Fte.llm_semantic_risk >= 0.5, Fte.llm_semantic_risk),
        "Hybrid Auditor": E.metrics(y, pred_h, p_h),
    }
    bt = pd.DataFrame(bench).T
    print((bt.assign(**{c: (bt[c] * 100).round(2) for c in ["accuracy", "precision", "recall", "FPR", "F1"]}).round({"AUC": 3})).to_string())
    tdf = E.typology_recall(Fte, pred_h); print(tdf.to_string(index=False))

    step("7/7 ROI model + figures")
    scale = len(F) / len(Fte)
    fraud = F[F.label == 1]
    avg_leak = float(fraud.leakage_usd.mean())
    roi = E.roi_model(bench["Hybrid Auditor"]["TP"], bench["Hybrid Auditor"]["FP"], scale, avg_leak, len(F))
    roi_erp = E.roi_model(bench["Legacy ERP Rules"]["TP"], bench["Legacy ERP Rules"]["FP"], scale, avg_leak, len(F))
    print(json.dumps({k: round(v, 2) for k, v in roi.items()}, indent=1))
    ben = E.fig_benford(docs, C.OUT_DIR / "fig_benford.png")
    E.fig_benchmark(bench, bench["Hybrid Auditor"], C.OUT_DIR / "fig_benchmark.png")
    E.fig_typology_roi(tdf, roi, C.OUT_DIR / "fig_typology_roi.png")
    try: E.fig_shap(mf, Fte[FEATURES], C.OUT_DIR / "fig_shap_summary.png")
    except Exception as e: print("[warn] SHAP plot skipped:", e)

    bt.to_csv(C.OUT_DIR / "benchmark_table.csv"); tdf.to_csv(C.OUT_DIR / "typology_recall.csv", index=False)
    split_tbl.to_csv(C.OUT_DIR / "split_table.csv", index=False)
    json.dump(dict(corpus=stats, benford=ben, benchmark=bench, roi=roi, roi_legacy_erp=roi_erp, threshold=mf.threshold,
                   llm_backend=a.llm, avg_leakage_per_fraud_doc=avg_leak, scale_factor=scale),
              open(C.OUT_DIR / "results.json", "w"), indent=2, default=float)
    step(f"Done. Open the ./outputs folder (results.json, *.csv, fig_*.png). Demo UI:  streamlit run app.py")

if __name__ == "__main__":
    main()
