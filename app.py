"""Auditor review console (Streamlit, redesigned). Run `python run_pipeline.py` first, then: streamlit run app.py

Upload PDF, Word (.docx), JSON or JSONL files -> every document gets a fraud-risk score, a plain-language list of
problems found, charts, and a downloadable report. Tabs: Review queue | Corpus browser | Model performance.
"""
import html, json
import pandas as pd, streamlit as st
from src import config as C
from src.generate_corpus import load_corpus
from src.meta_fusion import MetaFusion, FEATURES
from src.file_audit import load_inputs, run_audit, SUPPORTED
from src import explain as X

st.set_page_config(page_title="Fraud & Anomaly Auditor", page_icon="🧾", layout="wide")

dark_mode = st.session_state.get("dark_mode", False)
palette = {
    "light": {
        "page": "#eef1f5", "surface": "#ffffff", "field": "#f8fafc",
        "ink": "#14213d", "mute": "#5b6679", "line": "#d9dfe8",
        "hold": "#c8321f", "holdbg": "#fbe9e5", "ok": "#1f7a5a",
        "okbg": "#e4f3ed", "warn": "#c27b0a", "info": "#2d62b3",
        "track": "#e3e8ef",
    },
    "dark": {
        "page": "#10151d", "surface": "#181f29", "field": "#202936",
        "ink": "#f3f6fb", "mute": "#a5b1c2", "line": "#354152",
        "hold": "#ff8178", "holdbg": "#3a2529", "ok": "#70d3a2",
        "okbg": "#20382f", "warn": "#edb95e", "info": "#78adf8",
        "track": "#2a3442",
    },
}
colors = palette["dark" if dark_mode else "light"]
theme_css = "<style>:root{" + "".join(
    f"--app-{name}:{value};" for name, value in colors.items()
) + f"color-scheme:{'dark' if dark_mode else 'light'};}}</style>"
dataframe_theme_css = (
    '<style>[data-testid="stDataFrame"] canvas{filter:invert(.88) hue-rotate(180deg)}</style>'
    if dark_mode else ""
)

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Hanken+Grotesk:wght@400;500;600;700&family=Newsreader:opsz,wght@6..72,500;6..72,600&display=swap');
:root{--ink:var(--app-ink);--mute:var(--app-mute);--line:var(--app-line);--hold:var(--app-hold);--holdbg:var(--app-holdbg);--ok:var(--app-ok);--okbg:var(--app-okbg);--warn:var(--app-warn);--info:var(--app-info);--track:var(--app-track);--page:var(--app-page);--surface:var(--app-surface);--field:var(--app-field)}
html,body,.stApp{font-family:'Hanken Grotesk',system-ui,sans-serif;font-variant-numeric:tabular-nums}
.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"]{background:var(--page)!important;color:var(--ink)}
.stApp [data-testid="stMarkdownContainer"] p,.stApp [data-testid="stCaptionContainer"],.stApp [data-testid="stWidgetLabel"] p,.stApp label{color:var(--ink)}
.block-container{max-width:1320px;padding-top:4.5rem}
header[data-testid="stHeader"]{background:var(--page)}
.stApp button[data-testid="stBaseButton-headerNoPadding"],.stApp button[data-testid="stBaseButton-headerNoPadding"] span,.stApp button[data-testid="stExpandSidebarButton"],.stApp button[data-testid="stExpandSidebarButton"] span{color:var(--ink)!important}
h1,h2,h3,.serif{font-family:'Newsreader',serif!important;font-weight:600!important;color:var(--ink)!important}
.brand{display:flex;align-items:baseline;gap:14px;flex-wrap:wrap;padding:6px 0 14px;border-bottom:1px solid var(--line);margin-bottom:14px}
.brand h1{margin:0;padding:0;font-size:26px}.brand span{color:var(--mute);font-size:13px}
div[data-testid="stMetric"]{background:var(--surface);border:1px solid var(--line);border-radius:12px;padding:12px 18px}
div[data-testid="stMetricValue"]{font-family:'Newsreader',serif;font-weight:600}
div[data-testid="stMetricLabel"] p{color:var(--mute);font-size:13px}
.stTabs [data-baseweb="tab-list"]{gap:4px;background:var(--track);padding:3px;border-radius:9px;width:fit-content}
.stTabs [data-baseweb="tab"]{border-radius:7px;padding:6px 14px;height:auto;font-weight:600}
.stTabs [aria-selected="true"]{background:var(--surface);color:var(--ink);box-shadow:0 1px 2px #0002}
.stTabs [data-baseweb="tab-highlight"],.stTabs [data-baseweb="tab-border"]{display:none}
.stApp [data-baseweb="input"] input,.stApp textarea,.stApp [data-baseweb="select"]>div{background:var(--field)!important;color:var(--ink)!important;border-color:var(--line)}
.stApp input,.stApp textarea{caret-color:var(--info)!important}
.stApp ::selection{background:var(--info);color:#fff}
.stApp code,.stApp pre{background:var(--field)!important;color:var(--mute)!important;border:1px solid var(--line);border-radius:5px}
.f code{display:inline-block;max-width:100%;white-space:normal;overflow-wrap:anywhere;padding:2px 6px}
.stApp [data-testid="stFileUploader"] section,.stApp button[data-testid^="stBaseButton"]{background:var(--surface);color:var(--ink);border-color:var(--line)}
.stApp [data-testid="stFileUploader"] p,.stApp [data-testid="stFileUploader"] small{color:var(--mute)!important}
.stApp button[data-testid^="stBaseButton"]:hover{background:var(--field);color:var(--ink);border-color:var(--info)}
div[data-testid="stAlertContainer"]{background:var(--surface);color:var(--ink)}
div[data-testid="stAlertContentSuccess"]{background:var(--okbg)!important;color:var(--ok)!important}
.verdict{display:flex;gap:22px;align-items:center;flex-wrap:wrap;padding:18px 20px;border-radius:10px;background:var(--okbg)}
.verdict.h{background:var(--holdbg)}
.verdict .big{font:600 54px/1 'Newsreader',serif;color:var(--ok)}.verdict.h .big{color:var(--hold)}.big small{font-size:24px}
.verdict .vt{flex:1;min-width:240px}.vt strong{font-size:17px;display:block}.vt p{margin:4px 0 0;color:var(--mute);font-size:14px}
.lg{position:relative;height:12px;background:var(--track);border-radius:6px;margin:34px 0 8px}
.lg i{position:absolute;left:0;top:0;bottom:0;border-radius:6px;background:var(--ok)}.lg.h i{background:var(--hold)}
.lg u{position:absolute;top:-8px;bottom:-8px;width:2px;background:var(--ink)}
.lg em{position:absolute;top:-26px;font-style:normal;font-size:12px;color:var(--mute);transform:translateX(-50%);white-space:nowrap}
.meta{display:flex;flex-wrap:wrap;gap:6px 26px;margin:6px 0 10px;font-size:13.5px;color:var(--mute)}.meta b{color:var(--ink)}
.f{display:grid;grid-template-columns:5px 1fr;gap:12px;margin:0 0 12px}
.f>span{border-radius:3px;background:var(--info)}.f.high>span{background:var(--hold)}.f.medium>span{background:var(--warn)}.f.low>span{background:#b9a64a}
.f b{display:block}.f p{margin:2px 0;color:var(--mute);font-size:14px}.f code{font-size:12px;color:var(--mute)}
.truth{display:inline-block;border-radius:6px;padding:2px 10px;font-size:13px;font-weight:600;border:1px solid var(--line);background:var(--surface)}
.truth.good{color:var(--ok)}.truth.bad{color:var(--hold)}
.empty{background:var(--surface);border:1px dashed var(--line);border-radius:12px;padding:34px;text-align:center;color:var(--mute)}
.empty h3{margin-top:0}
.note{font-size:12.5px;color:var(--mute);border-top:1px solid var(--line);padding-top:10px;margin-top:18px}
section[data-testid="stSidebar"]{background:var(--surface);border-right:1px solid var(--line)}
</style>
"""
st.markdown(theme_css + dataframe_theme_css + CSS, unsafe_allow_html=True)
X.set_chart_theme(dark_mode)
st.markdown('<div class="brand"><h1>Fraud &amp; Anomaly Auditor</h1><span>Review console - forensic checks, policy RAG, calibrated model and SHAP</span></div>', unsafe_allow_html=True)


@st.cache_resource
def load_all():
    docs, master = load_corpus()
    F = pd.read_csv(C.DATA_DIR / "features.csv").fillna("")
    return {d["doc_id"]: d for d in docs}, F, MetaFusion.load(), master


try:
    docs, F, mf, master = load_all()
except Exception as e:
    st.error(f"Run `python run_pipeline.py` first. ({e})"); st.stop()

F["p_fraud"] = mf.predict_proba(F[FEATURES]); F["action"] = (F.p_fraud >= mf.threshold).map({True: "HOLD_FOR_AUDIT", False: "AUTO_APPROVE"})
ROOT = C.ROOT
E = html.escape
TRUTH = C.FRAUD_NAMES


@st.cache_data(show_spinner="Reading files and running the audit...")
def audit_cached(files: tuple, strict: bool, _mf, _master):
    inp = load_inputs(list(files), _master, strict)
    res = run_audit(inp["docs"], _master, _mf, inp["reports"]) if inp["docs"] else None
    return inp, res


def collect_files(uploads, pasted, demo):
    files = [(u.name, u.getvalue()) for u in (uploads or [])]
    if pasted.strip(): files.append(("pasted.json", pasted.encode("utf-8")))
    if demo == "json":
        p = ROOT / "demo_data" / "demo_documents.json"
        if p.exists(): files.append((p.name, p.read_bytes()))
    elif demo == "files":
        d = ROOT / "demo_data" / "sample_files"
        if d.exists(): files += [(f.name, f.read_bytes()) for f in sorted(d.iterdir()) if f.suffix.lower() in (".pdf", ".docx")]
    return files


# ---------- small UI pieces ----------
def verdict_html(p, thr, held):
    h = " h" if held else ""
    msg = (f"Risk is above the {thr:.0%} decision threshold. A human auditor should review before payment." if held
           else f"Risk is below the {thr:.0%} decision threshold. Nothing serious was flagged.")
    pos = min(max(thr * 100, 8), 92)
    return (f'<div class="verdict{h}"><div class="big">{p * 100:.0f}<small>%</small></div><div class="vt"><strong>{"Held for audit" if held else "Auto-approved"}</strong><p>{msg}</p></div></div>'
            f'<div class="lg{h}"><i style="width:{p * 100:.1f}%"></i><u style="left:{thr * 100:.1f}%"></u><em style="left:{pos:.1f}%">threshold {thr:.0%}</em></div>')


def meta_html(vendor, ident, kind, date, total, exposure=0.0, note=""):
    ex = f'<span>Unsupported amount <b>${exposure:,.2f}</b></span>' if exposure > 0 else ""
    n = f'<div class="meta"><span>Note on file: "{E(str(note))}"</span></div>' if note else ""
    return f'<div class="meta"><span><b>{E(str(vendor))}</b></span><span>{E(str(ident))} - {E(str(kind))}</span><span>Billed <b>${total:,.2f}</b></span><span>{E(str(date))}</span>{ex}</div>{n}'


def finding_html(f):
    pol = X.POLICY.get(f["policy"]) if f["policy"] else None
    code = f'<code>Policy {E(f["policy"])}' + (f' - {E(pol["title"])}: {E(pol["text"])}' if pol else "") + "</code>" if f["policy"] else ""
    ev = f'<code>Evidence: {E(f["evidence"])}</code><br>' if f["evidence"] else ""
    return f'<div class="f {f["severity"]}"><span></span><div><b>{E(f["title"])}</b><p>{E(f["detail"])}</p>{ev}{code}</div></div>'


def truth_html(row, held):
    fraud = int(row.get("label", 0)) == 1
    ok = held == fraud
    txt = f"Ground truth: fraud ({TRUTH.get(row.get('fraud_type'), row.get('fraud_type'))})" if fraud else "Ground truth: honest"
    return f'<span class="truth {"good" if ok else "bad"}">{E(txt)} - model {"agrees" if ok else "disagrees"}</span>'


NOTE = '<div class="note">Automated holds prioritise risk only. Rejecting a payment or acting on a vendor needs sign-off by a certified human auditor.</div>'
QCFG = {"p_fraud": st.column_config.ProgressColumn("Risk", min_value=0.0, max_value=1.0, format="%.2f"),
        "billed_total": st.column_config.NumberColumn("Billed", format="$%.2f")}


def pick_row(df, key, height=480):
    ev = st.dataframe(df, hide_index=True, height=height, width="stretch", on_select="rerun", selection_mode="single-row", key=key, column_config=QCFG)
    rows = ev.selection.rows if ev and ev.selection else []
    return df.iloc[rows[0] if rows else 0]["doc_id"]


# ---------- dossier for an uploaded document ----------
def show_document(pick, R, res, inp):
    by_id = {d["doc_id"]: d for d in res["norm_docs"]}
    d, row, fs, rep = by_id[pick], R[R.doc_id == pick].iloc[0], res["findings"][pick], inp["reports"].get(pick)
    held = row.action == "HOLD_FOR_AUDIT"
    exp = X.estimated_exposure(d, row.to_dict())
    st.markdown(verdict_html(float(row.p_fraud), mf.threshold, held) + meta_html(d["vendor_name"], pick, d["doc_type"], d["date"], d["billed_total"], exp, d.get("note", "")), unsafe_allow_html=True)
    st.caption(res["summaries"][pick])
    t_sum, t_chart, t_file, t_tech = st.tabs(["Problems found", "Charts", "What was read from the file", "Technical details"])

    with t_sum:
        serious = [f for f in fs if f["severity"] in ("high", "medium", "low")]
        info = [f for f in fs if f["severity"] == "info"]
        if serious: st.markdown("".join(finding_html(f) for f in serious), unsafe_allow_html=True)
        else: st.info("No forensic check fired and nothing in the AI review needs attention.")
        if "label" in row and row.label != "" and pick in inp["labeled"]: st.markdown(truth_html(row, held), unsafe_allow_html=True)
        with st.expander("Checks that passed"): st.write("\n".join(f"- {t}" for t in X.passed_checks(row.to_dict())) or "None")
        if info:
            with st.expander("Notes about reading this file"):
                for f in info: st.write("- " + f["detail"])
        st.write("**AI reviewer evidence:**", row.llm_evidence)

    with t_chart:
        c1, c2 = st.columns(2)
        with c1:
            st.image(X.fig_risk(float(row.p_fraud), mf.threshold)); st.image(X.fig_reconciliation(d))
        with c2:
            pr = X.fig_prices(d)
            if pr: st.image(pr)
            st.image(X.fig_signals(row.to_dict()))
        b, _ = X.fig_shap(mf, R[R.doc_id == pick], FEATURES)
        if b: st.image(b)

    with t_file:
        if rep:
            st.caption(f"{rep['kind'].upper()} - {rep['pages']} page(s) - {rep['confidence']:.0%} of the core fields (invoice number, date, vendor, total, line items) were found.")
            st.dataframe(pd.DataFrame(rep["fields"]), height=340, width="stretch", hide_index=True)
            for n in rep["notes"]: st.warning(n)
            with st.expander("Text read from the file (first lines)"): st.text(rep["preview"])
            with st.expander("File metadata"): st.json(rep["meta"])
        else:
            st.write("This document came from a JSON file, so there is no file text to show.")
        with st.expander("Document as audited (JSON)"): st.json({k: v for k, v in d.items() if k != "line_items"} | {"line_items(first 8)": d["line_items"][:8]})

    with t_tech:
        st.write(f"P(fraud) = {row.p_fraud:.3f}  |  threshold = {mf.threshold:.3f}  |  {row.action}")
        st.write("**Triggered forensic checks:**", row.reasons)
        st.write("**Policy clauses cited:**", row.llm_citations or "-")
        c = res["contrib"].get(pick)
        if c is not None:
            top = c.sort_values(key=abs, ascending=False).head(10)
            st.dataframe(pd.DataFrame({"signal": [X.FRIENDLY.get(k, k) for k in top.index], "SHAP contribution": top.values.round(4)}), hide_index=True, width="stretch")
    st.markdown(NOTE, unsafe_allow_html=True)


# ---------- sidebar: inputs ----------
with st.sidebar:
    st.markdown("### Documents")
    st.toggle("Dark mode", key="dark_mode")
    up = st.file_uploader("PDF, Word, JSON or JSONL", type=SUPPORTED, accept_multiple_files=True)
    pasted = st.text_area("...or paste JSON", height=80)
    st.caption("Upload related invoices together so duplicate and split-invoice checks have history.")
    if st.button("Load demo JSON (35 documents)", width="stretch"): st.session_state["demo"] = "json"
    if st.button("Load sample PDF + Word files", width="stretch"): st.session_state["demo"] = "files"
    if st.button("Clear demo", width="stretch"): st.session_state["demo"] = None
    strict = st.checkbox("Strict vendor check", value=False,
                         help="Off: a vendor from a PDF/Word file that is unknown to the master data is not penalised. On: it counts as unregistered with an unverified bank account.")
    if st.session_state.get("demo"): st.caption(f"Bundled demo loaded: {st.session_state['demo']}")

tab_up, tab_browse, tab_perf = st.tabs(["Review queue", "Corpus browser", "Model performance"])

# ---------- tab 1: review queue ----------
with tab_up:
    files = collect_files(up, pasted, st.session_state.get("demo"))
    if not files:
        st.markdown('<div class="empty"><h3>Nothing to review yet</h3>Upload PDF, Word or JSON files in the sidebar, or load a demo set.<br>Sample files are in <code>demo_data/sample_files</code>; the JSON format is in <code>demo_data/blank_template.json</code>.</div>', unsafe_allow_html=True)
    else:
        inp, res = audit_cached(tuple(files), strict, mf, master)
        for name, msg in inp["problems"]: st.error(f"**{name}** could not be audited: {msg}")
        if res is not None:
            R = res["R"].copy()
            R["source_file"] = R.doc_id.map({d["doc_id"]: d.get("_source", "") for d in res["norm_docs"]})
            R["top_problem"] = [next((f["title"] for f in res["findings"][i] if f["severity"] in ("high", "medium")), "-") for i in R.doc_id]
            held = R.action == "HOLD_FOR_AUDIT"
            labeled = R.doc_id.isin(inp["labeled"])
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Documents audited", len(R)); k2.metric("Held for audit", int(held.sum())); k3.metric("Auto-approved", int((~held).sum()))
            k4.metric("Spend on hold", f"${R[held].billed_total.sum():,.0f}")
            if labeled.any():
                L = R[labeled]; h = L.action == "HOLD_FOR_AUDIT"
                st.success(f"Check against ground-truth labels ({len(L)} labelled docs): caught {int((h & (L.label == 1)).sum())} of {int(L.label.sum())} fraud docs; "
                           f"{int((h & (L.label == 0)).sum())} false alarm(s) among {int((L.label == 0).sum())} honest docs.")

            with st.expander("Batch overview charts", expanded=False):
                a, b = st.columns(2)
                a.image(X.fig_batch_ranking(R, mf.threshold))
                hm = X.fig_batch_heatmap(R)
                if hm: b.image(hm)
                fc = X.fig_flag_counts(R)
                if fc: a.image(fc)
                bf = X.fig_benford(res["norm_docs"])
                if bf: b.image(bf)

            Q = R.sort_values("p_fraud", ascending=False).reset_index(drop=True)
            view = st.radio("Queue", ["All", "Held", "Approved"], horizontal=True, label_visibility="collapsed")
            if view == "Held": Q = Q[Q.action == "HOLD_FOR_AUDIT"].reset_index(drop=True)
            elif view == "Approved": Q = Q[Q.action == "AUTO_APPROVE"].reset_index(drop=True)
            left, right = st.columns([5, 7], gap="large")
            with left:
                cols = ["doc_id", "vendor_name", "billed_total", "p_fraud", "top_problem"]
                pick = pick_row(Q[cols + (["source_file"] if len(set(R.source_file)) > 1 else [])], "up_q", 620) if len(Q) else None
            with right:
                if pick: show_document(pick, R, res, inp)

            st.markdown("### Downloads")
            d1, d2, d3 = st.columns(3)
            d1.download_button("Results CSV", R.drop(columns=["llm_evidence"]).to_csv(index=False), "audit_results.csv", "text/csv", width="stretch")
            extracted = [d for d in res["norm_docs"] if d["doc_id"] in inp["reports"]]
            if extracted:
                d2.download_button("Extracted PDF/Word data (JSON)", json.dumps([{k: v for k, v in d.items() if not k.startswith("_") and k != "line_items"} | {"line_items": [{k: v for k, v in l.items() if not k.startswith("_")} for l in d["line_items"]]} for d in extracted], indent=1),
                                   "extracted_documents.json", "application/json", width="stretch", help="Re-upload this JSON to audit the same data again, or correct fields by hand first.")
            if d3.button("Build full HTML report", width="stretch"):
                st.session_state["report_html"] = X.build_html_report(R, res["norm_docs"], res["findings"], res["summaries"], inp["reports"], mf.threshold, mf, FEATURES)
            if st.session_state.get("report_html"):
                d3.download_button("Download HTML report", st.session_state["report_html"], "fraud_audit_report.html", "text/html", width="stretch")

# ---------- tab 2: corpus browser ----------
with tab_browse:
    c1, c2, c3 = st.columns(3)
    c1.metric("Documents", f"{len(F):,}"); c2.metric("Held for audit", f"{(F.action == 'HOLD_FOR_AUDIT').sum():,}"); c3.metric("Threshold", f"{mf.threshold:.2f}")
    view = st.radio("Corpus queue", ["Held for audit", "Auto-approved", "All"], horizontal=True, label_visibility="collapsed")
    q = F[F.action == "HOLD_FOR_AUDIT"] if view.startswith("Held") else F[F.action == "AUTO_APPROVE"] if view.startswith("Auto") else F
    q = q.sort_values("p_fraud", ascending=False).head(300).reset_index(drop=True)
    left, right = st.columns([5, 7], gap="large")
    with left:
        doc_id = pick_row(q[["doc_id", "doc_type", "billed_total", "p_fraud", "llm_violation_type"]], "br_q", 620)
    with right:
        row = F[F.doc_id == doc_id].iloc[0]; doc = docs[doc_id]; held = row.action == "HOLD_FOR_AUDIT"
        st.markdown(verdict_html(float(row.p_fraud), mf.threshold, held) + meta_html(doc["vendor_name"], doc_id, doc["doc_type"], doc["date"], doc["billed_total"], 0.0, doc["note"]), unsafe_allow_html=True)
        st.markdown(truth_html(row, held), unsafe_allow_html=True)
        st.write("**LLM evidence:**", row.llm_evidence); st.write("**Policy clauses cited:**", row.llm_citations or "-")
        g1, g2 = st.columns(2)
        g1.image(X.fig_reconciliation(doc)); g2.image(X.fig_signals(row.to_dict()))
        b, _ = X.fig_shap(mf, F[F.doc_id == doc_id], FEATURES)
        if b: st.image(b)
        with st.expander("Raw document JSON"): st.json({k: v for k, v in doc.items() if k != "line_items"} | {"line_items(first 5)": doc["line_items"][:5]})
        st.markdown(NOTE, unsafe_allow_html=True)

# ---------- tab 3: model performance ----------
with tab_perf:
    base = next((p for p in (C.OUT_DIR, ROOT / "sample_results") if (p / "results.json").exists()), None)
    if base is None:
        st.info("Run `python run_pipeline.py` to produce the benchmark results.")
    else:
        Rj = json.loads((base / "results.json").read_text())
        h, roi = Rj["benchmark"]["Hybrid Auditor"], Rj["roi"]
        st.caption(f"Results from `{base.name}/` - {Rj['corpus']['n_docs']:,} synthetic documents, {Rj.get('llm_backend', 'simulated')} LLM backend.")
        m = st.columns(5)
        m[0].metric("Precision", f"{h['precision']:.0%}"); m[1].metric("Recall", f"{h['recall']:.0%}"); m[2].metric("F1", f"{h['F1']:.2f}")
        m[3].metric("AUC", f"{h['AUC']:.3f}"); m[4].metric("False alarms", int(h["FP"]))
        a, b = st.columns([3, 2], gap="large")
        with a:
            st.markdown("### Benchmark")
            bt = pd.read_csv(base / "benchmark_table.csv", index_col=0)[["precision", "recall", "F1", "AUC", "FP"]]
            st.dataframe(bt, width="stretch", column_config={c: st.column_config.ProgressColumn(c, min_value=0.0, max_value=1.0, format="%.2f") for c in ["precision", "recall", "F1", "AUC"]})
        with b:
            st.markdown("### Recall by fraud typology")
            ty = pd.read_csv(base / "typology_recall.csv")
            st.dataframe(ty[["typology", "detected", "test_cases", "recall"]], hide_index=True, width="stretch",
                         column_config={"recall": st.column_config.ProgressColumn("Recall", min_value=0.0, max_value=1.0, format="%.2f")})
        r = st.columns(4)
        r[0].metric("Year-one net savings", f"${roi['year1_net_savings']:,.0f}"); r[1].metric("Year-one ROI", f"{roi['year1_roi_pct']:.0f}%")
        r[2].metric("Payback", f"{roi['payback_months']:.1f} months"); r[3].metric("Cleared automatically", f"{roi['auto_clear_pct']:.1f}%")
        st.markdown("### Figures")
        figs = [("fig_benchmark.png", "Method comparison"), ("fig_typology_roi.png", "Typology recall and ROI"), ("fig_benford.png", "Benford first-digit test"), ("fig_shap_summary.png", "SHAP signal importance")]
        g = st.columns(2)
        for i, (fn, cap) in enumerate([f for f in figs if (base / f[0]).exists()]): g[i % 2].image(str(base / fn), caption=cap)
