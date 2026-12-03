"""Command-line audit of PDF / Word / JSON / JSONL files -> console summary + HTML report.

    python audit_files.py demo_data/sample_files/*.pdf demo_data/sample_files/*.docx --out outputs/audit_report.html
Run `python run_pipeline.py` first (it trains the model this script loads).
"""
import argparse, sys
from pathlib import Path
from src import config as C
from src.generate_corpus import load_corpus
from src.meta_fusion import MetaFusion, FEATURES
from src.file_audit import load_inputs, run_audit
from src.explain import build_html_report


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("files", nargs="+"); ap.add_argument("--out", default=str(C.OUT_DIR / "audit_report.html"))
    ap.add_argument("--strict", action="store_true", help="treat vendors that are not in the master data as unregistered")
    a = ap.parse_args()
    try: _, master = load_corpus(); mf = MetaFusion.load()
    except Exception as e: sys.exit(f"Run `python run_pipeline.py` first. ({e})")
    inp = load_inputs([(Path(f).name, Path(f).read_bytes()) for f in a.files], master, a.strict)
    for n, msg in inp["problems"]: print(f"[skipped] {n}: {msg}")
    if not inp["docs"]: sys.exit("Nothing to audit.")
    res = run_audit(inp["docs"], master, mf, inp["reports"]); R = res["R"]
    for _, r in R.sort_values("p_fraud", ascending=False).iterrows(): print(f"{r.action:15s} {r.p_fraud:5.0%}  {res['summaries'][r.doc_id]}")
    html = build_html_report(R, res["norm_docs"], res["findings"], res["summaries"], inp["reports"], mf.threshold, mf, FEATURES)
    Path(a.out).write_text(html, encoding="utf-8"); print("Report written to", a.out)


if __name__ == "__main__":
    main()
