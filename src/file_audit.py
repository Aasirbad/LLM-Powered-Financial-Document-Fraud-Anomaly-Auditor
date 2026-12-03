"""One entry point for the web app and the command line: files (JSON / JSONL / PDF / DOCX) -> audited, explained results."""
from __future__ import annotations
import json, os, re
import pandas as pd
from .audit_batch import validate, audit_documents, DEFAULTS
from .explain import build_findings, summary_text, top_drivers
from .ingest import read_any
from .meta_fusion import FEATURES
from .parse_invoice import parse_document

DOC_EXTS = {".pdf", ".docx", ".doc"}
JSON_EXTS = {".json", ".jsonl"}
SUPPORTED = ["json", "jsonl", "pdf", "docx"]


def parse_json_text(raw: str) -> list[dict]:
    raw = raw.strip()
    if raw.startswith("["): docs = json.loads(raw)
    else:
        try: docs = json.loads(raw)                                  # a single JSON object
        except json.JSONDecodeError: docs = [json.loads(l) for l in raw.splitlines() if l.strip()]   # JSON Lines
    return [docs] if isinstance(docs, dict) else docs


def load_inputs(files: list[tuple[str, bytes]], master, strict: bool = False):
    """files: [(filename, bytes)]. Returns dict(docs, reports, labeled, problems)."""
    docs, reports, labeled, problems, used = [], {}, set(), [], set()

    def unique(i):
        base, k = str(i), 2
        while i in used: i = f"{base}_{k}"; k += 1
        used.add(i); return i

    for name, data in files:
        ext = os.path.splitext(name)[1].lower()
        try:
            if ext in JSON_EXTS:
                items = parse_json_text(data.decode("utf-8-sig"))
                errs = validate(items)
                if errs: problems.append((name, " ".join(errs[:5]))); continue
                for d in items:
                    if "label" in d: labeled.add(d["doc_id"])
                    d["_source"] = name; used.add(d["doc_id"]); docs.append(d)
            else:
                raw = read_any(name, data)
                doc, rep = parse_document(raw, master, strict=strict)
                doc["doc_id"] = unique(doc["doc_id"]); rep["doc_id"] = doc["doc_id"]
                reports[doc["doc_id"]] = rep
                if not rep["auditable"]:
                    problems.append((name, "Could not find a total or any line items, so there is nothing to audit. " + " ".join(rep["notes"][:2]))); continue
                docs.append(doc)
        except Exception as e:
            problems.append((name, f"{type(e).__name__}: {e}"))
    # ids from JSON files must be unique across files too
    seen = set()
    for d in docs:
        if d["doc_id"] in seen: problems.append((d.get("_source", "?"), f"Duplicate doc_id {d['doc_id']} across files")); d["doc_id"] += "_dup"
        seen.add(d["doc_id"])
    return dict(docs=docs, reports=reports, labeled=labeled, problems=problems)


def run_audit(docs, master, mf, reports=None):
    """Audit + explain. Returns dict(R, norm_docs, findings, summaries, contrib)."""
    reports = reports or {}
    R = audit_documents(docs, master, mf)
    norm = [{**DEFAULTS, **d} for d in sorted(docs, key=lambda d: (d["date"], d["doc_id"]))]
    by_id = {d["doc_id"]: d for d in norm}
    try:
        sv = mf.shap_values(R[FEATURES]); contrib = {i: pd.Series(sv[k], index=FEATURES) for k, i in enumerate(R.doc_id)}
    except Exception:
        contrib = {}
    findings, summaries = {}, {}
    for row in R.to_dict("records"):
        i = row["doc_id"]
        findings[i] = build_findings(by_id[i], row, norm, master, reports.get(i))
        summaries[i] = summary_text(by_id[i], row, findings[i], mf.threshold, top_drivers(contrib[i]) if i in contrib else None)
    return dict(R=R, norm_docs=norm, findings=findings, summaries=summaries, contrib=contrib)
