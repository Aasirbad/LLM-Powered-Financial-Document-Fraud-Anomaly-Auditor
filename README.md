# LLM-Powered Financial Document Fraud & Anomaly Auditor

Runnable implementation of the M.Tech project report (Neuro-Symbolic hybrid: deterministic forensics + RAG-LLM + calibrated LightGBM + SHAP).

## New review console (redesigned UI)
`app.py` now has a sidebar for uploads, a **Review queue** (risk-bar list + verdict, problems, charts, file-read and technical tabs for the selected document), a **Corpus browser**, and a **Model performance** tab (benchmark, typology recall, ROI, figures). The theme is in `.streamlit/config.toml` and the CSS at the top of `app.py`. Needs `streamlit>=1.50` (`pip install -r requirements.txt`).

## Run in Visual Studio Code (Windows)
1. Install **Python 3.10 – 3.12** (tick *Add python.exe to PATH*) and **VS Code** with the *Python* extension.
2. Unzip, then in VS Code: **File → Open Folder…** → select `fraud_auditor`.
3. Open a terminal: **Terminal → New Terminal** (PowerShell) and run:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1        # if blocked: Set-ExecutionPolicy -Scope Process Bypass
   pip install -r requirements.txt
   ```
   macOS/Linux: `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`
4. `Ctrl+Shift+P` → **Python: Select Interpreter** → choose `.venv`.
5. Sanity check: `python tests_smoke.py`
6. Run everything (about 20–60 s): `python run_pipeline.py`   (quick: `--n-docs 2000`)
7. Review console: `streamlit run app.py` (opens http://localhost:8501)
8. In the web page, open the tab **Audit uploaded documents**. Upload **PDF, Word (.docx), JSON or JSONL** files (several at once is fine),
   or click **Load demo JSON** / **Load sample PDF + Word files**. Compare the JSON demo with `demo_data/ANSWER_KEY.md`.

> Already installed the project before? Run `pip install -r requirements.txt` again: PDF/Word upload needs `pypdf`, `pdfplumber`, `python-docx`.
> No need to re-run `run_pipeline.py` unless you want to retrain.

## Auditing PDF and Word files
Each file is read (text, tables, metadata), converted to the invoice schema, then scored by the same hybrid model as JSON input.
For every document the console shows:
* **Verdict and plain-language summary** - held / approved, probability, the main problems, estimated unsupported amount.
* **Problems found** - each forensic flag explained with the actual numbers (e.g. billed $1,299.61 but lines add up to $819.61), evidence and the policy clause.
* **Charts** - risk vs threshold, total reconciliation, billed vs contract price, AI reviewer scores, SHAP drivers; batch ranking, check heatmap, check counts, Benford test.
* **What was read from the file** - every extracted field marked found / assumed / missing, so you can see what the audit is based on.
* **Downloads** - results CSV, a self-contained HTML report (open it, or print it to PDF), and the extracted data as JSON (re-uploadable, editable).

What is detected from the files themselves: PDF producer/creator (Photoshop, GIMP, online editors), a different font on one amount, text hidden under a box or
printed on top of other text, scanned PDFs (OCR), Word tracked changes / deleted numbers / hidden text, plus all arithmetic, duplicate, split, price, vendor and policy checks.
Contract prices come from the vendor master data (`data/master_data.json`); vendors not found there are not penalised unless you tick **Strict vendor check**.

`demo_data/sample_files/` holds 11 ready-made PDF/Word invoices (clean ones, and ones with a wrong total, inflated prices, a phantom vendor, Photoshop editing,
a hidden amount, split invoicing...). Regenerate them with `python make_sample_files.py`.
Command line: `python audit_files.py demo_data/sample_files/*.pdf --out outputs/audit_report.html`.

**Limits:** extraction is rule-based and works best on invoices that have labels such as *Invoice No, Date, Vendor, Tax ID, IBAN, Subtotal, Tax, Total* and a line-item table.
Dates like 03/04/2026 are read day-first (change `DAY_FIRST` in `src/parse_invoice.py`). Scanned files need Tesseract installed (https://github.com/tesseract-ocr/tesseract) and are less reliable.
Old `.doc` files must be saved as `.docx`. Always check the *What was read from the file* tab before trusting a result.

## Demo data (`demo_data/`)
* `demo_documents.json` - 35 curated documents: honest ones, 'hard' honest ones (authorised rush/dinner wording, approved price change,
  scanner font artefact) and fraud examples of each type F1-F6, with ground-truth labels so the app scores itself.
* `ANSWER_KEY.md` - what each document is supposed to be. (`python make_demo_data.py` regenerates all of it.)
* `blank_template.json` - one clean invoice; edit it to test your own cases (e.g. change `billed_total` so it no longer matches the lines,
  set `pdf_producer` to `Adobe Photoshop`, set `vendor_iban` to an employee IBAN from `data/master_data.json`, or write a note like
  `Spa weekend resort, verbal approval`).
* Required fields: doc_id, doc_type, vendor_id, vendor_name, vendor_tax_id, vendor_iban, vendor_address, invoice_number, date (YYYY-MM-DD),
  line_items[{item_code, description, qty, unit_price, contract_price}], tax, billed_total, note. Others are optional.
* Duplicate and split-invoice checks need history: include the earlier related invoices in the same file.
* Run `python run_pipeline.py` BEFORE using the web app (it trains the model the app loads).

You can also press **F5** and pick a launch configuration (full / quick / Streamlit).

## What gets produced (`outputs/`)
`results.json` (all metrics, Benford stats, ROI), `benchmark_table.csv`, `typology_recall.csv`, `split_table.csv`,
`fig_benford.png`, `fig_benchmark.png`, `fig_typology_roi.png`, `fig_shap_summary.png`, `meta_model.joblib`.
`data/` holds the generated corpus, features and LLM audits.

## Project layout
| File | Report section |
|---|---|
| `src/generate_corpus.py` | Ch. 4 synthetic corpus, six fraud typologies F1–F6 |
| `src/forensics.py` | Ch. 3.2 arithmetic, split/duplicate (Levenshtein), vendor graph, Benford, metadata |
| `src/rag.py`, `src/policies.py` | Ch. 3.3 stage 1 policy retrieval (top-k=5, cosine) |
| `src/llm_auditor.py` | Ch. 3.3 stage 2 LLM auditor: offline simulator **or** real Claude API |
| `src/meta_fusion.py` | Ch. 3.3 stage 3 22-signal LightGBM, isotonic calibration, SHAP, SMOTE-Tomek (train only) |
| `src/baselines.py` | Legacy ERP rules, TF-IDF+RF (Zero-shot & RAG-LLM come from the auditor) |
| `src/evaluation.py` | Metrics, per-typology recall, ROI model, figures |
| `src/ingest.py`, `src/parse_invoice.py` | PDF / Word reading, tamper signals, field extraction |
| `src/explain.py`, `src/file_audit.py` | Plain-language findings, charts, HTML report; one entry point for app and CLI |
| `run_pipeline.py`, `app.py`, `audit_files.py` | End-to-end driver, Streamlit review console, command-line file audit |

## Using a real LLM (optional, costs money)
```powershell
pip install anthropic
$env:ANTHROPIC_API_KEY = "sk-ant-..."
python run_pipeline.py --llm anthropic --n-docs 600
```
Calls use temperature 0, JSON-only output, treat invoice text as untrusted data, are cached in `data/llm_cache.jsonl`,
and fall back to the simulator on errors. Change the model in `src/config.py` (`ANTHROPIC_MODEL`).

## Important notes
* Everything is **synthetic**; results are computed live by this code and will not exactly equal the numbers in the PDF report.
  Update the report tables from `outputs/results.json` before submission.
* The default "LLM" is a deterministic simulator (no key needed). Zero-shot vs RAG-LLM differences come from whether policy/rate-card
  retrieval is available to it. Use `--llm anthropic` to replace it with a real model.
* Tune everything (thresholds, costs, fraud mix, seed) in `src/config.py`.
