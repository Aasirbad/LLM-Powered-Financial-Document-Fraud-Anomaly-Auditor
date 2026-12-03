"""Quick sanity tests: python tests_smoke.py"""
from src.generate_corpus import generate_corpus, corpus_stats
from src.forensics import extract_symbolic_features, benford_stats, levenshtein
from src.meta_fusion import FEATURES
docs, master = generate_corpus(1000, 1); s = corpus_stats(docs)
assert s["n_docs"] == 1000 and s["n_fraud"] == 60
assert levenshtein("kitten", "sitting") == 3
F = extract_symbolic_features(docs, master); assert len(F) == 1000
assert len(FEATURES) == 22

# ---- PDF / Word ingestion
import tempfile
from pathlib import Path
import make_sample_files as M
from src.ingest import read_any
from src.parse_invoice import parse_document, parse_amount, parse_date
assert parse_amount("$1,234.50") == 1234.5 and parse_amount("(12.00)") == -12.0 and parse_date("3 Apr 2026") == "2026-04-03"
with tempfile.TemporaryDirectory() as td:
    td = Path(td); M.OUT = td; M.main()
    def parsed(n):
        r = read_any(n, (td / n).read_bytes()); return parse_document(r, master)
    d, rep = parsed("01_clean_invoice.pdf"); assert rep["confidence"] == 1.0 and not d["font_mismatch"] and not d["mask_overlay"]
    d, rep = parsed("06_edited_in_photoshop.pdf"); assert "photoshop" in d["pdf_producer"].lower() and d["font_mismatch"]
    d, rep = parsed("07_hidden_amount_under_box.pdf"); assert d["mask_overlay"]
    d, rep = parsed("11_tracked_changes.docx"); assert d["meta_tamper"]
    d, rep = parsed("12_total_does_not_add_up.pdf"); assert abs(d["billed_total"] - 1299.61) < 0.01
print("All smoke tests passed.")
