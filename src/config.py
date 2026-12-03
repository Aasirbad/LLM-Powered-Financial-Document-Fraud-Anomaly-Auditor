"""Central configuration for the LLM-Powered Financial Document Fraud & Anomaly Auditor."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
DATA_DIR.mkdir(exist_ok=True)
OUT_DIR.mkdir(exist_ok=True)

SEED = 42

# ---- Corpus (Chapter 4) -------------------------------------------------
N_DOCS = 10_000
FRAUD_RATE = 0.06
DOC_TYPE_MIX = {"Invoice": 0.52, "PO": 0.23, "T&E": 0.15, "Statement": 0.10}
FRAUD_MIX = {"F1": 0.25, "F2": 0.20, "F3": 0.1833, "F4": 0.1417, "F5": 0.125, "F6": 0.10}
FRAUD_NAMES = {
    "F1": "Duplicate / Split Invoicing",
    "F2": "Phantom Vendor / Shell Entity",
    "F3": "Arithmetic & Price Inflation",
    "F4": "PDF Metadata & Tampering",
    "F5": "Policy Semantic Violations",
    "F6": "Benford / Round Fabrication",
}
N_VENDORS = 300
N_EMPLOYEES = 400
APPROVAL_LIMIT = 5_000.0       # manager sign-off threshold
DIRECTOR_LIMIT = 10_000.0
MATH_TOLERANCE = 0.02          # $0.02 rounding tolerance
SPLIT_WINDOW_DAYS = 7
LEAKAGE_RATE = 0.30            # avg overbilling / fabrication share of a fraudulent doc

# ---- Splits ---------------------------------------------------------------
TRAIN_FRAC, VAL_FRAC, TEST_FRAC = 0.70, 0.10, 0.20

# ---- RAG / LLM ------------------------------------------------------------
TOP_K = 5
LLM_BACKEND_DEFAULT = "simulated"       # "simulated" (offline) | "anthropic" (real API)
ANTHROPIC_MODEL = "claude-sonnet-5-5"   # change if your account uses a different model id
LLM_TEMPERATURE = 0.0

# ---- Meta-fusion -------------------------------------------------------------
THRESHOLD_MODE = "tune"     # "tune" = best-F1 on validation set, or "fixed"
FIXED_THRESHOLD = 0.62      # tau from the report (used if THRESHOLD_MODE == "fixed")

# ---- ROI model (Chapter 6.5) ---------------------------------------------
ROI = dict(
    auditor_cost_per_doc=45.0,        # 36 min @ $75/hr
    llm_cost_per_doc=0.18,
    cloud_monthly=1_200.0,
    setup_cost=65_000.0,
    ongoing_annual_cost=45_000.0,     # Year-2+ run cost
)
