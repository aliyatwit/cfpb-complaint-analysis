"""Shared settings for the CFPB complaint RAG prototype."""
from pathlib import Path
import re

# ---------------------------------------------------------------
# Paths
# ---------------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)

DOWNLOADS = Path(r"C:\Users\yusuf\Downloads")
SOURCE_CSV = DOWNLOADS / "complaints1.csv"            # full narrative dataset
CACHE_DIR = DOWNLOADS / "cfpb_project_cache"
TEXT_SAMPLE_PKL = CACHE_DIR / "text_sample.pkl"        # BERTopic-labelled sample
TOPIC_INFO_PKL = CACHE_DIR / "topic_info_clean.pkl"

COMPLAINTS_PARQUET = DATA_DIR / "complaints.parquet"   # metadata + theme, no text
INDEX_META_PARQUET = DATA_DIR / "index_meta.parquet"   # retrievable narratives
INDEX_EMB_NPY = DATA_DIR / "index_embeddings.npy"
CLASSIFIER_PATH = DATA_DIR / "theme_classifier.joblib"
CLASSIFIER_REPORT = DATA_DIR / "classifier_report.txt"

# ---------------------------------------------------------------
# Scope
# ---------------------------------------------------------------
START_DATE = "2021-01-01"
END_DATE = "2024-07-31"          # last date in complaints1.csv
CREDIT_GROUP = "Credit Reporting"  # value of product_5 for credit reporting

# ---------------------------------------------------------------
# Models
# ---------------------------------------------------------------
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # same as BERTopic

# LLM that writes the answers: "hf", "claude", "openai" or "local".
# Override without editing code:  $env:LLM_PROVIDER = "claude"
import os as _os
LLM_PROVIDER = _os.getenv("LLM_PROVIDER", "local")

# "hf": an open model downloaded from Hugging Face and run inside this app (CPU).
# Llama alternative (needs HF login + Meta license): "meta-llama/Llama-3.2-3B-Instruct"
HF_MODEL = _os.getenv("HF_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
HF_MAX_NEW_TOKENS = int(_os.getenv("HF_MAX_NEW_TOKENS", "320"))

CLAUDE_MODEL = _os.getenv("CLAUDE_MODEL", "claude-opus-5-5")
CLAUDE_EFFORT = _os.getenv("CLAUDE_EFFORT", "low")   # short grounded answers need little reasoning
OPENAI_MODEL = _os.getenv("OPENAI_MODEL", "gpt-4o-mini")  # set to any chat model your key can use

# Local: LM Studio = http://localhost:1234/v1 ; Ollama = http://localhost:11434/v1
LOCAL_BASE_URL = _os.getenv("LOCAL_BASE_URL", "http://localhost:1234/v1")
LOCAL_MODEL = _os.getenv("LOCAL_MODEL") or None    # None = first loaded model, e.g. "llama3.1:8b" on Ollama

CONFIDENCE_THRESHOLD = 0.45                 # below this -> "Unclassified"

# ---------------------------------------------------------------
# Themes: BERTopic topics are mapped to themes by keywords in the
# topic name (topic IDs change between BERTopic runs, names don't
# change much). First matching rule wins.
# ---------------------------------------------------------------
THEME_RULES = [
    ("Identity theft & fraudulent accounts", r"identity|theft|fraudulent|federal trade"),
    ("Unauthorized credit inquiries", r"inquir"),
    ("Late payments", r"\blate\b|late_"),
    ("Incorrect personal information", r"address|belong"),
    ("Debt collection & validation", r"debt|collection|validat"),
    ("Bankruptcy & public records", r"bankruptcy|public"),
    ("Legal-template dispute letters", r"1681|609|611|fcra|usc|section|violat|accordance|"
                                       r"statute|consumer report|reporting agency|reinvestigation|law"),
    ("Bureau account disputes", r"equifax|experian|transunion"),
]
OTHER_THEME = "Other credit-report problems"
UNCLASSIFIED = "Unclassified"

THEMES = [name for name, _ in THEME_RULES] + [OTHER_THEME]

# Words a user might type -> theme
THEME_SYNONYMS = {
    "Identity theft & fraudulent accounts": ["identity", "theft", "stolen identity", "fraud", "fraudulent", "id theft"],
    "Unauthorized credit inquiries": ["inquiry", "inquiries", "inquires", "hard pull", "hard inquiry"],
    "Late payments": ["late payment", "late payments", "late", "missed payment", "past due"],
    "Incorrect personal information": ["address", "personal information", "wrong name", "not mine", "mixed file"],
    "Debt collection & validation": ["debt", "collection", "collector", "validation", "validate"],
    "Bankruptcy & public records": ["bankruptcy", "public record", "judgment"],
    "Legal-template dispute letters": ["template", "fcra", "1681", "section 609", "609", "legal letter", "credit repair"],
    "Bureau account disputes": ["dispute", "disputes", "bureau"],
}

PRODUCT_SYNONYMS = {
    "Credit Reporting": ["credit report", "credit reporting", "credit bureau", "credit score"],
    "Debt Collection": ["debt collection", "debt collector", "collection agency"],
    "Loans": ["loan", "loans", "mortgage", "student loan", "auto loan"],
    "Credit Card Services": ["credit card", "prepaid card"],
    "Bank Accounts and Services": ["bank account", "checking", "savings", "bank"],
}

COMPANY_ALIASES = {
    "EQUIFAX, INC.": ["equifax"],
    "Experian Information Solutions Inc.": ["experian"],
    "TRANSUNION INTERMEDIATE HOLDINGS, INC.": ["transunion", "trans union"],
    "CAPITAL ONE FINANCIAL CORPORATION": ["capital one"],
    "JPMORGAN CHASE & CO.": ["chase", "jpmorgan"],
    "BANK OF AMERICA, NATIONAL ASSOCIATION": ["bank of america"],
    "WELLS FARGO & COMPANY": ["wells fargo"],
    "CITIBANK, N.A.": ["citibank", "citi"],
    "SYNCHRONY FINANCIAL": ["synchrony"],
    "Navient Solutions, LLC.": ["navient"],
}


def patch_transformers():
    """The installed torchaudio (2.11) does not match torch (2.15), and
    transformers tries to import it. Audio is not needed here, so tell
    transformers torchaudio is unavailable before loading any model."""
    import transformers.utils as tu
    import transformers.utils.import_utils as iu
    iu.is_torchaudio_available = lambda: False
    tu.is_torchaudio_available = lambda: False


def load_encoder():
    """Load the sentence-transformer used for retrieval."""
    patch_transformers()
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBEDDING_MODEL)


def topic_name_to_theme(name: str) -> str:
    """Map a BERTopic topic name such as '5_theft_identity_...' to a theme."""
    text = str(name).lower()
    for theme, pattern in THEME_RULES:
        if re.search(pattern, text):
            return theme
    return OTHER_THEME


_BOILERPLATE = [
    r"in accordance with the fair credit reporting act",
    r"15\s*u\.?s\.?c\.?\s*1681\s*section\s*602\s*a\.?\s*states?\s*i\s*have\s*the\s*right\s*to\s*privacy\.?",
]


def clean_text(text: str) -> str:
    """Light cleaning used for both training and prediction."""
    text = str(text).lower()
    for pattern in _BOILERPLATE:
        text = re.sub(pattern, " ", text)
    text = re.sub(r"x{2,}", " ", text)            # CFPB redaction marks
    text = re.sub(r"\{\$[\d,\.]+\}", " amount ", text)
    text = re.sub(r"[^a-z0-9 ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()
