"""Privacy-by-design helpers: PII scrubbing, keyed pseudonymisation, small-cell suppression.

Note the legal distinction (UK GDPR, ICO guidance):
  * pseudonymised data (a hashed handle) is still personal data, because
    whoever holds the key can re-identify people;
  * only aggregates that cannot be linked back to a person, here daily
    counts with small cells suppressed, are treated as anonymous.
"""
import hashlib
import hmac
import os
import re

PATTERNS = [
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b")),
    ("URL", re.compile(r"\b(?:https?://|www\.|bit\.ly/)\S+", re.I)),
    ("PHONE", re.compile(r"(?<!\d)(?:\+44\s?7\d{3}|07\d{3})\s?\d{3}\s?\d{3}(?!\d)")),
    ("USER", re.compile(r"(?<!\w)@\w{2,30}")),
]


def scrub(text: str) -> str:
    """Replace emails, URLs, UK mobile numbers and @mentions with placeholders."""
    for tag, pat in PATTERNS:
        text = pat.sub(f"<{tag}>", text)
    return text


def find_pii(text: str):
    return [tag for tag, pat in PATTERNS if pat.search(text)]


def pseudonymise(handle: str, key: bytes | None = None) -> str:
    """Keyed HMAC-SHA256 of an account handle.

    A plain unsalted hash of a handle can be reversed by hashing a list of known
    handles, so a secret key is used. The key would live in a secrets manager,
    away from the data; here it comes from an environment variable with a
    demo default.
    """
    key = key or os.environ.get("FANSENT_PSEUDO_KEY", "demo-key-change-me").encode()
    return "u_" + hmac.new(key, handle.lower().encode(), hashlib.sha256).hexdigest()[:16]


def suppress_small_cells(df, count_col, min_count=10, cols=None):
    """Blank out aggregate values computed from fewer than `min_count` distinct users."""
    df = df.copy()
    small = df[count_col] < min_count
    for c in cols or [c for c in df.columns if c != count_col]:
        if df[c].dtype.kind in "fc":
            df.loc[small, c] = float("nan")
    df["suppressed"] = small
    return df
