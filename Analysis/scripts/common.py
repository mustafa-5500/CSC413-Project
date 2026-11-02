"""Loading and shared helpers for the SuperSMS dataset analysis.

The corpus ships as a two-column CSV (SMSes,Labels) but the message text is
*not* quoted, so thousands of messages contain raw commas.  Parsing with a
naive CSV reader would silently shift columns.  The label is always the final
comma-separated field, so we split from the right instead.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # .../Project
DATA_CSV = ROOT / "Data" / "SuperSMS" / "Data" / "super_sms_dataset.csv"
OUT = ROOT / "Analysis" / "outputs"
FIG = OUT / "figures"

VALID_LABELS = {"0", "1"}
LABEL_NAME = {0: "Ham", 1: "Spam"}

URL_RE = re.compile(r"(?:https?://|www\.|\b[a-z0-9-]+\.(?:com|net|org|in|ly|me|co|pk|uk|info|biz|link|xyz|top|site|online|app)\b)", re.I)
PHONE_RE = re.compile(r"(?:\+?\d[\d\s\-()]{7,}\d)")
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
MONEY_RE = re.compile(r"(?:rs\.?|inr|usd|\$|£|€|pkr|\u20b9)\s?\d|\d+\s?(?:rs\.?|/-|/=)", re.I)
PCT_RE = re.compile(r"\d\s?%")
NUMBER_RE = re.compile(r"\d")
EMOJI_RE = re.compile(
    "[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF\u2b00-\u2bff]"
)
TOKEN_RE = re.compile(r"[a-z][a-z'\-]*")

# Marketing / smishing vocabulary we want to profile explicitly.
KEYWORDS = {
    "free": r"\bfree\b",
    "win/winner": r"\bwin(ner|ning)?\b",
    "prize/award": r"\b(prize|award)\b",
    "congrat/lucky": r"\b(congrat\w*|lucky)\b",
    "claim": r"\bclaim\b",
    "urgent": r"\burgent\w*\b",
    "offer/discount": r"\b(offer|discount|deal)\b",
    "click/link": r"\b(click|tap|link)\b",
    "call/contact": r"\b(call|dial|contact|whatsapp)\b",
    "reply/txt/stop": r"\b(reply|txt|text|stop|unsub\w*)\b",
    "subscription": r"\b(subscrib\w*|subscription)\b",
    "valid/today": r"\b(valid|today|tonight|last date|expir\w*)\b",
}


def load_rows(path: Path = DATA_CSV):
    """Return (records, diagnostics).

    Each record is a dict with keys: line, text, label (0/1 or None), issue.
    """
    raw = path.read_bytes().decode("utf-8", errors="replace")
    lines = raw.replace("\r\n", "\n").split("\n")
    header, body = lines[0].strip(), lines[1:]
    records, diagnostics = [], {"malformed": [], "blank_lines": 0}

    for i, line in enumerate(body, start=2):
        if line.strip() == "":
            diagnostics["blank_lines"] += 1
            continue
        idx = line.rfind(",")
        label, text = None, line
        if idx >= 0 and line[idx + 1:].strip() in VALID_LABELS:
            label = int(line[idx + 1:].strip())
            text = line[:idx]
        else:
            diagnostics["malformed"].append({"line": i, "raw": line[:200]})
        records.append({"line": i, "text": text, "label": label})

    diagnostics["header"] = header
    diagnostics["n_lines"] = len(body)
    return records, diagnostics


def to_df(records):
    import pandas as pd  # local import keeps helper usable without pandas

    df = pd.DataFrame(records)
    df["text"] = df["text"].astype("string")
    df["label"] = df["label"].astype("Int64")
    return df


# ---------------------------------------------------------------- statistics

def describe(values) -> dict:
    """Descriptive statistics without scipy."""
    xs = sorted(float(v) for v in values)
    n = len(xs)
    if n == 0:
        return {}
    mean = sum(xs) / n
    var = sum((x - mean) ** 2 for x in xs) / (n - 1) if n > 1 else 0.0

    def q(p):
        if n == 1:
            return xs[0]
        pos = (n - 1) * p
        lo, hi = math.floor(pos), math.ceil(pos)
        return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)

    return {
        "count": n,
        "mean": mean,
        "std": math.sqrt(var),
        "min": xs[0],
        "p05": q(0.05), "p25": q(0.25), "median": q(0.50),
        "p75": q(0.75), "p95": q(0.95), "p99": q(0.99),
        "max": xs[-1],
    }


def mann_whitney(x, y):
    """Mann-Whitney U with normal approximation and tie correction.

    Returns (U, z, p_two_sided, rank_biserial_effect_size).
    """
    n1, n2 = len(x), len(y)
    pooled = [(v, 0) for v in x] + [(v, 1) for v in y]
    pooled.sort(key=lambda t: t[0])
    ranks = [0.0] * len(pooled)
    tie_term, i = 0.0, 0
    while i < len(pooled):
        j = i
        while j + 1 < len(pooled) and pooled[j + 1][0] == pooled[i][0]:
            j += 1
        avg = (i + j) / 2 + 1
        t = j - i + 1
        for k in range(i, j + 1):
            ranks[k] = avg
        if t > 1:
            tie_term += t ** 3 - t
        i = j + 1

    r1 = sum(r for r, (_, g) in zip(ranks, pooled) if g == 0)
    u1 = r1 - n1 * (n1 + 1) / 2
    u2 = n1 * n2 - u1
    mu = n1 * n2 / 2
    n = n1 + n2
    sigma = math.sqrt(n1 * n2 / 12 * ((n + 1) - tie_term / (n * (n - 1))))
    z = (u1 - mu) / sigma if sigma else 0.0
    p = math.erfc(abs(z) / math.sqrt(2))
    # rank-biserial correlation as effect size
    rbc = 1 - (2 * min(u1, u2)) / (n1 * n2)
    return u1, z, p, rbc


def chi2_2x2(a, b, c, d):
    """Chi-square test (df=1) on a 2x2 table; returns (chi2, p, phi)."""
    n = a + b + c + d
    if n == 0:
        return 0.0, 1.0, 0.0
    num = (a * d - b * c) ** 2 * n
    den = (a + b) * (c + d) * (a + c) * (b + d)
    if den == 0:
        return 0.0, 1.0, 0.0
    chi2 = num / den
    p = math.erfc(math.sqrt(chi2 / 2))
    phi = (a * d - b * c) / math.sqrt(den)
    return chi2, p, phi


def fmt(x, nd=1):
    if isinstance(x, float):
        if x != x or x in (float("inf"), float("-inf")):
            return "—"
        return f"{x:,.{nd}f}"
    return f"{x:,}"
