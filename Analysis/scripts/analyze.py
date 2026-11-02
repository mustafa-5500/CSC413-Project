"""Compute every statistic used by the report; dump JSON + CSV tables.

Run:  python Analysis/scripts/analyze.py
"""

from __future__ import annotations

import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402

import common as C  # noqa: E402

C.OUT.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------- load
records, diag = C.load_rows()
df = C.to_df(records)
df["label_name"] = df["label"].map(C.LABEL_NAME)
df["clean"] = df["text"].fillna("").str.strip()
# ~10k records quote the message field CSV-style; the other ~57k leave it bare.
n_quoted = int((df["clean"].str.startswith('"') & df["clean"].str.endswith('"') & (df["clean"].str.len() > 1)).sum())
df["clean"] = df["clean"].str.replace(r'^"(.*)"$', r"\1", regex=True).str.strip()
df["chars"] = df["clean"].str.len()
df["words"] = df["clean"].str.split().str.len().fillna(0).astype(int)
lab = df[df["label"].notna()].copy()

report: dict = {}
report["dataset"] = {
    "path": str(C.DATA_CSV.relative_to(C.ROOT)),
    "file_bytes": C.DATA_CSV.stat().st_size,
    "header": diag["header"],
    "physical_lines": diag["n_lines"],
    "blank_lines": diag["blank_lines"],
    "parsed_rows": int(len(df)),
    "labeled_rows": int(len(lab)),
    "malformed_rows": len(diag["malformed"]),
    "malformed_examples": diag["malformed"][:8],
    "rows_with_commas_in_text": int((df["text"].str.count(",") > 0).sum()),
    "parse_note": (
        "Messages are stored unquoted, so embedded commas break naive CSV parsing. "
        "Rows are split on the LAST comma, which is the label field."
    ),
}

# ------------------------------------------------------------------ quality
lab["text_norm"] = lab["clean"].str.lower().str.replace(r"\s+", " ", regex=True)
report["quality"] = {
    "empty_messages": int((lab["clean"].str.len() == 0).sum()),
    "whitespace_only": int(((lab["clean"].str.len() > 0) & (lab["clean"].str.split().str.len() == 0)).sum()),
    "duplicate_rows_exact": int(lab.duplicated(subset=["clean", "label"]).sum()),
    "duplicate_text_any_label": int(lab.duplicated(subset=["clean"]).sum()),
    "unique_texts": int(lab["clean"].nunique()),
    "unique_normalized_texts": int(lab["text_norm"].nunique()),
    "label_conflicts": int(
        lab.groupby("text_norm")["label"].nunique().gt(1).sum()
    ),
    "contains_non_ascii": int((~lab["clean"].str.isascii()).sum()),
    "contains_newline_or_tab": int(lab["clean"].str.contains(r"[\t\r]").sum()),
    "csv_quoted_records": n_quoted,
    "leading_stray_quote_after_unquote": int(lab["clean"].str.startswith('"').sum()),
}
# how much of the corpus is duplicated blocks
vc = lab["clean"].value_counts()
report["quality"]["messages_repeated_2plus"] = int((vc > 1).sum())
report["quality"]["rows_in_repeated_groups"] = int(vc[vc > 1].sum())
report["quality"]["max_repeat_count"] = int(vc.max())
report["quality"]["top_repeated"] = [
    {"text": t[:120], "count": int(c), "label": int(lab.loc[lab["clean"] == t, "label"].iloc[0])}
    for t, c in vc.head(8).items()
]

# ------------------------------------------------------------- class balance
counts = lab["label"].value_counts().sort_index()
report["balance"] = {
    "ham": int(counts.get(0, 0)),
    "spam": int(counts.get(1, 0)),
    "total": int(len(lab)),
    "spam_rate": float(counts.get(1, 0) / len(lab)),
    "imbalance_ratio": float(max(counts) / min(counts)),
}

# ------------------------------------------------------------------ lengths
length_stats = {}
for name, col in [("chars", "chars"), ("words", "words")]:
    length_stats[name] = {
        "ham": C.describe(lab.loc[lab["label"] == 0, col]),
        "spam": C.describe(lab.loc[lab["label"] == 1, col]),
        "all": C.describe(lab[col]),
    }
report["lengths"] = length_stats

# significance tests on length
u, z, p, rbc = C.mann_whitney(
    lab.loc[lab["label"] == 0, "chars"].astype(float),
    lab.loc[lab["label"] == 1, "chars"].astype(float),
)
report["lengths"]["mwu_chars"] = {"U": u, "z": z, "p": p, "rank_biserial": rbc}
u, z, p, rbc = C.mann_whitney(
    lab.loc[lab["label"] == 0, "words"].astype(float),
    lab.loc[lab["label"] == 1, "words"].astype(float),
)
report["lengths"]["mwu_words"] = {"U": u, "z": z, "p": p, "rank_biserial": rbc}

# histogram bins for characters (fixed 25-char bins, tail clipped)
BIN = 25
bins = list(range(0, 401, BIN)) + [10**9]
labels_b = [f"{b}-{b + BIN - 1}" for b in bins[:-2]] + ["400+"]
hist = {"bins": labels_b, "ham": [], "spam": []}
for i in range(len(bins) - 1):
    lo, hi = bins[i], bins[i + 1]
    m = (lab["chars"] >= lo) & (lab["chars"] < hi)
    hist["ham"].append(int((m & (lab["label"] == 0)).sum()))
    hist["spam"].append(int((m & (lab["label"] == 1)).sum()))
report["hist_chars"] = hist

bins_w = list(range(0, 101, 5)) + [10**9]
labels_w = [f"{b}-{b + 4}" for b in bins_w[:-2]] + ["100+"]
histw = {"bins": labels_w, "ham": [], "spam": []}
for i in range(len(bins_w) - 1):
    lo, hi = bins_w[i], bins_w[i + 1]
    m = (lab["words"] >= lo) & (lab["words"] < hi)
    histw["ham"].append(int((m & (lab["label"] == 0)).sum()))
    histw["spam"].append(int((m & (lab["label"] == 1)).sum()))
report["hist_words"] = histw

# SMS-length buckets (standard 160-char segments)
seg = []
for lo, hi, name in [(1, 160, "≤1 segment (1-160)"), (161, 320, "2 segments (161-320)"),
                     (321, 480, "3 segments (321-480)"), (481, 10**9, "4+ segments (481+)")]:
    m = (lab["chars"] >= lo) & (lab["chars"] <= hi)
    seg.append({
        "bucket": name,
        "ham": int((m & (lab["label"] == 0)).sum()),
        "spam": int((m & (lab["label"] == 1)).sum()),
        "total": int(m.sum()),
    })
report["segments"] = seg

# ---------------------------------------------------------------- features
feat_defs = {
    "contains_url": lambda s: s.str.contains(C.URL_RE, regex=True, na=False),
    "contains_number": lambda s: s.str.contains(C.NUMBER_RE, regex=True, na=False),
    "contains_phone": lambda s: s.str.contains(C.PHONE_RE, regex=True, na=False),
    "contains_email": lambda s: s.str.contains(C.EMAIL_RE, regex=True, na=False),
    "contains_money": lambda s: s.str.contains(C.MONEY_RE, regex=True, na=False),
    "contains_percent": lambda s: s.str.contains(C.PCT_RE, regex=True, na=False),
    "contains_emoji": lambda s: s.str.contains(C.EMOJI_RE, regex=True, na=False),
    "contains_exclaim": lambda s: s.str.contains("!", regex=False, na=False),
    "contains_question": lambda s: s.str.contains(r"\?", regex=True, na=False),
    "is_all_capsish": lambda s: s.str.count(r"[A-Z]") / s.str.count(r"[A-Za-z]").replace(0, pd.NA) > 0.5,
    "starts_with_hi/hello": lambda s: s.str.contains(r"^(?:hi|hello|hey|dear|good morning|good evening)\b", case=False, regex=True, na=False),
    "contains_lol/haha": lambda s: s.str.contains(r"\b(?:lol|haha+|hehe+|lmao|omg)\b", case=False, regex=True, na=False),
}
for kw, pat in C.KEYWORDS.items():
    feat_defs[f"kw:{kw}"] = (lambda pat: lambda s: s.str.contains(pat, case=False, regex=True, na=False))(pat)

feat_rows = []
for name, fn in feat_defs.items():
    try:
        col = fn(lab["clean"]).fillna(False).astype(bool)
    except Exception as exc:  # pragma: no cover
        print("feature failed:", name, exc)
        continue
    lab[f"f_{name}"] = col
    a = int((col & (lab["label"] == 1)).sum())          # spam with
    b = int((~col & (lab["label"] == 1)).sum())         # spam without
    c_ = int((col & (lab["label"] == 0)).sum())         # ham with
    d = int((~col & (lab["label"] == 0)).sum())         # ham without
    chi2, pv, phi = C.chi2_2x2(a, b, c_, d)
    rate_spam = a / max(a + b, 1)
    rate_ham = c_ / max(c_ + d, 1)
    feat_rows.append({
        "feature": name,
        "spam_with": a, "spam_rate": rate_spam,
        "ham_with": c_, "ham_rate": rate_ham,
        "delta_pp": 100 * (rate_spam - rate_ham),
        "odds_ratio": ((a + 0.5) / (b + 0.5)) / ((c_ + 0.5) / (d + 0.5)),
        "chi2": chi2, "p_value": pv, "phi": phi,
    })
feat_df = pd.DataFrame(feat_rows).sort_values("phi", key=lambda s: s.abs(), ascending=False)
feat_df.to_csv(C.OUT / "feature_prevalence.csv", index=False)
report["features"] = feat_df.to_dict(orient="records")

# -------------------------------------------------------------- vocabulary
STOP = set("""a an the and or but if of to in on at for with from by is are was were be been being
i you he she it we they me him her us them my your his its our their this that these those as
not no do does did so than then there here what which who whom when where why how all any both
each few more most other some such only own same too very can will just should now s t don im""".split())

tokens = {"ham": Counter(), "spam": Counter()}
for name, mask in [("ham", lab["label"] == 0), ("spam", lab["label"] == 1)]:
    for txt in lab.loc[mask, "clean"]:
        for tok in C.TOKEN_RE.findall(txt.lower()):
            tokens[name][tok] += 1

vocab = {
    "ham": len(tokens["ham"]), "spam": len(tokens["spam"]),
    "union": len(set(tokens["ham"]) | set(tokens["spam"])),
    "intersection": len(set(tokens["ham"]) & set(tokens["spam"])),
}
all_tok = tokens["ham"] + tokens["spam"]
vocab["total_tokens"] = sum(all_tok.values())
vocab["hapax"] = sum(1 for c in all_tok.values() if c == 1)
vocab["hapax_rate"] = vocab["hapax"] / max(len(all_tok), 1)
vocab["types"] = len(all_tok)
vocab["type_token_ratio"] = len(all_tok) / max(vocab["total_tokens"], 1)
vocab["mean_tokens_per_message"] = vocab["total_tokens"] / len(lab)
report["vocab"] = vocab

top = {}
for name in ("ham", "spam"):
    top[name] = [{"token": t, "count": c, "rate_per_msg": c / int((lab["label"] == (0 if name == "ham" else 1)).sum())}
                 for t, c in tokens[name].most_common(30)]
report["top_tokens"] = top

# Distinctive terms: log-odds ratio with an informative Dirichlet prior
# (Monroe, Colaresi & Quinn 2008).  Signed so that POSITIVE = more
# characteristic of SPAM.
n_h = int((lab["label"] == 0).sum())
n_s = int((lab["label"] == 1).sum())
tot_h = sum(tokens["ham"].values())
tot_s = sum(tokens["spam"].values())
alpha = 0.5
dist = []
for t in all_tok:
    yh, ys = tokens["ham"].get(t, 0), tokens["spam"].get(t, 0)
    if yh + ys < 5:
        continue
    ph = (yh + alpha) / (tot_h + 2 * alpha)
    ps = (ys + alpha) / (tot_s + 2 * alpha)
    delta = math.log(ps / (1 - ps)) - math.log(ph / (1 - ph))
    var = 1 / (ys + alpha) + 1 / (yh + alpha)
    dist.append({"token": t, "ham": yh, "spam": ys, "log_odds": delta,
                 "sigma": math.sqrt(var), "z": delta / math.sqrt(var)})
dist_df = pd.DataFrame(dist).sort_values("z")
dist_df.to_csv(C.OUT / "distinctive_terms.csv", index=False)
report["spam_terms"] = dist_df.tail(25).iloc[::-1].to_dict(orient="records")
report["ham_terms"] = dist_df.head(25).to_dict(orient="records")

# stopword-filtered top tokens (more interpretable)
tokens_ns = {"ham": Counter(), "spam": Counter()}
for name, mask in [("ham", lab["label"] == 0), ("spam", lab["label"] == 1)]:
    for txt in lab.loc[mask, "clean"]:
        for tok in C.TOKEN_RE.findall(txt.lower()):
            if tok not in STOP and len(tok) > 1:
                tokens_ns[name][tok] += 1
report["top_tokens_nostop"] = {
    k: [{"token": t, "count": c} for t, c in v.most_common(25)] for k, v in tokens_ns.items()
}

# --------------------------------------------------------------- extras
# 1. How separable are the classes on length alone?  AUC = U / (n1*n2).
n_h_ = int((lab["label"] == 0).sum())
n_s_ = int((lab["label"] == 1).sum())
auc_chars = 1 - report["lengths"]["mwu_chars"]["U"] / (n_h_ * n_s_)
auc_words = 1 - report["lengths"]["mwu_words"]["U"] / (n_h_ * n_s_)
report["lengths"]["auc_chars"] = auc_chars
report["lengths"]["auc_words"] = auc_words

# 2. SMS segmentation: what share fits in a single 160-char segment?
report["segments_summary"] = {
    "ham_le160": float((lab.loc[lab["label"] == 0, "chars"] <= 160).mean()),
    "spam_le160": float((lab.loc[lab["label"] == 1, "chars"] <= 160).mean()),
    "all_le160": float((lab["chars"] <= 160).mean()),
}

# 3. URLs: how many per message, and where do they sit?
#    Count links by scheme so a single "http://bit.ly/x" is not counted twice.
link_counts = lab["clean"].str.count(r"https?://")
any_link = link_counts > 0
report["urls"] = {
    "spam_msgs_with_link": int((any_link & (lab["label"] == 1)).sum()),
    "ham_msgs_with_link": int((any_link & (lab["label"] == 0)).sum()),
    "spam_msgs_with_2plus": int(((link_counts >= 2) & (lab["label"] == 1)).sum()),
    "ham_msgs_with_2plus": int(((link_counts >= 2) & (lab["label"] == 0)).sum()),
    "spam_url_in_last_third": float(
        (lab.loc[(lab["label"] == 1) & any_link, "clean"]
           .apply(lambda s: s.lower().rfind("http") > 0.66 * len(s))).mean()
    ),
    "shared_shorteners": {"bit.ly": int(lab["clean"].str.contains("bit.ly", case=False, regex=False).sum()),
                          "tinyurl": int(lab["clean"].str.contains("tinyurl", case=False, regex=False).sum()),
                          "goo.gl": int(lab["clean"].str.contains("goo.gl", case=False, regex=False).sum()),
                          "wa.me": int(lab["clean"].str.contains("wa.me", case=False, regex=False).sum())},
}

# 4. Digits: density and the "stripped numbers" artefact
report["digits"] = {
    "ham_mean_digit_ratio": float(
        (lab.loc[lab["label"] == 0, "clean"].str.count(r"\d") /
         lab.loc[lab["label"] == 0, "chars"].clip(lower=1)).mean()),
    "spam_mean_digit_ratio": float(
        (lab.loc[lab["label"] == 1, "clean"].str.count(r"\d") /
         lab.loc[lab["label"] == 1, "chars"].clip(lower=1)).mean()),
    "msgs_without_any_digit_ham": int((lab.loc[lab["label"] == 0, "clean"].str.count(r"\d") == 0).sum()),
    "msgs_without_any_digit_spam": int((lab.loc[lab["label"] == 1, "clean"].str.count(r"\d") == 0).sum()),
    # a token removed between two spaces leaves a double space
    "double_space_ham": int(lab.loc[lab["label"] == 0, "clean"].str.contains("  ").sum()),
    "double_space_spam": int(lab.loc[lab["label"] == 1, "clean"].str.contains("  ").sum()),
    "leading_stray_quote_ham": int(lab.loc[lab["label"] == 0, "clean"].str.startswith('"').sum()),
    "leading_stray_quote_spam": int(lab.loc[lab["label"] == 1, "clean"].str.startswith('"').sum()),
}

# 5. CDF points for the length chart (every 2% of mass)
cdfs = {}
for name, mask in [("ham", lab["label"] == 0), ("spam", lab["label"] == 1)]:
    xs = lab.loc[mask, "chars"].astype(float).sort_values().to_numpy()
    grid = list(range(0, 501, 5))
    import numpy as np
    cdfs[name] = [float(np.searchsorted(xs, g, side="right") / len(xs)) for g in grid]
cdfs["grid"] = list(range(0, 501, 5))
report["cdf"] = cdfs

# 6. Single-feature decision rules, as a floor for modelling work.
rules = {
    "mentions a URL or domain": lab["f_contains_url"].astype(bool),
    "longer than 100 characters": lab["chars"] > 100,
    "contains a digit": lab["f_contains_number"].astype(bool),
    "starts with hi/hello/dear": lab["f_starts_with_hi/hello"].astype(bool),
    "URL and longer than 100 chars": lab["f_contains_url"].astype(bool) & (lab["chars"] > 100),
}
rule_rows = []
for name, pred in rules.items():
    tp = int((pred & (lab["label"] == 1)).sum())
    fp = int((pred & (lab["label"] == 0)).sum())
    fn = int((~pred & (lab["label"] == 1)).sum())
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    rule_rows.append({"rule": name, "tp": tp, "fp": fp, "fn": fn,
                      "precision": prec, "recall": rec, "f1": f1,
                      "flagged_share": float(pred.mean())})
rules_df = pd.DataFrame(rule_rows).sort_values("f1", ascending=False)
rules_df.to_csv(C.OUT / "single_feature_rules.csv", index=False)
report["rules"] = rules_df.to_dict(orient="records")

# ---------------------------------------------------- per-class summary CSV
rows = []
for name, col in [("chars", "chars"), ("words", "words")]:
    for cls in ("ham", "spam", "all"):
        d = length_stats[name][cls]
        rows.append({"metric": name, "class": cls, **d})
pd.DataFrame(rows).to_csv(C.OUT / "length_stats.csv", index=False)

pd.DataFrame([
    {"class": "Ham", "count": report["balance"]["ham"],
     "share": 1 - report["balance"]["spam_rate"]},
    {"class": "Spam", "count": report["balance"]["spam"],
     "share": report["balance"]["spam_rate"]},
]).to_csv(C.OUT / "class_balance.csv", index=False)

# engineered feature table (useful downstream)
keep = ["line", "label", "label_name", "chars", "words"] + [c for c in lab.columns if c.startswith("f_")]
lab[keep].to_csv(C.OUT / "messages_with_features.csv", index=False)

(C.OUT / "summary.json").write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")

# ------------------------------------------------------------------- print
print(f"rows={len(lab)} ham={report['balance']['ham']} spam={report['balance']['spam']} "
      f"spam_rate={report['balance']['spam_rate']:.3f}")
print("chars  ham:", {k: round(v, 2) for k, v in length_stats['chars']['ham'].items()})
print("chars spam:", {k: round(v, 2) for k, v in length_stats['chars']['spam'].items()})
print("words  ham:", {k: round(v, 2) for k, v in length_stats['words']['ham'].items()})
print("words spam:", {k: round(v, 2) for k, v in length_stats['words']['spam'].items()})
print("mwu chars p=", report["lengths"]["mwu_chars"]["p"], "rbc=", round(report["lengths"]["mwu_chars"]["rank_biserial"], 3))
print("dupes:", report["quality"]["duplicate_rows_exact"], "unique:", report["quality"]["unique_texts"],
      "conflicts:", report["quality"]["label_conflicts"])
print("vocab:", vocab)
print("\ntop spam terms:", [t["token"] for t in report["spam_terms"][:15]])
print("top ham terms:", [t["token"] for t in report["ham_terms"][:15]])
print("\nfeatures by |phi|:")
print(feat_df[["feature", "spam_rate", "ham_rate", "odds_ratio", "phi"]].head(12).to_string(index=False))
print("\nwrote:", C.OUT)
