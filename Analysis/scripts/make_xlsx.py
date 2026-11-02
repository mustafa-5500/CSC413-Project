"""Write the companion Excel workbook of analysis tables."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common as C  # noqa: E402

S = json.loads((C.OUT / "summary.json").read_text(encoding="utf-8"))
B, Q, L = S["balance"], S["quality"], S["lengths"]

out = C.ROOT / "Analysis" / "SuperSMS_EDA_tables.xlsx"

# ----------------------------------------------------------------- overview
overview = pd.DataFrame([
    ("Source file", S["dataset"]["path"]),
    ("Labelled messages", B["total"]),
    ("Ham (label 0)", B["ham"]),
    ("Spam (label 1)", B["spam"]),
    ("Spam rate", B["spam_rate"]),
    ("Imbalance ratio (ham : spam)", B["imbalance_ratio"]),
    ("Majority-class baseline accuracy", max(B["ham"], B["spam"]) / B["total"]),
    ("", ""),
    ("Mean characters — ham", L["chars"]["ham"]["mean"]),
    ("Mean characters — spam", L["chars"]["spam"]["mean"]),
    ("Median characters — ham", L["chars"]["ham"]["median"]),
    ("Median characters — spam", L["chars"]["spam"]["median"]),
    ("Mean words — ham", L["words"]["ham"]["mean"]),
    ("Mean words — spam", L["words"]["spam"]["mean"]),
    ("AUC of character length alone", L["auc_chars"]),
    ("Mann–Whitney p (characters)", "< 1e-300"),
    ("Rank-biserial effect size", L["mwu_chars"]["rank_biserial"]),
    ("", ""),
    ("Distinct token types", S["vocab"]["types"]),
    ("Token instances", S["vocab"]["total_tokens"]),
    ("Types appearing once", S["vocab"]["hapax"]),
    ("Type/token ratio", S["vocab"]["type_token_ratio"]),
    ("", ""),
    ("Malformed rows dropped", S["dataset"]["malformed_rows"]),
    ("Exact duplicate rows", Q["duplicate_rows_exact"]),
    ("Label conflicts", Q["label_conflicts"]),
    ("Messages with non-ASCII text", Q["contains_non_ascii"]),
], columns=["Metric", "Value"])

# ------------------------------------------------------------- length stats
rows = []
for key, label in [("count", "Messages"), ("mean", "Mean"), ("std", "Std. deviation"),
                   ("min", "Minimum"), ("p05", "5th percentile"), ("p25", "25th percentile"),
                   ("median", "Median"), ("p75", "75th percentile"), ("p95", "95th percentile"),
                   ("p99", "99th percentile"), ("max", "Maximum")]:
    rows.append({"Statistic": label,
                 "Chars — Ham": L["chars"]["ham"][key], "Chars — Spam": L["chars"]["spam"][key],
                 "Chars — All": L["chars"]["all"][key],
                 "Words — Ham": L["words"]["ham"][key], "Words — Spam": L["words"]["spam"][key],
                 "Words — All": L["words"]["all"][key]})
length_df = pd.DataFrame(rows)

segments_df = pd.DataFrame(S["segments"])[["bucket", "ham", "spam", "total"]]
segments_df.columns = ["Segments", "Ham", "Spam", "Total"]

feat_df = pd.DataFrame(S["features"])
feat_df["feature"] = feat_df["feature"].str.replace("kw:", "keyword: ", regex=False).str.replace("_", " ", regex=False)
feat_df = feat_df.rename(columns={
    "feature": "Feature", "spam_with": "Spam with", "spam_rate": "Spam rate",
    "ham_with": "Ham with", "ham_rate": "Ham rate", "delta_pp": "Delta (pp)",
    "odds_ratio": "Odds ratio", "chi2": "Chi-square", "p_value": "p-value", "phi": "Phi"})
feat_df = feat_df[["Feature", "Spam with", "Spam rate", "Ham with", "Ham rate", "Delta (pp)",
                   "Odds ratio", "Chi-square", "p-value", "Phi"]]
feat_df = feat_df.reindex(feat_df["Phi"].abs().sort_values(ascending=False).index)

top = S["top_tokens_nostop"]
n_tok = max(len(top["ham"]), len(top["spam"]))
tokens_df = pd.DataFrame({
    "Ham term": [t["token"] for t in top["ham"]] + [""] * (n_tok - len(top["ham"])),
    "Ham count": [t["count"] for t in top["ham"]] + [None] * (n_tok - len(top["ham"])),
    "Spam term": [t["token"] for t in top["spam"]] + [""] * (n_tok - len(top["spam"])),
    "Spam count": [t["count"] for t in top["spam"]] + [None] * (n_tok - len(top["spam"])),
})

terms = pd.read_csv(C.OUT / "distinctive_terms.csv").sort_values("z", ascending=False)
terms = terms.rename(columns={"token": "Term", "ham": "Ham count", "spam": "Spam count",
                              "log_odds": "Log-odds (spam vs ham)", "sigma": "SE", "z": "z"})

rules_df = pd.DataFrame(S["rules"]).rename(columns={
    "rule": "Rule (flags spam)", "tp": "TP", "fp": "FP", "fn": "FN",
    "precision": "Precision", "recall": "Recall", "f1": "F1", "flagged_share": "Share flagged"})

quality_df = pd.DataFrame([
    ("Physical data rows", S["dataset"]["physical_lines"]),
    ("Records parsed with a label", S["dataset"]["labeled_rows"]),
    ("Malformed rows (no usable label)", S["dataset"]["malformed_rows"]),
    ("Rows whose text contains commas", S["dataset"]["rows_with_commas_in_text"]),
    ("Records using CSV quoting", Q["csv_quoted_records"]),
    ("Empty messages", Q["empty_messages"]),
    ("Exact duplicate (text, label) rows", Q["duplicate_rows_exact"]),
    ("Unique message texts", Q["unique_texts"]),
    ("Unique after normalisation", Q["unique_normalized_texts"]),
    ("Texts with conflicting labels", Q["label_conflicts"]),
    ("Messages with non-ASCII characters", Q["contains_non_ascii"]),
    ("Messages containing tab/CR", Q["contains_newline_or_tab"]),
    ("Spam messages with a double space", S["digits"]["double_space_spam"]),
    ("Ham messages with a double space", S["digits"]["double_space_ham"]),
    ("Spam messages with no digit", S["digits"]["msgs_without_any_digit_spam"]),
    ("Ham messages with no digit", S["digits"]["msgs_without_any_digit_ham"]),
], columns=["Check", "Value"])

# ------------------------------------------------------------------- write
sheet_specs = [
    ("Overview", overview, {"Metric": 42, "Value": 30}, []),
    ("Class Balance", pd.DataFrame([
        {"Class": "Ham", "Count": B["ham"], "Share": 1 - B["spam_rate"]},
        {"Class": "Spam", "Count": B["spam"], "Share": B["spam_rate"]},
        {"Class": "Total", "Count": B["total"], "Share": 1.0},
    ]), {"Class": 14, "Count": 14, "Share": 14}, [2]),
    ("Length Stats", length_df, {"Statistic": 18}, []),
    ("Segments", segments_df, {"Segments": 26}, []),
    ("Feature Prevalence", feat_df, {"Feature": 30}, [2, 4]),
    ("Top Tokens", tokens_df, {"Ham term": 18, "Spam term": 18}, []),
    ("Distinctive Terms", terms.head(400), {"Term": 20}, []),
    ("Baseline Rules", rules_df, {"Rule (flags spam)": 34}, [4, 5, 6, 7]),
    ("Data Quality", quality_df, {"Check": 42, "Value": 16}, []),
]

with pd.ExcelWriter(out, engine="xlsxwriter") as xw:
    wb = xw.book
    fmt_title = wb.add_format({"bold": True, "font_size": 14, "font_color": "#1f2d3a"})
    fmt_head = wb.add_format({"bold": True, "bg_color": "#eef2f7", "border": 1,
                             "border_color": "#d5dde6", "text_wrap": True, "valign": "vcenter"})
    fmt_pct = wb.add_format({"num_format": "0.0%"})
    fmt_pct2 = wb.add_format({"num_format": "0.00%"})
    fmt_num = wb.add_format({"num_format": "#,##0"})
    fmt_dec = wb.add_format({"num_format": "#,##0.00"})
    fmt_dec3 = wb.add_format({"num_format": "0.000"})
    fmt_sci = wb.add_format({"num_format": "0.0E+00"})

    for name, df, widths, pct_cols in sheet_specs:
        df.to_excel(xw, sheet_name=name, index=False, startrow=2)
        ws = xw.sheets[name]
        ws.write(0, 0, name, fmt_title)
        ws.freeze_panes(3, 0)
        for i, col in enumerate(df.columns):
            ws.write(2, i, col, fmt_head)
            ws.set_column(i, i, widths.get(col, 15))
        ws.set_row(2, 30)
        ws.autofilter(2, 0, 2 + len(df), len(df.columns) - 1)
        for c in pct_cols:
            if c < len(df.columns):
                series = pd.to_numeric(df.iloc[:, c], errors="coerce")
                ws.set_column(c, c, 12, fmt_pct if name != "Feature Prevalence" else fmt_pct2)
        # numeric formats for the rest
        for c, col in enumerate(df.columns):
            if c in pct_cols:
                continue
            series = pd.to_numeric(df[col], errors="coerce")
            if series.notna().mean() > 0.8:
                mx = series.abs().max()
                ws.set_column(c, c, widths.get(col, 15),
                              fmt_num if mx and mx >= 1000 else fmt_dec)

    xw.sheets["Overview"].set_column(0, 0, 44)
    xw.sheets["Overview"].set_column(1, 1, 34)

print("wrote", out, f"({out.stat().st_size/1024:.0f} KB)")
print("sheets:", ", ".join(s[0] for s in sheet_specs))
