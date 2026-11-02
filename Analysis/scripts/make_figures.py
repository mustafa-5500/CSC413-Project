"""Render the report figures as standalone SVG files."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import chart as ch  # noqa: E402
import common as C  # noqa: E402

C.FIG.mkdir(parents=True, exist_ok=True)
S = json.loads((C.OUT / "summary.json").read_text(encoding="utf-8"))


def save(name, svg):
    (C.FIG / name).write_text(svg, encoding="utf-8")
    print("wrote", name)


# 1 ---------------------------------------------------------------- balance
save("fig1_class_balance.svg", ch.chart_balance(
    S["balance"]["ham"], S["balance"]["spam"],
    "Figure 1 — Class balance",
    "SuperSMS consolidated corpus, labelled records only (n = 67,008)"))

# 2 ------------------------------------------------------------ length hist
h = S["hist_chars"]
ham_pct = [v / S["balance"]["ham"] * 100 for v in h["ham"]]
spam_pct = [v / S["balance"]["spam"] * 100 for v in h["spam"]]
save("fig2_length_hist.svg", ch.chart_bars(
    h["bins"], [("Ham", ch.HAM, ham_pct), ("Spam", ch.SPAM, spam_pct)],
    "Figure 2 — Message length distribution by class",
    "Share of each class falling in each 25-character bin; tail clipped at 400+",
    ylab="% of class", height=420, percent=True,
    note="Spam clusters tightly just under 160 characters (one SMS segment); ham is short-tailed but long-tailed at the top."))

# 3 ---------------------------------------------------------------- boxplot
L = S["lengths"]["chars"]
rows = [("Ham", L["ham"], ch.HAM), ("Spam", L["spam"], ch.SPAM), ("All messages", L["all"], "#8d99a6")]
save("fig3_length_box.svg", ch.chart_boxplot(
    rows, "Figure 3 — Character-length summary",
    "Box = interquartile range, thick line = median, whiskers = 5th–95th percentile",
    note=f"Ham median {L['ham']['median']:.0f} vs spam median {L['spam']['median']:.0f} characters; "
         f"difference is significant at p < 1e-300 (Mann–Whitney U), rank-biserial {S['lengths']['mwu_chars']['rank_biserial']:.2f}."))

# 4 -------------------------------------------------------------------- CDF
save("fig4_length_cdf.svg", ch.chart_cdf(
    S["cdf"]["grid"], {"ham": S["cdf"]["ham"], "spam": S["cdf"]["spam"]},
    "Figure 4 — Cumulative length distribution",
    "Percentage of messages at or below a given character length",
    note=f"{(1-S['segments_summary']['spam_le160'])*100:.0f}% of spam and "
         f"{(1-S['segments_summary']['ham_le160'])*100:.0f}% of ham exceed one 160-character SMS segment."))

# 5 --------------------------------------------------------------- segments
sg = S["segments"]
labels = [s["bucket"].split(" (")[0] for s in sg]
save("fig5_segments.svg", ch.chart_bars(
    labels, [("Ham", ch.HAM, [s["ham"] for s in sg]), ("Spam", ch.SPAM, [s["spam"] for s in sg])],
    "Figure 5 — Messages by SMS segmentation",
    "Number of 160-character segments a text would occupy if sent over a carrier network",
    ylab="messages", height=380, percent=False))

# 6 ------------------------------------------------------------- top tokens
tn = S["top_tokens_nostop"]
save("fig7_top_tokens.svg", ch.chart_token_panels(
    [(t["token"], t["count"], ch.SPAM) for t in tn["spam"][:14]],
    [(t["token"], t["count"], ch.HAM) for t in tn["ham"][:14]],
    "Figure 7 — Most frequent terms by class",
    "Stop-word filtered, lowercase, ranked by raw token count across all messages of the class",
    note="Spam vocabulary is transactional (rs, http, call, free, offer, click, app, customer); ham vocabulary is conversational (haha, go, lol, got, ok, ur, hey)."))

# 7 --------------------------------------------------------------- features
feat = [f for f in S["features"]][:12]
rows = [(f["feature"].replace("kw:", ""), f["ham_rate"] * 100, f["spam_rate"] * 100) for f in feat]
save("fig6_features.svg", ch.chart_hbars_grouped(
    rows, "Figure 6 — Prevalence of surface features",
    "Share of messages in each class exhibiting the feature (top 12 by |φ| association with the label)",
    note="Feature presence was measured with regular expressions over the raw message text."))

# 8 ------------------------------------------------------- distinctive terms
rows = []
for t in S["spam_terms"][:12]:
    rows.append((t["token"], t["z"], f"{t['token']}: {t['spam']:,} spam vs {t['ham']:,} ham"))
for t in reversed(S["ham_terms"][:12]):
    rows.append((t["token"], t["z"], f"{t['token']}: {t['spam']:,} spam vs {t['ham']:,} ham"))
rows.sort(key=lambda r: r[1])
save("fig8_logodds.svg", ch.chart_diverging(
    rows, "Figure 8 — Terms most distinctive of each class",
    "Monroe et al. log-odds ratio with informative Dirichlet prior; bars show z-score",
    note="Only terms with at least 5 total occurrences are shown. Positive z = associated with spam."))
