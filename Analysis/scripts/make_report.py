"""Build the self-contained HTML report from summary.json and the SVG figures."""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402

import common as C  # noqa: E402

S = json.loads((C.OUT / "summary.json").read_text(encoding="utf-8"))
B = S["balance"]
L = S["lengths"]


def n(x):
    return f"{x:,.0f}" if isinstance(x, float) and x.is_integer() else f"{x:,.1f}" if isinstance(x, float) else f"{x:,}"


def pct(x, nd=1):
    return f"{x*100:.{nd}f}%"


def pval(p):
    if p == 0 or p < 1e-300:
        return "&lt; 1e-300"
    if p < 0.001:
        return f"{p:.1e}"
    return f"{p:.3f}"


def fig(name, caption):
    svg = (C.FIG / name).read_text(encoding="utf-8")
    return f'<figure>{svg}<figcaption>{caption}</figcaption></figure>'


def fmt_or(x):
    """Odds ratios span 0.05 to 200+, so scale the precision."""
    if x < 1:
        return f"{x:.2f}"
    if x < 10:
        return f"{x:.1f}"
    return f"{x:.0f}"


def table(headers, rows, cls="", align=None):
    align = align or ["left"] + ["right"] * (len(headers) - 1)
    th = "".join(f'<th style="text-align:{a}">{h}</th>' for h, a in zip(headers, align))
    trs = []
    for r in rows:
        tds = "".join(f'<td style="text-align:{a}">{c}</td>' for c, a in zip(r, align))
        trs.append(f"<tr>{tds}</tr>")
    return f'<table class="{cls}"><thead><tr>{th}</tr></thead><tbody>{"".join(trs)}</tbody></table>'


# ------------------------------------------------------------------ tables
q = S["quality"]
stats_rows = []
for key, label in [("count", "Messages"), ("mean", "Mean"), ("std", "Std. deviation"),
                   ("min", "Minimum"), ("p05", "5th pct"), ("p25", "25th pct"),
                   ("median", "Median"), ("p75", "75th pct"), ("p95", "95th pct"),
                   ("p99", "99th pct"), ("max", "Maximum")]:
    stats_rows.append([label,
                       n(L["chars"]["ham"][key]), n(L["chars"]["spam"][key]), n(L["chars"]["all"][key]),
                       n(L["words"]["ham"][key]), n(L["words"]["spam"][key]), n(L["words"]["all"][key])])
length_table = table(
    ["Statistic", "Ham chars", "Spam chars", "All chars", "Ham words", "Spam words", "All words"],
    stats_rows, cls="num")

seg_rows = [[s["bucket"], n(s["ham"]), n(s["spam"]), n(s["total"]), pct(s["total"] / B["total"])]
            for s in S["segments"]]
seg_table = table(["Segments", "Ham", "Spam", "Total", "Share of corpus"], seg_rows)

feat_sorted = sorted(S["features"], key=lambda f: -abs(f["phi"]))
feat_rows = []
for f in feat_sorted:
    feat_rows.append([
        f["feature"].replace("kw:", "keyword: ").replace("_", " "),
        pct(f["ham_rate"]), pct(f["spam_rate"]),
        f"{f['delta_pp']:+.1f}",
        fmt_or(f["odds_ratio"]), f"{f['phi']:+.3f}", pval(f["p_value"]),
    ])
feat_table = table(["Feature", "Ham", "Spam", "Δ pp", "Odds ratio", "φ", "p"], feat_rows, cls="num")
tok_rows = []
for i in range(20):
    h = S["top_tokens_nostop"]["ham"][i]
    s = S["top_tokens_nostop"]["spam"][i]
    tok_rows.append([h["token"], n(h["count"]), s["token"], n(s["count"])])
tok_table = table(["Ham term", "Count", "Spam term", "Count"], tok_rows)

term_rows = []
for t in S["spam_terms"][:15]:
    term_rows.append([f'<code>{t["token"]}</code>', n(t["ham"]), n(t["spam"]),
                      f'{t["log_odds"]:+.2f}', f'{t["z"]:+.1f}', "spam"])
for t in S["ham_terms"][:12]:
    term_rows.append([f'<code>{t["token"]}</code>', n(t["ham"]), n(t["spam"]),
                      f'{t["log_odds"]:+.2f}', f'{t["z"]:+.1f}', "ham"])
term_table = table(["Term", "Ham count", "Spam count", "Log-odds", "z", "Leans"], term_rows, cls="num")

rule_rows = [[r["rule"], n(r["tp"]), n(r["fp"]), n(r["fn"]),
              f'{r["precision"]:.3f}', f'{r["recall"]:.3f}', f'{r["f1"]:.3f}',
              pct(r["flagged_share"])] for r in S["rules"]]
rule_table = table(["Rule (→ spam)", "TP", "FP", "FN", "Precision", "Recall", "F1", "Flagged"],
                   rule_rows, cls="num")

quality_rows = [
    ["Physical data rows in file", n(S["dataset"]["physical_lines"])],
    ["Records parsed with a label", n(S["dataset"]["labeled_rows"])],
    ["Malformed rows (no usable label)", n(S["dataset"]["malformed_rows"])],
    ["Rows whose text contains commas", n(S["dataset"]["rows_with_commas_in_text"])],
    ["Records using CSV quoting", n(q["csv_quoted_records"])],
    ["Empty messages", n(q["empty_messages"])],
    ["Whitespace-only messages", n(q["whitespace_only"])],
    ["Exact duplicate (text, label) rows", n(q["duplicate_rows_exact"])],
    ["Unique message texts", n(q["unique_texts"])],
    ["Unique after lowercasing + space collapsing", n(q["unique_normalized_texts"])],
    ["Texts appearing under conflicting labels", n(q["label_conflicts"])],
    ["Messages containing non-ASCII characters", n(q["contains_non_ascii"])],
    ["Messages containing tab or carriage return", n(q["contains_newline_or_tab"])],
]
quality_table = table(["Check", "Value"], quality_rows, cls="num")

# ------------------------------------------------------- named statistics
def by_name(name):
    return next(f for f in S["features"] if f["feature"] == name)


rule100 = next(r for r in S["rules"] if r["rule"] == "longer than 100 characters")
rule_url = next(r for r in S["rules"] if r["rule"] == "mentions a URL or domain")
f_url = by_name("contains_url")
f_question = by_name("contains_question")
f_call = by_name("kw:call/contact")
f_laugh = by_name("contains_lol/haha")
f_exclaim = by_name("contains_exclaim")

# -------------------------------------------------------------------- html
CSS = """
:root{--ink:#1f2d3a;--muted:#66788a;--line:#e2e8ef;--ham:#2b7a9e;--spam:#d1495b;--bg:#ffffff;--soft:#f7f9fb;}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);
 font-family:'Segoe UI',Roboto,'Helvetica Neue',Arial,sans-serif;line-height:1.62;font-size:15.5px}
.wrap{max-width:1040px;margin:0 auto;padding:48px 34px 80px}
header{border-bottom:3px solid var(--ink);padding-bottom:26px;margin-bottom:38px}
.eyebrow{letter-spacing:.14em;text-transform:uppercase;font-size:11.5px;font-weight:700;color:var(--muted)}
h1{font-size:33px;line-height:1.2;margin:10px 0 12px;letter-spacing:-.015em}
.lede{color:var(--muted);font-size:16px;margin:0;max-width:72ch}
h2{font-size:21px;margin:52px 0 6px;padding-left:14px;border-left:4px solid var(--ham);letter-spacing:-.01em}
h3{font-size:16px;margin:30px 0 8px}
p{margin:12px 0}
.meta{display:flex;gap:26px;flex-wrap:wrap;margin-top:20px;font-size:12.5px;color:var(--muted)}
.meta b{color:var(--ink);font-weight:600}
.kf{background:var(--soft);border:1px solid var(--line);border-radius:10px;padding:22px 26px;margin:28px 0}
.kf h3{margin:0 0 10px;font-size:14px;text-transform:uppercase;letter-spacing:.08em;color:var(--muted)}
.kf ul{margin:0;padding-left:20px}
.kf li{margin:9px 0}
figure{margin:26px 0 10px;padding:18px 14px 6px;background:var(--soft);border:1px solid var(--line);border-radius:10px}
figcaption{font-size:12.5px;color:var(--muted);margin-top:10px;padding:0 6px 8px;border-top:1px solid var(--line);padding-top:10px}
table{width:100%;border-collapse:collapse;margin:18px 0;font-size:13.5px}
th,td{padding:7px 10px;border-bottom:1px solid var(--line)}
thead th{background:var(--soft);font-size:11.5px;text-transform:uppercase;letter-spacing:.05em;color:var(--muted);
 border-bottom:2px solid var(--line);font-weight:700}
tbody tr:hover{background:#fbfcfe}
table.num td:not(:first-child){font-variant-numeric:tabular-nums}
code{font-family:Consolas,'SF Mono',monospace;font-size:12.8px;background:#eef2f7;padding:1px 5px;border-radius:3px}
.note{border-left:3px solid var(--spam);background:#fdf5f6;padding:14px 18px;border-radius:0 8px 8px 0;font-size:14px;margin:20px 0}
.note b{color:var(--spam)}
.two{display:grid;grid-template-columns:1fr 1fr;gap:26px}
@media(max-width:760px){.two{grid-template-columns:1fr}}
footer{margin-top:64px;padding-top:22px;border-top:1px solid var(--line);color:var(--muted);font-size:12.5px}
ul.tight li{margin:5px 0}
"""

html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>SuperSMS dataset — exploratory data analysis</title>
<style>{CSS}</style></head>
<body><div class="wrap">
<header>
  <div class="eyebrow">Exploratory data analysis</div>
  <h1>SuperSMS: structure, class balance, and length profile of a 67k SMS spam corpus</h1>
  <p class="lede">A quantitative description of <code>super_sms_dataset.csv</code> — the consolidated
  2012–2024 SMS corpus released with Salman, Ikram &amp; Kaafar (2024), <em>Investigating Evasive Techniques
  in SMS Spam Filtering</em>, IEEE Access. The analysis covers parsing integrity, class balance, length
  distributions, surface features, vocabulary, and single-feature baselines.</p>
  <div class="meta">
    <span>Rows analysed <b>{n(B['total'])}</b></span>
    <span>Ham <b>{n(B['ham'])}</b></span>
    <span>Spam <b>{n(B['spam'])}</b></span>
    <span>Spam rate <b>{pct(B['spam_rate'])}</b></span>
    <span>Generated <b>{datetime.now():%Y-%m-%d}</b></span>
  </div>
</header>

<div class="kf">
  <h3>Key findings</h3>
  <ul>
    <li><b>The corpus is moderately imbalanced:</b> {n(B['ham'])} ham ({pct(1-B['spam_rate'])}) against
        {n(B['spam'])} spam ({pct(B['spam_rate'])}), an imbalance ratio of {B['imbalance_ratio']:.2f}:1.
        A majority-class predictor already reaches {pct(1-B['spam_rate'])} accuracy, so accuracy alone is
        a misleading metric on this dataset.</li>
    <li><b>Spam messages are roughly three times longer than ham and cluster just under the 160-character
        SMS limit.</b> Median length is {n(L['chars']['spam']['median'])} characters for spam versus
        {n(L['chars']['ham']['median'])} for ham; the spam interquartile range is only
        {n(L['chars']['spam']['p25'])}–{n(L['chars']['spam']['p75'])} characters, versus
        {n(L['chars']['ham']['p25'])}–{n(L['chars']['ham']['p75'])} for ham. Length separates the classes
        on its own with AUC {L['auc_chars']:.3f}.</li>
    <li><b>Links are almost exclusive to spam.</b> {pct(f_url['spam_rate'])} of spam messages mention a
        URL or bare domain (e.g. <code>bit.ly</code>, <code>hdfcbk.in</code>) versus {pct(f_url['ham_rate'])}
        of ham (odds ratio {fmt_or(f_url['odds_ratio'])}, φ = {f_url['phi']:.2f}), and only
        {n(S['urls']['ham_msgs_with_link'])} ham messages contain a full <code>http(s)://</code> link at all.</li>
    <li><b>Conversational markers point the other way.</b> Questions ({pct(f_question['ham_rate'])}
        of ham vs {pct(f_question['spam_rate'])} of spam), laughter tokens, and exclamation marks are ham
        signals, while call-to-action keywords
        (<code>call</code>, <code>offer</code>, <code>free</code>, <code>click</code>) and currency amounts
        are spam signals.</li>
    <li><b>A single threshold gets most of the way there.</b> Flagging every message longer than 100
        characters yields precision {rule100['precision']:.3f} / recall {rule100['recall']:.3f}
        (F1 {rule100['f1']:.3f}); requiring a URL yields precision {rule_url['precision']:.3f}
        at much lower recall. Any learned model should beat F1 {rule100['f1']:.2f} comfortably.</li>
    <li><b>Roughly {pct(q['rows_in_repeated_groups']/B['total'],2)} of rows are exact duplicates</b> and no text
        carries conflicting labels, but the corpus mixes two record formats: {n(q['csv_quoted_records'])}
        records are CSV-quoted while the rest are not, and digits have been stripped from part of the spam
        messages. Both artefacts matter for feature engineering.</li>
  </ul>
</div>

<h2>1. Dataset and provenance</h2>
<p>The corpus is distributed as a two-column CSV with header <code>{S['dataset']['header']}</code>, one
message per line, labelled <code>0</code> = ham and <code>1</code> = spam. The label encoding is not stated
in the repository, so it was confirmed empirically by sampling: label 0 messages are personal
conversation ("<em>So in the end u got go out?</em>"), label 1 messages are promotional or transactional
("<em>final diwali offer myntracom get flat off only today visit bitly…</em>"). The direction is consistent
with every surface feature measured below.</p>
<p>The file contains {n(S['dataset']['physical_lines'])} physical data rows and
{n(S['dataset']['file_bytes']/1e6, )} MB. The README states coverage from 2012 to 2024, but
<b>there is no timestamp, sender, or country column</b> — every time-based or geography-based question is
therefore out of reach without external data. Recent work on this corpus describes it as a consolidation of
public SMS datasets; the vocabulary (₹/Rs., Pakistani and Indian brand names, <code>.pk</code> and
<code>.in</code> domains) is consistent with a South Asian origin for much of the spam.</p>

<div class="note">
<b>Parsing hazard.</b> {n(S['dataset']['rows_with_commas_in_text'])} messages contain commas, but only
{n(q['csv_quoted_records'])} records are quoted. A default CSV reader therefore either fails or silently
shifts the label column on most of the corpus. All results here split each line on its <em>last</em> comma,
which is the label field, and strip balanced outer quotes. Reproducing the file with a naive
<code>pandas.read_csv</code> call will not give these counts.
</div>

<h2>2. Data quality</h2>
{quality_table}
<p>{n(S['dataset']['malformed_rows'])} rows could not be assigned a label (a handful of advertisements that
lost their label during consolidation, plus one empty row); they are excluded from all statistics below,
leaving {n(B['total'])} labelled records. Duplication is unusually low for an SMS corpus — only
{n(q['duplicate_rows_exact'])} exact duplicate rows, with no text appearing under both labels — which
suggests the consolidated release was already de-duplicated.</p>
<p>Two preprocessing artefacts are visible in the text. First, a subset of spam has had its numeric tokens
removed, leaving double spaces and dangling currency words ("<em>earned rs for feb purchases</em>",
"<em>bhk sq in rgstd society lac onwrds</em>"): {n(S['digits']['double_space_spam'])} spam messages
({pct(S['digits']['double_space_spam']/B['spam'])}) contain a double space, against
{n(S['digits']['double_space_ham'])} ham messages ({pct(S['digits']['double_space_ham']/B['ham'])}).
Second, {n(q['contains_non_ascii'])} messages contain non-ASCII characters (emoji, Indic scripts, currency
symbols), so ASCII-only normalisation would lose information.</p>

<h2>3. Class balance</h2>
{fig("fig1_class_balance.svg", "Figure 1 — Ham outnumbers spam 1.56 to 1.")}
<p>Beating the {pct(1-B['spam_rate'])} majority baseline is the minimum bar for any model. In a filtering
deployment the operating point matters more than the headline metric: blocking legitimate bank alerts is
far costlier than letting one spam through, so precision at high recall is the metric to track, not accuracy.</p>

<h2>4. Message length</h2>
{fig("fig2_length_hist.svg", "Figure 2 — Length distribution. Spam has a sharp mode at 125–149 characters; ham peaks at 25–49.")}
<p>Length is the single most visible structural difference between the classes. Ham is short and
right-skewed — half of all ham messages are under {n(L['chars']['ham']['median'])} characters, and the
distribution has a long thin tail reaching {n(L['chars']['ham']['max'])} characters. Spam sits in a narrow
band just below the 160-character segment boundary: the middle 50% of spam lies between
{n(L['chars']['spam']['p25'])} and {n(L['chars']['spam']['p75'])} characters, and the mode is the
125–149 bin. This is the signature of senders packing a promotional message into exactly one billable SMS
segment.</p>
{fig("fig3_length_box.svg", "Figure 3 — Box plots on a log scale; the spam quartile box is far narrower than the ham box.")}
<p>The Mann–Whitney test on character length gives U = {n(L['mwu_chars']['U'])} with a normal-approximation
z of {L['mwu_chars']['z']:.1f} (p {pval(L['mwu_chars']['p'])}). More usefully, the rank-biserial effect
size is {L['mwu_chars']['rank_biserial']:.3f} and the equivalent AUC — the probability that a random spam
message is longer than a random ham message — is {L['auc_chars']:.3f}. Word counts behave the same way
(AUC {L['auc_words']:.3f}, medians {n(L['words']['spam']['median'])} vs {n(L['words']['ham']['median'])}).</p>
{length_table}
{fig("fig4_length_cdf.svg", "Figure 4 — Cumulative distribution. Ham reaches 95% of its mass by ~160 characters; spam needs ~250.")}
{fig("fig5_segments.svg", "Figure 5 — Messages by number of 160-character segments, by class.")}
<h3>Segmentation</h3>
<p>If these texts were sent over a carrier network at 160 characters per segment, the corpus would bill
{n(int(seg_rows[0][3].replace(',', '')))} single-segment messages and
{n(sum(int(r[3].replace(',', '')) for r in seg_rows[1:]))} multi-segment messages. Spam spills over the
limit more often — {pct(1-S['segments_summary']['spam_le160'])} of spam exceeds one segment versus
{pct(1-S['segments_summary']['ham_le160'])} of ham — because routine promotional copy is already long
enough to fill a segment, whereas most ham is a one-line reply.</p>
{seg_table}

<h2>5. Surface features</h2>
{fig("fig6_features.svg", "Figure 6 — Prevalence of each feature within each class, ranked by association strength |φ|.")}
<p>Features were measured with regular expressions over the raw text. The strongest discriminators are
structural rather than lexical: a URL or bare domain appears in {pct(f_url['spam_rate'])} of spam and
{pct(f_url['ham_rate'])} of ham (φ = {f_url['phi']:.2f}), and a call-to-action verb
(<code>call</code>, <code>dial</code>, <code>contact</code>, <code>whatsapp</code>) in
{pct(f_call['spam_rate'])} of spam against {pct(f_call['ham_rate'])} of ham.</p>
<p>Ham is characterised by the <em>absence</em> of these markers and by conversational punctuation: a
question mark appears in {pct(f_question['ham_rate'])} of ham but only {pct(f_question['spam_rate'])} of
spam; laughter tokens (<code>lol</code>, <code>haha</code>, <code>hehe</code>, <code>omg</code>) are almost
exclusively ham ({pct(f_laugh['ham_rate'])} vs {pct(f_laugh['spam_rate'])}). The exclamation-mark result is
counter-intuitive if you expect spam to shout — {pct(f_exclaim['ham_rate'])} of ham uses one against
{pct(f_exclaim['spam_rate'])} of spam — and reflects the heavily normalised, punctuation-stripped style of
the promotional SMS in this corpus.</p>
{feat_table}
<p>Among {n(B['spam'])} spam messages, {n(S['urls']['spam_msgs_with_link'])} contain at least one
<code>http(s)://</code> link and {n(S['urls']['spam_msgs_with_2plus'])} contain two or more; only
{n(S['urls']['ham_msgs_with_link'])} ham messages contain a link. Shorteners are common —
{n(S['urls']['shared_shorteners']['bit.ly'])} uses of <code>bit.ly</code>,
{n(S['urls']['shared_shorteners']['tinyurl'])} of <code>tinyurl</code>,
{n(S['urls']['shared_shorteners']['wa.me'])} of <code>wa.me</code> — and
{pct(S['urls']['spam_url_in_last_third'])} of spam links sit in the final third of the message, which
matches the call-to-action-then-link template.</p>

<h2>6. Vocabulary</h2>
<p>Tokenising on alphabetic runs gives {n(S['vocab']['total_tokens'])} token instances and
{n(S['vocab']['types'])} distinct types, an average of {S['vocab']['mean_tokens_per_message']:.1f} tokens per
message. Spam uses a larger vocabulary ({n(S['vocab']['spam'])} types) than ham
({n(S['vocab']['ham'])}), and only {n(S['vocab']['intersection'])} types are shared, so
{(1 - S['vocab']['intersection']/S['vocab']['union'])*100:.0f}% of the vocabulary is class-specific.
Hapax legomena dominate — {n(S['vocab']['hapax'])} types occur exactly once
({pct(S['vocab']['hapax_rate'])}) — which caps the value of any bag-of-words model that relies on rare
terms and argues for subword or character n-gram features instead.</p>
{fig("fig7_top_tokens.svg", "Figure 7 — Most frequent terms per class after stop-word removal.")}
<p>The contrast is stark: spam vocabulary is transactional (<code>rs</code>, <code>http</code>,
<code>call</code>, <code>free</code>, <code>offer</code>, <code>click</code>, <code>app</code>,
<code>customer</code>), ham vocabulary conversational (<code>haha</code>, <code>go</code>,
<code>lol</code>, <code>got</code>, <code>ok</code>, <code>ur</code>, <code>hey</code>).</p>
<div class="two">
<div><h3>Highest-frequency terms</h3>{tok_table}</div>
<div><h3>Most distinctive terms</h3>
<p>Weighted log-odds ratio with an informative Dirichlet prior, the standard method for comparing term
frequencies between two corpora; z scores above ~3 are decisive at this sample size.</p></div>
</div>
{term_table}
{fig("fig8_logodds.svg", "Figure 8 — Terms ranked by signed z-score. Positive values indicate spam association.")}

<h2>7. Single-feature baselines</h2>
<p>Before any model is trained, it is worth knowing what a one-line rule achieves. Each rule below labels a
message as spam if the condition holds.</p>
{rule_table}
<div class="note"><b>Read this before modelling.</b> The 100-character threshold already reaches
F1 {rule100['f1']:.2f}, driven by recall {rule100['recall']:.3f} — it catches
{pct(rule100['recall'])} of spam while mis-flagging {n(rule100['fp'])} ham messages. That is a
strong floor: a classifier that cannot beat F1 {rule100['f1']:.2f} on this split adds nothing.
Conversely, the URL rule has precision {rule_url['precision']:.3f}
— when it fires it is almost always right — but fires on only {pct(rule_url['recall'])} of spam.</div>

<h2>8. Implications for modelling</h2>
<ul class="tight">
  <li><b>Split before you normalise.</b> With only {n(q['duplicate_rows_exact'])} exact duplicates, leakage
      from near-duplicates is limited, but template-driven spam ("<em>Dear Customer… click
      &lt;link&gt;</em>") will still put near-identical messages on both sides of a random split. Split on
      message template or on a hash of the normalised text.</li>
  <li><b>Report precision, recall and PR-AUC.</b> At a {pct(B['spam_rate'])} positive rate, accuracy and
      ROC-AUC both flatter a model; the length-only rule shows why.</li>
  <li><b>Length and presence of a link are the baseline features.</b> Both are cheap and near-perfectly
      directional, so any gain from a larger model must be measured on the messages these features miss —
      the {n(B['spam'] - rule100['tp'])} spam messages under 100 characters and the
      {n(B['spam'] - S['urls']['spam_msgs_with_link'])} spam messages with no link.</li>
  <li><b>Beware the stripped-digit artefact.</b> Half of spam contains a double space from removed numbers;
      a model trained on it could learn a template artefact rather than spam intent, and the same artefact
      will not appear in messages typed by a real adversary.</li>
  <li><b>Language and script.</b> {n(q['contains_non_ascii'])} messages contain non-ASCII characters and the
      text mixes romanised Hindi/Urdu with English; the repository ships language-filtering scripts, which
      implies the source corpora were filtered, but the consolidated file still contains multilingual noise.</li>
</ul>

<h2>9. Reproducing this analysis</h2>
<p>Everything in this report is generated by the scripts in <code>Analysis/scripts/</code>:</p>
<table><thead><tr><th>Script</th><th>Purpose</th></tr></thead><tbody>
<tr><td><code>common.py</code></td><td>Robust loader (last-comma split, quote stripping) and the statistics
helpers (descriptive stats, Mann–Whitney with tie correction, χ², 2×2 φ).</td></tr>
<tr><td><code>analyze.py</code></td><td>Computes every statistic and writes <code>outputs/*.csv</code> plus
<code>summary.json</code>.</td></tr>
<tr><td><code>make_figures.py</code> / <code>chart.py</code></td><td>Renders the SVG figures without any
plotting dependency.</td></tr>
<tr><td><code>make_report.py</code></td><td>Assembles this HTML report from <code>summary.json</code>.</td></tr>
<tr><td><code>make_xlsx.py</code></td><td>Writes the companion workbook of tables.</td></tr>
<tr><td><code>run_all.py</code></td><td>Runs the five steps above in order.</td></tr>
</tbody></table>
<p>Only <code>pandas</code>, <code>numpy</code> and <code>Pillow</code> are required; <code>scipy</code>,
<code>scikit-learn</code> and <code>matplotlib</code> are not used, so the tests and charts above are
implemented directly. To rebuild everything in order, run <code>python Analysis/scripts/run_all.py</code>
(<code>analyze.py</code> → <code>make_figures.py</code> → <code>svg2png.py</code> →
<code>make_report.py</code> → <code>make_xlsx.py</code>).</p>

<footer>
  Source: <code>Data/SuperSMS/Data/super_sms_dataset.csv</code> · {n(B['total'])} labelled messages ·
  Analysis generated {datetime.now():%Y-%m-%d %H:%M}. Cite Salman, Ikram &amp; Kaafar (2024),
  <em>Investigating Evasive Techniques in SMS Spam Filtering: A Comparative Analysis of Machine Learning
  Models</em>, IEEE Access.
</footer>
</div></body></html>"""

out = C.ROOT / "Analysis" / "SuperSMS_EDA_report.html"
out.write_text(html, encoding="utf-8")
print("wrote", out, f"({out.stat().st_size/1024:.0f} KB)")
