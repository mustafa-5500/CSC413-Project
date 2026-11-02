"""Tiny dependency-free SVG chart toolkit (no matplotlib in this runtime)."""

from __future__ import annotations

from html import escape as _esc

HAM, SPAM = "#2b7a9e", "#d1495b"
INK, MUTED, GRID, PANEL = "#1f2d3a", "#66788a", "#e6ebf1", "#f7f9fb"
FONT = "'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif"


def esc(s):
    return _esc(str(s), quote=True)


def svg_doc(w, h, body, title=""):
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="100%"
 role="img" aria-label="{esc(title)}" style="max-width:{w}px;height:auto;display:block;margin:0 auto">
<style>
 text{{font-family:{FONT};fill:{INK}}}
 .t{{font-size:15px;font-weight:650}}
 .sub{{font-size:11.5px;fill:{MUTED}}}
 .ax{{font-size:10.5px;fill:{MUTED}}}
 .val{{font-size:9.5px;fill:{MUTED}}}
 .lg{{font-size:11px;fill:{INK}}}
 .gl{{stroke:{GRID};stroke-width:1}}
 .base{{stroke:#c3cdd8;stroke-width:1}}
 .bar:hover{{opacity:.82}}
</style>
{body}
</svg>"""


def _ticks(vmax, n=5):
    if vmax <= 0:
        return [0, 1]
    raw = vmax / n
    mag = 10 ** __import__("math").floor(__import__("math").log10(raw))
    for m in (1, 2, 2.5, 5, 10):
        step = m * mag
        if step >= raw:
            break
    out, v = [], 0
    while v <= vmax + step * 0.001:
        out.append(v)
        v += step
    return out


def fmt_num(v):
    if v >= 1000:
        return f"{v/1000:,.0f}k" if v % 1000 == 0 else f"{v/1000:,.1f}k"
    if v >= 10 or float(v).is_integer():
        return f"{v:,.0f}"
    return f"{v:,.1f}"


def chart_bars(labels, series, title, subtitle="", ylab="", height=380, percent=True,
               width=880, note=""):
    """Grouped vertical bars. series = [(name, color, values)]."""
    L, R, T, B = 62, 20, 74, 62
    pw, ph = width - L - R, height - T - B
    vmax = max((max(v) for _, _, v in series if v), default=1)
    ticks = _ticks(vmax * 1.06)
    top = ticks[-1]
    body = []
    body.append(f'<text x="{L}" y="28" class="t">{esc(title)}</text>')
    if subtitle:
        body.append(f'<text x="{L}" y="46" class="sub">{esc(subtitle)}</text>')

    # legend, right aligned so it cannot collide with the y-axis label
    total_w = sum(22 + 6.4 * len(name) for name, _, _ in series)
    lx = width - R - total_w
    for name, color, _ in series:
        body.append(f'<rect x="{lx}" y="56" width="10" height="10" rx="2" fill="{color}"/>')
        body.append(f'<text x="{lx+15}" y="65" class="lg">{esc(name)}</text>')
        lx += 22 + 6.4 * len(name)

    for t in ticks:
        y = T + ph - ph * (t / top)
        body.append(f'<line x1="{L}" y1="{y:.1f}" x2="{L+pw}" y2="{y:.1f}" class="gl"/>')
        body.append(f'<text x="{L-8}" y="{y+3.5:.1f}" text-anchor="end" class="ax">{fmt_num(t)}</text>')
    body.append(f'<line x1="{L}" y1="{T+ph}" x2="{L+pw}" y2="{T+ph}" class="base"/>')
    if ylab:
        body.append(f'<text x="18" y="{T-14}" class="ax">{esc(ylab)}</text>')

    n = len(labels)
    slot = pw / n
    bw = slot * 0.78 / len(series)
    for i, lab in enumerate(labels):
        x0 = L + slot * i + (slot - bw * len(series)) / 2
        for k, (name, color, vals) in enumerate(series):
            v = vals[i]
            h = ph * (v / top)
            x = x0 + k * bw
            y = T + ph - h
            tip = f"{name} · {lab}: {v:,.1f}%" if percent else f"{name} · {lab}: {v:,.0f}"
            body.append(
                f'<rect class="bar" x="{x:.1f}" y="{y:.1f}" width="{bw*0.92:.1f}" height="{max(h,0.6):.1f}" '
                f'rx="2" fill="{color}"><title>{esc(tip)}</title></rect>')
        body.append(f'<text x="{L+slot*i+slot/2:.1f}" y="{T+ph+15}" text-anchor="middle" class="ax">{esc(lab)}</text>')
    if note:
        body.append(f'<text x="{L}" y="{height-14}" class="sub">{esc(note)}</text>')
    return svg_doc(width, height, "".join(body), title)


def chart_hbars(rows, title, subtitle="", color_fn=None, width=880, value_fmt="{:.1f}%",
                label_w=185, bar_h=26, gap=7, top_pad=78, note=""):
    """Horizontal bars. rows = [(label, value, group_color, tooltip)]."""
    n = len(rows)
    height = top_pad + n * (bar_h + gap) + 34
    L, R = label_w, 74
    pw = width - L - R
    vmax = max((r[1] for r in rows), default=1) or 1
    body = [f'<text x="18" y="28" class="t">{esc(title)}</text>']
    if subtitle:
        body.append(f'<text x="18" y="46" class="sub">{esc(subtitle)}</text>')
    for i, (lab, val, color, tip) in enumerate(rows):
        y = top_pad + i * (bar_h + gap)
        w = pw * (val / vmax)
        body.append(f'<text x="{L-10}" y="{y+bar_h*0.66:.1f}" text-anchor="end" class="ax" '
                    f'style="font-size:11.5px;fill:{INK}">{esc(lab)}</text>')
        body.append(f'<rect x="{L}" y="{y}" width="{pw}" height="{bar_h}" rx="3" fill="{PANEL}"/>')
        body.append(
            f'<rect class="bar" x="{L}" y="{y}" width="{max(w,1):.1f}" height="{bar_h}" rx="3" fill="{color}">'
            f'<title>{esc(tip)}</title></rect>')
        body.append(f'<text x="{L+max(w,1)+8:.1f}" y="{y+bar_h*0.66:.1f}" class="ax" '
                    f'style="fill:{INK}">{esc(value_fmt.format(val))}</text>')
    if note:
        body.append(f'<text x="18" y="{height-10}" class="sub">{esc(note)}</text>')
    return svg_doc(width, height, "".join(body), title)


def chart_diverging(rows, title, subtitle="", width=880, label_w=190, bar_h=22, gap=6,
                    top_pad=80, note=""):
    """Diverging bars around zero. rows = [(label, signed_value, tooltip)]."""
    import math
    n = len(rows)
    height = top_pad + n * (bar_h + gap) + 34
    mid = label_w + (width - label_w - 90) * 0.5
    half = (width - label_w - 90) * 0.5
    span = (max((abs(r[1]) for r in rows), default=1) or 1) * 1.14   # headroom for value labels
    body = [f'<text x="18" y="28" class="t">{esc(title)}</text>']
    if subtitle:
        body.append(f'<text x="18" y="46" class="sub">{esc(subtitle)}</text>')
    body.append(f'<text x="{mid-half:.0f}" y="{top_pad-10}" class="ax" text-anchor="middle">'
                f'← more common in HAM</text>')
    body.append(f'<text x="{mid+half:.0f}" y="{top_pad-10}" class="ax" text-anchor="middle">'
                f'more common in SPAM →</text>')
    body.append(f'<line x1="{mid}" y1="{top_pad-4}" x2="{mid}" y2="{top_pad+n*(bar_h+gap)}" class="base"/>')
    for i, (lab, val, tip) in enumerate(rows):
        y = top_pad + i * (bar_h + gap)
        w = half * (abs(val) / span)
        color = SPAM if val > 0 else HAM
        x = mid if val > 0 else mid - w
        body.append(f'<text x="{label_w-10}" y="{y+bar_h*0.68:.1f}" text-anchor="end" class="ax" '
                    f'style="font-size:11.5px;fill:{INK}">{esc(lab)}</text>')
        body.append(f'<rect class="bar" x="{x:.1f}" y="{y}" width="{max(w,1):.1f}" height="{bar_h}" '
                    f'rx="3" fill="{color}"><title>{esc(tip)}</title></rect>')
        tx = x + max(w, 1) + 8 if val > 0 else x - 8
        anchor = "start" if val > 0 else "end"
        body.append(f'<text x="{tx:.1f}" y="{y+bar_h*0.68:.1f}" text-anchor="{anchor}" class="ax">{val:+.2f}</text>')
    if note:
        body.append(f'<text x="18" y="{height-10}" class="sub">{esc(note)}</text>')
    return svg_doc(width, height, "".join(body), title)


def chart_boxplot(rows, title, subtitle="", width=880, note=""):
    """Log-scale horizontal box plots.

    rows = [(label, stats_dict, color)]  using p05/p25/median/p75/p95/min/max.
    """
    import math
    L, R, T = 118, 40, 96
    row_h = 78
    plot_bottom = T + row_h * len(rows) - 16
    height = plot_bottom + 86
    lo, hi = 0.0, 3.6           # log10 domain
    pw = width - L - R

    def X(v):
        v = max(min(v, 10 ** hi), 10 ** lo)
        return L + pw * (math.log10(v) - lo) / (hi - lo)

    body = [f'<text x="18" y="28" class="t">{esc(title)}</text>']
    if subtitle:
        body.append(f'<text x="18" y="46" class="sub">{esc(subtitle)}</text>')
    for tick in (1, 3, 10, 30, 100, 300, 1000, 3000):
        x = X(tick)
        body.append(f'<line x1="{x:.1f}" y1="{T-14}" x2="{x:.1f}" y2="{plot_bottom}" class="gl"/>')
        body.append(f'<text x="{x:.1f}" y="{plot_bottom+16}" text-anchor="middle" class="ax">{tick:,}</text>')
    body.append(f'<text x="{L+pw/2:.0f}" y="{plot_bottom+34}" text-anchor="middle" class="sub">'
                f'characters per message (log scale)</text>')
    for i, (lab, st, color) in enumerate(rows):
        y = T + i * row_h
        cy = y + 32
        body.append(f'<text x="{L-14}" y="{cy+4}" text-anchor="end" class="ax" '
                    f'style="font-size:12px;fill:{INK};font-weight:600">{esc(lab)}</text>')
        body.append(f'<text x="{L-14}" y="{cy+19}" text-anchor="end" class="sub">n={st["count"]:,}</text>')
        # whiskers p05..p95
        body.append(f'<line x1="{X(st["p05"]):.1f}" y1="{cy}" x2="{X(st["p95"]):.1f}" y2="{cy}" '
                    f'stroke="{color}" stroke-width="1.4" opacity=".75"/>')
        for p in ("p05", "p95"):
            body.append(f'<line x1="{X(st[p]):.1f}" y1="{cy-6}" x2="{X(st[p]):.1f}" y2="{cy+6}" '
                        f'stroke="{color}" stroke-width="1.4" opacity=".75"/>')
        # box
        x1, x2 = X(st["p25"]), X(st["p75"])
        body.append(f'<rect class="bar" x="{x1:.1f}" y="{cy-12}" width="{max(x2-x1,1.5):.1f}" height="24" '
                    f'rx="4" fill="{color}" fill-opacity=".28" stroke="{color}" stroke-width="1.4">'
                    f'<title>{esc(lab)} — p25 {st["p25"]:.0f}, median {st["median"]:.0f}, p75 {st["p75"]:.0f}</title></rect>')
        body.append(f'<line x1="{X(st["median"]):.1f}" y1="{cy-12}" x2="{X(st["median"]):.1f}" y2="{cy+12}" '
                    f'stroke="{color}" stroke-width="2.6"/>')
        body.append(f'<text x="{X(st["median"])+7:.1f}" y="{cy-16}" class="val">median {st["median"]:,.0f}</text>')
    if note:
        body.append(f'<text x="18" y="{plot_bottom+64}" class="sub">{esc(note)}</text>')
    return svg_doc(width, height, "".join(body), title)


def chart_cdf(grid, cdfs, title, subtitle="", width=880, height=452, note=""):
    L, R, T, B = 62, 26, 84, 88
    pw, ph = width - L - R, height - T - B
    xmax = grid[-1]
    body = [f'<text x="{L}" y="28" class="t">{esc(title)}</text>']
    if subtitle:
        body.append(f'<text x="{L}" y="46" class="sub">{esc(subtitle)}</text>')
    # legend, top right under the subtitle
    lx = width - R
    for name, color in reversed((("Ham", HAM), ("Spam", SPAM))):
        lx -= 16 + 6.4 * len(name)
        body.append(f'<rect x="{lx}" y="56" width="10" height="10" rx="2" fill="{color}"/>')
        body.append(f'<text x="{lx+15}" y="65" class="lg">{name}</text>')
        lx -= 14
    for pct in (0, .25, .5, .75, 1.0):
        y = T + ph * (1 - pct)
        body.append(f'<line x1="{L}" y1="{y:.1f}" x2="{L+pw}" y2="{y:.1f}" class="gl"/>')
        body.append(f'<text x="{L-8}" y="{y+3.5:.1f}" text-anchor="end" class="ax">{pct*100:.0f}%</text>')
    for i in range(0, xmax + 1, 50):
        x = L + pw * (i / xmax)
        body.append(f'<line x1="{x:.1f}" y1="{T+ph}" x2="{x:.1f}" y2="{T+ph+5}" class="base"/>')
        body.append(f'<text x="{x:.1f}" y="{T+ph+18}" text-anchor="middle" class="ax">{i}</text>')
    body.append(f'<text x="{L+pw/2:.0f}" y="{T+ph+40}" text-anchor="middle" class="sub">'
                f'message length (characters)</text>')
    body.append(f'<line x1="{L}" y1="{T+ph}" x2="{L+pw}" y2="{T+ph}" class="base"/>')
    for name, color in (("ham", HAM), ("spam", SPAM)):
        ys = cdfs[name]
        pts = " ".join(f"{L+pw*(g/xmax):.1f},{T+ph*(1-y):.1f}" for g, y in zip(grid, ys))
        body.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2.4" '
                    f'stroke-linejoin="round"/>')
    # 160-char reference line, annotated in the empty lower-right region
    x160 = L + pw * (160 / xmax)
    body.append(f'<line x1="{x160:.1f}" y1="{T}" x2="{x160:.1f}" y2="{T+ph}" stroke="#8d99a6" '
                f'stroke-width="1.2" stroke-dasharray="4 4"/>')
    body.append(f'<text x="{x160+8:.1f}" y="{T+ph-10}" class="val">160 characters = 1 SMS segment</text>')
    if note:
        body.append(f'<text x="{L}" y="{height-30}" class="sub">{esc(note)}</text>')
    return svg_doc(width, height, "".join(body), title)


def chart_hbars_grouped(rows, title, subtitle="", width=880, label_w=210, group_h=40,
                        bar_h=11, top_pad=86, note="", vmax=None, legend=(("Ham", HAM), ("Spam", SPAM))):
    """Two series per row. rows = [(label, ham_value, spam_value)]."""
    n = len(rows)
    height = top_pad + n * group_h + 34
    L, R = label_w, 78
    pw = width - L - R
    vmax = vmax or (max(max(r[1], r[2]) for r in rows) or 1)
    body = [f'<text x="18" y="28" class="t">{esc(title)}</text>']
    if subtitle:
        body.append(f'<text x="18" y="46" class="sub">{esc(subtitle)}</text>')
    lx = label_w
    for name, color in legend:
        body.append(f'<rect x="{lx}" y="58" width="10" height="10" rx="2" fill="{color}"/>')
        body.append(f'<text x="{lx+15}" y="67" class="lg">{esc(name)}</text>')
        lx += 22 + 6.4 * len(name)
    for i, (lab, hv, sv) in enumerate(rows):
        y = top_pad + i * group_h
        body.append(f'<text x="{label_w-10}" y="{y+bar_h+8:.1f}" text-anchor="end" class="ax" '
                    f'style="font-size:11.5px;fill:{INK}">{esc(lab)}</text>')
        for k, (val, color, nm) in enumerate(((hv, legend[0][1], legend[0][0]), (sv, legend[1][1], legend[1][0]))):
            by = y + k * (bar_h + 3)
            w = pw * (val / vmax)
            body.append(f'<rect x="{L}" y="{by}" width="{pw}" height="{bar_h}" rx="2.5" fill="{PANEL}"/>')
            body.append(f'<rect class="bar" x="{L}" y="{by}" width="{max(w,0.8):.1f}" height="{bar_h}" rx="2.5" '
                        f'fill="{color}"><title>{esc(lab)} · {nm}: {val:.2f}%</title></rect>')
            body.append(f'<text x="{L+max(w,0.8)+7:.1f}" y="{by+bar_h-1.5:.1f}" class="val">{val:.1f}%</text>')
        if i < n - 1:
            body.append(f'<line x1="18" y1="{y+group_h-4}" x2="{width-18}" y2="{y+group_h-4}" class="gl"/>')
    if note:
        body.append(f'<text x="18" y="{height-10}" class="sub">{esc(note)}</text>')
    return svg_doc(width, height, "".join(body), title)


def chart_token_panels(left, right, title, subtitle="", width=880, note=""):
    """Two side-by-side ranked bar panels. left/right = [(token, count, color)]."""
    n = max(len(left), len(right))
    row_h, bar_h = 24, 15
    top = 86
    height = top + n * row_h + 44
    colw = (width - 24) / 2
    body = [f'<text x="18" y="28" class="t">{esc(title)}</text>']
    if subtitle:
        body.append(f'<text x="18" y="46" class="sub">{esc(subtitle)}</text>')
    for side, (rows, x0, heading, color) in enumerate((
            (left, 12, "Most frequent in SPAM", SPAM), (right, 12 + colw, "Most frequent in HAM", HAM))):
        body.append(f'<text x="{x0}" y="68" style="font-size:12.5px;font-weight:650;fill:{color}">{esc(heading)}</text>')
        vmax = max((r[1] for r in rows), default=1) or 1
        labw, barw = 96, colw - 96 - 62
        for i, (tok, cnt, _c) in enumerate(rows):
            y = top + i * row_h
            w = barw * (cnt / vmax)
            body.append(f'<text x="{x0+labw-8}" y="{y+bar_h-2}" text-anchor="end" class="ax" '
                        f'style="font-size:11.5px;fill:{INK};font-family:Consolas,monospace">{esc(tok)}</text>')
            body.append(f'<rect x="{x0+labw}" y="{y}" width="{barw}" height="{bar_h}" rx="2.5" fill="{PANEL}"/>')
            body.append(f'<rect class="bar" x="{x0+labw}" y="{y}" width="{max(w,1):.1f}" height="{bar_h}" '
                        f'rx="2.5" fill="{color}" fill-opacity=".85"><title>{esc(tok)}: {cnt:,}</title></rect>')
            body.append(f'<text x="{x0+labw+max(w,1)+6:.1f}" y="{y+bar_h-2}" class="val">{cnt:,}</text>')
    if note:
        body.append(f'<text x="18" y="{height-12}" class="sub">{esc(note)}</text>')
    return svg_doc(width, height, "".join(body), title)


def chart_balance(ham, spam, title, subtitle="", width=880, height=330):
    """Headline stat blocks above a single stacked bar (2-class balance)."""
    total = ham + spam
    ham_share = ham / total
    L, R = 30, 30
    bar_w = width - L - R
    bar_y, bar_h = 196, 44
    split = L + bar_w * ham_share

    body = [f'<text x="{L}" y="30" class="t">{esc(title)}</text>']
    if subtitle:
        body.append(f'<text x="{L}" y="48" class="sub">{esc(subtitle)}</text>')

    # headline numbers
    for k, (name, color, n, share) in enumerate((("Ham", HAM, ham, ham_share),
                                                 ("Spam", SPAM, spam, 1 - ham_share))):
        x = L + k * (bar_w / 2)
        body.append(f'<text x="{x}" y="112" style="font-size:38px;font-weight:700;fill:{color}">'
                    f'{share*100:.1f}%</text>')
        body.append(f'<text x="{x}" y="136" style="font-size:13px;font-weight:600">{esc(name)}</text>')
        body.append(f'<text x="{x}" y="155" class="sub">{n:,} messages</text>')

    # stacked bar
    body.append(f'<rect x="{L}" y="{bar_y}" width="{max(split-L,2):.1f}" height="{bar_h}" rx="4" fill="{HAM}">'
                f'<title>Ham: {ham:,} ({ham_share*100:.1f}%)</title></rect>')
    body.append(f'<rect x="{split:.1f}" y="{bar_y}" width="{max(width-R-split,2):.1f}" height="{bar_h}" rx="4" '
                f'fill="{SPAM}"><title>Spam: {spam:,} ({(1-ham_share)*100:.1f}%)</title></rect>')
    body.append(f'<text x="{L+12}" y="{bar_y+28}" style="font-size:12.5px;fill:#ffffff;font-weight:600">'
                f'Ham · {ham_share*100:.1f}%</text>')
    body.append(f'<text x="{width-R-12}" y="{bar_y+28}" text-anchor="end" '
                f'style="font-size:12.5px;fill:#ffffff;font-weight:600">Spam · {(1-ham_share)*100:.1f}%</text>')

    body.append(f'<line x1="{L}" y1="{bar_y+bar_h+16}" x2="{width-R}" y2="{bar_y+bar_h+16}" class="gl"/>')
    body.append(f'<text x="{L}" y="{bar_y+bar_h+40}" class="sub">'
                f'Total {total:,} labelled messages · imbalance ratio {max(ham,spam)/min(ham,spam):.2f} : 1 '
                f'· majority-class baseline accuracy {max(ham,spam)/total*100:.1f}%</text>')
    return svg_doc(width, height, "".join(body), title)
