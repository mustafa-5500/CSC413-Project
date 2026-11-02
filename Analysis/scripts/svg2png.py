"""Rasterise the project's SVG figures to PNG with Pillow.

Only the small SVG subset emitted by chart.py is supported (rect, line, text,
polyline, path-arc, style classes, inline style overrides).  It exists so the
figures can be visually checked and embedded in PNG-only consumers; the SVG
files remain the primary artefacts.
"""

from __future__ import annotations

import html
import math
import re
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FONT_DIR = Path(r"C:\Windows\Fonts")
FAMILY = {
    "regular": ["segoeui.ttf", "arial.ttf"],
    "bold": ["segoeuib.ttf", "arialbd.ttf"],
    "mono": ["consola.ttf", "arial.ttf"],
}
CLASSES = {
    "t": {"font-size": 15, "font-weight": 700, "fill": "#1f2d3a"},
    "sub": {"font-size": 11.5, "fill": "#66788a"},
    "ax": {"font-size": 10.5, "fill": "#66788a"},
    "val": {"font-size": 9.5, "fill": "#66788a"},
    "lg": {"font-size": 11, "fill": "#1f2d3a"},
    "gl": {"stroke": "#e6ebf1", "stroke-width": 1},
    "base": {"stroke": "#c3cdd8", "stroke-width": 1},
    "bar": {},
}


def _font(size_px, bold=False, mono=False):
    key = "mono" if mono else ("bold" if bold else "regular")
    for name in FAMILY[key]:
        p = FONT_DIR / name
        if p.exists():
            return ImageFont.truetype(str(p), size_px)
    return ImageFont.load_default()


def parse_attrs(s: str) -> dict:
    out = {}
    for m in re.finditer(r'([\w:-]+)\s*=\s*"([^"]*)"', s):
        out[m.group(1)] = m.group(2)
    return out


def merge_style(attrs: dict) -> dict:
    """Resolve class + inline style into a flat property dict."""
    props = {}
    for cls in attrs.get("class", "").split():
        props.update(CLASSES.get(cls, {}))
    for decl in attrs.get("style", "").split(";"):
        if ":" in decl:
            k, v = decl.split(":", 1)
            props[k.strip()] = v.strip()
    for k in ("fill", "stroke", "stroke-width", "stroke-dasharray", "fill-opacity", "opacity"):
        if k in attrs:
            props[k] = attrs[k]
    return props


def px(v, default=0.0):
    if v is None:
        return default
    return float(re.sub(r"[^0-9.\-]", "", str(v)) or default)


def font_size(props):
    return px(props.get("font-size"), 11)


SVG_RE = re.compile(r"<(/?)([a-zA-Z]+)([^>]*?)(/?)>", re.S)


def parse_svg(text: str):
    """Yield (tag, attrs, inner_text_or_None) in document order."""
    style_m = re.search(r"<style>(.*?)</style>", text, re.S)
    if style_m:
        for block in re.finditer(r"\.([\w-]+)\{([^}]*)\}", style_m.group(1)):
            name, body = block.group(1), block.group(2)
            props = {}
            for decl in body.split(";"):
                if ":" in decl:
                    k, v = decl.split(":", 1)
                    props[k.strip()] = v.strip()
            CLASSES.setdefault(name, {}).update(props)
    text = re.sub(r"<style>.*?</style>", "", text, flags=re.S)
    text = re.sub(r"<title>.*?</title>", "", text, flags=re.S)

    def walk(segment):
        pos = 0
        while True:
            m = SVG_RE.search(segment, pos)
            if not m:
                break
            closing, tag, raw, selfclose = m.group(1), m.group(2), m.group(3), m.group(4)
            if closing:
                pos = m.end()
                continue
            if tag in ("text",) and not selfclose:
                end = segment.find("</text>", m.end())
                inner = html.unescape(re.sub(r"<[^>]+>", "", segment[m.end():end])) if end > 0 else ""
                yield tag, parse_attrs(raw), inner
                pos = end + 7 if end > 0 else m.end()
                continue
            yield tag, parse_attrs(raw), None
            pos = m.end()

    for item in walk(text):
        yield item


def render(svg_path: Path, png_path: Path, scale: float = 2.0):
    text = svg_path.read_text(encoding="utf-8")
    vb = re.search(r'viewBox="0 0 ([\d.]+) ([\d.]+)"', text)
    w, h = (float(vb.group(1)), float(vb.group(2))) if vb else (880, 400)
    img = Image.new("RGB", (int(w * scale), int(h * scale)), "white")
    d = ImageDraw.Draw(img)

    def S(v):
        return v * scale

    for tag, attrs, inner in parse_svg(text):
        props = merge_style(attrs)
        if tag == "rect":
            x, y = S(px(attrs.get("x"))), S(px(attrs.get("y")))
            rw, rh = S(px(attrs.get("width"))), S(px(attrs.get("height")))
            fill = props.get("fill")
            if fill and fill != "none" and not fill.startswith("url"):
                alpha = int(255 * float(props.get("fill-opacity", props.get("opacity", 1))))
                fill_rgb = ImageColor_get(fill, alpha)
                radius = S(px(attrs.get("rx"), 0))
                if radius > 0:
                    d.rounded_rectangle([x, y, x + rw, y + rh], radius=radius, fill=fill_rgb)
                else:
                    d.rectangle([x, y, x + rw, y + rh], fill=fill_rgb)
            stroke = props.get("stroke")
            if stroke and stroke != "none":
                sw = max(1, int(S(px(props.get("stroke-width"), 1))))
                d.rectangle([x, y, x + rw, y + rh], outline=ImageColor_get(stroke, 255), width=sw)
        elif tag == "line":
            sw = max(1, int(S(px(props.get("stroke-width"), 1))))
            color = ImageColor_get(props.get("stroke", "#999"), 255)
            coords = [S(px(attrs.get("x1"))), S(px(attrs.get("y1"))),
                      S(px(attrs.get("x2"))), S(px(attrs.get("y2")))]
            if "dasharray" in props:
                d.line(coords, fill=color, width=sw)   # dashes ignored when rasterising
            else:
                d.line(coords, fill=color, width=sw)
        elif tag == "polyline":
            pts = [tuple(S(px(v)) for v in pair.split(","))
                   for pair in attrs.get("points", "").split()]
            if len(pts) > 1:
                d.line(pts, fill=ImageColor_get(props.get("stroke", "#000"), 255),
                       width=max(1, int(S(px(props.get("stroke-width"), 1)))), joint="curve")
        elif tag == "path":
            # Only the donut arcs from chart_donut are supported: each starts at
            # the 12-o'clock position, so the centre is (x0, y0 + r).
            m = re.search(r"M ([\d.\-]+) ([\d.\-]+) A ([\d.\-]+) [\d.\-]+ [\d.\-]+ \d 1 ([\d.\-]+) ([\d.\-]+)",
                          attrs.get("d", ""))
            if m:
                x0, y0, r, x1, y1 = (float(m.group(i)) for i in range(1, 6))
                cx, cy = x0, y0 + r
                a_end = math.degrees(math.atan2(y1 - cy, x1 - cx))
                if a_end < -90:
                    a_end += 360
                box = [S(cx - r), S(cy - r), S(cx + r), S(cy + r)]
                d.arc(box, -90, a_end,
                      fill=ImageColor_get(props.get("stroke", "#000"), 255),
                      width=max(1, int(S(px(props.get("stroke-width"), 10)))))
        elif tag == "text":
            content = (inner or "").strip()
            if not content:
                continue
            size = max(6, int(round(S(font_size(props)))))
            bold = str(props.get("font-weight", "")).lower() in ("600", "650", "700", "bold")
            mono = "Consolas" in str(props.get("font-family", ""))
            font = _font(size, bold=bold, mono=mono)
            x, y = S(px(attrs.get("x"))), S(px(attrs.get("y")))
            anchor = attrs.get("text-anchor", "start")
            a = {"start": "ls", "middle": "ms", "end": "rs"}[anchor]
            d.text((x, y), content, font=font, fill=ImageColor_get(props.get("fill", "#1f2d3a"), 255), anchor=a)

    img.save(png_path)
    return png_path


def ImageColor_get(value, alpha=255):
    from PIL import ImageColor
    try:
        rgb = ImageColor.getrgb(value)
    except ValueError:
        rgb = (0, 0, 0)
    if len(rgb) == 3:
        return rgb + (alpha,)
    return rgb[:3] + (min(alpha, rgb[3]),)


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    fig = root.parent / "outputs" / "figures"
    dst = root.parent / "outputs" / "png"
    dst.mkdir(parents=True, exist_ok=True)
    for f in sorted(fig.glob("*.svg")):
        out = render(f, dst / (f.stem + ".png"))
        print("rendered", out.name)
