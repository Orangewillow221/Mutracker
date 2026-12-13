#!/usr/bin/env python3
"""Convert paper figure PDFs -> crisp, interactive SVG for the muTracker site.

Reads  /mnt/vdc1/zichen_liu/pdf/Figure-{1..5}.pdf
Emits  docs/images/fig{N}.svg              self-contained SVG (base64 rasters)
       docs/_includes/fig/fig{N}.html        <div.fig-stage> + <img> + spec JSON

Run from repo root:  python devdocs/build_figures.py
(needs pymupdf; the venv at /mnt/vdc1/zichen_liu/tmp/pdftool has it)

Approach A (fidelity): the SVG is the 1:1 vector rendering of the PDF. We only
add a transparent interaction overlay on top (hover magnifies every label /
shows exact numeric values; click zooms; optional per-color legend filter).
The picture is never redrawn.
"""
import fitz  # pymupdf
import os, re, json, collections

ROOT = "/mnt/vdc1/zichen_liu/trackanypoint"
PDFDIR = "/mnt/vdc1/zichen_liu/pdf"
DOCS = os.path.join(ROOT, "docs")
INC = os.path.join(DOCS, "_includes", "fig")
IMGBASE = os.path.join(DOCS, "images")
os.makedirs(INC, exist_ok=True)

# known series palette (approx RGB) — used only to label legend swatches
KNOWN = [
    ("SLEAP", (0x2E, 0x8B, 0x57)),
    ("DLC", (0x3B, 0x6F, 0xB0)),
    ("DLC-SA", (0x7A, 0x5A, 0xA6)),
    ("\u03bcTracker", (0xE0, 0x7A, 0x3F)),
]
NUM_RE = re.compile(r"-?\d+(\.\d+)?")


def norm_color(c):
    if not c:
        return None
    c = c.strip().lower()
    if c in ("none", "transparent", "currentcolor", "inherit"):
        return None
    if c.startswith("#"):
        h = c[1:]
        if len(h) == 3:
            h = "".join(ch * 2 for ch in h)
        if len(h) == 6:
            return "#" + h
    m = re.match(r"rgba?\(([^)]+)\)", c)
    if m:
        try:
            parts = [p.strip() for p in m.group(1).split(",")]
            r, g, b = [int(float(x)) for x in parts[:3]]
            return "#%02x%02x%02x" % (r, g, b)
        except Exception:
            pass
    return None


def is_neutral(hexcol):
    r = int(hexcol[1:3], 16); g = int(hexcol[3:5], 16); b = int(hexcol[5:7], 16)
    return max(r, g, b) - min(r, g, b) < 24


def label_for(hexcol):
    r = int(hexcol[1:3], 16); g = int(hexcol[3:5], 16); b = int(hexcol[5:7], 16)
    best, bd = None, 90
    for name, (kr, kg, kb) in KNOWN:
        d = abs(r - kr) + abs(g - kg) + abs(b - kb)
        if d < bd:
            bd, best = d, name
    return best


def tally_colors(svg_text):
    from xml.etree import ElementTree as ET
    ET.register_namespace("", "http://www.w3.org/2000/svg")
    ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")
    try:
        root = ET.fromstring(svg_text)
    except Exception as e:
        print("   parse warn:", e)
        return collections.Counter(), collections.Counter()
    fills = collections.Counter(); strokes = collections.Counter()
    draw = {"path", "rect", "polygon", "polyline", "circle", "ellipse", "line"}
    for el in root.iter():
        tag = el.tag.split("}")[-1]
        if tag not in draw:
            continue
        f = norm_color(el.get("fill"))
        if f:
            fills[f] += 1
        s = norm_color(el.get("stroke"))
        if s:
            strokes[s] += 1
    return fills, strokes


def extract_text(page):
    spans = []
    for b in page.get_text("dict")["blocks"]:
        if "lines" not in b:
            continue
        for l in b["lines"]:
            for sp in l["spans"]:
                t = sp["text"]
                if not t.strip():
                    continue
                x0, y0, x1, y1 = sp["bbox"]
                spans.append({"text": t, "x": round(x0, 1), "y": round(y0, 1),
                              "w": round(x1 - x0, 1), "h": round(y1 - y0, 1)})
    return spans


def mark_axis(spans):
    """Numeric spans lined up in a column/row (>=3) are axis ticks -> mark them."""
    nums = [s for s in spans if NUM_RE.fullmatch(s["text"].strip())]
    axis_ids = set()
    byx = collections.defaultdict(list)
    byy = collections.defaultdict(list)
    for s in nums:
        byx[round(s["x"])].append(s)
        byy[round(s["y"])].append(s)
    for bucket in list(byx.values()) + list(byy.values()):
        if len(bucket) >= 3:
            for s in bucket:
                axis_ids.add(id(s))
    for s in spans:
        s["axis"] = id(s) in axis_ids
        s["num"] = bool(NUM_RE.fullmatch(s["text"].strip()))
    return spans


def hex_of(c):
    if not isinstance(c, (tuple, list)) or len(c) < 3:
        return None
    try:
        return "#%02x%02x%02x" % (int(c[0] * 255), int(c[1] * 255), int(c[2] * 255))
    except Exception:
        return None


# method-name whitelist: only these are eligible as legend series labels
METHOD_LABELS = [
    "DLC-SuperAnimal", "DeepLabCut", "DLC-SA", "SLEAP",
    "μTracker", "µTracker", "DLC",
]


def bucket_color(hx):
    """Merge near-identical shades (the PDF redraws the same method in
    slightly different hues across subplots) so a series stays one group."""
    r = int(hx[1:3], 16); g = int(hx[3:5], 16); b = int(hx[5:7], 16)
    return (r // 26 * 26, g // 26 * 26, b // 26 * 26)


def method_label_of(text):
    """Return the method name contained in `text`, longer names first."""
    for name in METHOD_LABELS:
        if name in text:
            return name
    return None


def build_series(page, spans):
    """Per non-neutral colour bucket: collect drawing bounding boxes, and read
    the series label from a method-name text sitting right of its legend
    swatch. Only buckets with a recognised method label are returned."""
    raw = collections.defaultdict(list)
    swatches = collections.defaultdict(list)
    rep = {}  # bucket -> representative display colour
    W = page.rect.width; H = page.rect.height
    for d in page.get_drawings():
        rect = d.get("rect")
        if rect is None:
            continue
        c = d.get("fill") or d.get("color")
        hx = hex_of(c)
        if not hx or is_neutral(hx):
            continue
        x0, y0, x1, y1 = rect
        w, h = x1 - x0, y1 - y0
        if w < 0.6 or h < 0.6:
            continue
        if w * h > 0.45 * W * H:
            continue
        bk = bucket_color(hx)
        rep.setdefault(bk, hx)
        raw[bk].append({"x": round(x0, 1), "y": round(y0, 1),
                        "w": round(w, 1), "h": round(h, 1)})
        if w < 50 and h < 28 and w * h < 700:  # legend swatch candidate
            swatches[bk].append((x0, y0, x1, y1))
    out = []
    for bk, boxes in raw.items():
        label, bestd = "", 1e9
        for (sx0, sy0, sx1, sy1) in swatches.get(bk, []):
            scy = (sy0 + sy1) / 2
            for sp in spans:
                if sp["x"] < sx1 - 3:
                    continue
                if abs(sp["y"] + sp["h"] / 2 - scy) > max(sp["h"], 9) + 5:
                    continue
                d = sp["x"] - sx1
                lab = method_label_of(sp["text"])
                if lab and 0 <= d < 80 and d < bestd:
                    bestd = d
                    label = lab
        if not label:
            continue
        if len(boxes) > 300:
            stride = len(boxes) // 300 + 1
            boxes = boxes[::stride]
        out.append({"color": rep[bk], "label": label, "boxes": boxes})
    # dedupe by label (merge boxes if the same method landed in two buckets)
    merged = {}
    for s in out:
        m = merged.setdefault(s["label"], {"color": s["color"], "label": s["label"], "boxes": []})
        m["boxes"].extend(s["boxes"])
    return list(merged.values())


def tag_legend_hotspots(hotspots, series):
    labels = sorted([s["label"] for s in series if s.get("label")], key=lambda x: -len(x))
    by_label = {s["label"]: s["color"] for s in series}
    for h in hotspots:
        t = h["text"]
        for lab in labels:
            if lab and lab in t:
                h["seriesColor"] = by_label[lab]
                break


def build_fig(n):
    fn = os.path.join(PDFDIR, "Figure-%d.pdf" % n)
    doc = fitz.open(fn)
    page = doc[0]
    W, H = page.rect.width, page.rect.height
    svg = page.get_svg_image(text_as_path=False)
    # Raster panels stay embedded as base64 data URIs. Browsers refuse to load
    # *external* <image> refs when an SVG is used via <img> (security restriction),
    # so the SVG must be self-contained for photos to render.
    nimg = svg.count("<image")
    # drop fixed width/height on root so CSS scales it; keep viewBox
    svg = re.sub(r'\bwidth="\d+(\.\d+)?"', "", svg, count=1)
    svg = re.sub(r'\bheight="\d+(\.\d+)?"', "", svg, count=1)
    with open(os.path.join(IMGBASE, "fig%d.svg" % n), "w") as f:
        f.write(svg)

    spans = mark_axis(extract_text(page))
    fills, strokes = tally_colors(svg)

    # legend: prefer stroke (series lines/markers); fall back to fills
    cand = [(c, k) for c, k in strokes.items() if k >= 4 and not is_neutral(c)]
    source = "stroke"
    if len(cand) < 2:
        cand = [(c, k) for c, k in fills.items() if k >= 4 and not is_neutral(c)]
        source = "fill"
    cand.sort(key=lambda x: -x[1])
    legend, seen = [], set()
    for c, k in cand[:6]:
        lab = label_for(c)
        if lab and lab in seen:
            lab = ""
        if lab:
            seen.add(lab)
        legend.append({"color": c, "label": lab, "count": k})

    hotspots = []
    for s in spans:
        pad = 1.5
        hotspots.append({
            "x": round(s["x"] - pad, 1), "y": round(s["y"] - pad, 1),
            "w": round(s["w"] + 2 * pad, 1), "h": round(s["h"] + 2 * pad, 1),
            "text": s["text"], "axis": s["axis"], "num": s["num"],
        })

    series = build_series(page, spans)
    tag_legend_hotspots(hotspots, series)
    spec = {"viewBox": [round(W, 1), round(H, 1)],
            "hotspots": hotspots, "legend": legend,
            "legendSource": source, "series": series}
    spec_json = json.dumps(spec, ensure_ascii=False)
    # keep </script> from ever appearing inside
    spec_json = spec_json.replace("</", "<\\/")

    html = (
        '<div class="fig-stage">\n'
        '  <div class="fig-canvas">\n'
        '    <img class="fig-vec" src="{{ site.baseurl }}/images/fig%d.svg" alt="Figure %d" loading="lazy">\n'
        '  </div>\n'
        '</div>\n'
        '<script type="application/json" data-fig-spec>' % (n, n)
        + spec_json + '</script>\n'
    )
    out = os.path.join(INC, "fig%d.html" % n)
    with open(out, "w") as f:
        f.write(html)
    doc.close()
    return W, H, nimg, len(spans), len(legend), len(series)


if __name__ == "__main__":
    for n in (1, 2, 3, 4, 5):
        try:
            W, H, nimg, nsp, nleg, nsr = build_fig(n)
            print("Fig %d: %.0fx%.0f | %d imgs | %d text hotspots | %d legend colors"                  % (n, W, H, nimg, nsp, nleg))
        except Exception as e:
            print("Fig %d FAILED: %r" % (n, e))
