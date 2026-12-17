#!/usr/bin/env python3
"""Generate report charts as standalone SVGs using only the Python standard library."""

import csv
import html
import re
import xml.etree.ElementTree as ET
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = HERE / "figures"
OUT.mkdir(parents=True, exist_ok=True)


def write_grouped_bar(filename, title, subtitle, categories, series, *, ymin=0.0,
                      ymax=1.0, ylabel="", reference=None, percent=False,
                      stacked=False):
    width, height = 860, 500
    left, top, plot_w, plot_h = 90, 130, 720, 290
    bottom = top + plot_h
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<style>text{font-family:Arial,Helvetica,sans-serif;fill:#182230} '
        '.title{font-size:23px;font-weight:700}.sub{font-size:13px;fill:#475467} '
        '.axis{font-size:12px;fill:#475467}.label{font-size:12px;font-weight:600} '
        '.legend{font-size:12px}</style>',
        f'<text class="title" x="{left}" y="35">{html.escape(title)}</text>',
        f'<text class="sub" x="{left}" y="60">{html.escape(subtitle)}</text>',
    ]
    ticks = 5
    for j in range(ticks + 1):
        value = ymin + (ymax - ymin) * j / ticks
        y = bottom - plot_h * j / ticks
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left+plot_w}" y2="{y:.1f}" '
                     f'stroke="#e4e7ec" stroke-width="1"/>')
        label = f"{value*100:.0f}%" if percent else f"{value:.1f}"
        parts.append(f'<text class="axis" text-anchor="end" x="{left-10}" y="{y+4:.1f}">{label}</text>')
    if reference is not None and ymin <= reference <= ymax:
        y = bottom - plot_h * (reference - ymin) / (ymax - ymin)
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left+plot_w}" y2="{y:.1f}" '
                     'stroke="#344054" stroke-width="2" stroke-dasharray="7,5"/>')
        parts.append(f'<text class="axis" x="{left+plot_w-2}" y="{y-7:.1f}" text-anchor="end">'
                     f'{("1.0× target-only" if reference == 1.0 else "reference")}</text>')
    ncat = len(categories)
    slot = plot_w / ncat
    colors = ["#667085", "#1570ef", "#12b76a", "#f79009"]
    if stacked:
        for i, category in enumerate(categories):
            x = left + i * slot + slot * 0.27
            bw = slot * 0.46
            base = ymin
            for j, s in enumerate(series):
                value = s["values"][i]
                if value is None:
                    continue
                y1 = bottom - plot_h * (base - ymin) / (ymax - ymin)
                y2 = bottom - plot_h * (base + value - ymin) / (ymax - ymin)
                parts.append(f'<rect x="{x:.1f}" y="{y2:.1f}" width="{bw:.1f}" '
                             f'height="{max(0,y1-y2):.1f}" fill="{colors[j%len(colors)]}"/>')
                base += value
            first_value = series[0]["values"][i]
            label = f"{first_value*100:.1f}%" if percent else f"{first_value:.2f}"
            ytop = bottom - plot_h * (base - ymin) / (ymax - ymin)
            parts.append(f'<text class="label" text-anchor="middle" x="{x+bw/2:.1f}" y="{ytop-7:.1f}">{label}</text>')
            parts.append(f'<text class="axis" text-anchor="middle" x="{left+(i+.5)*slot:.1f}" y="{bottom+25}">{html.escape(category)}</text>')
    else:
        ns = len(series)
        bw = min(42, slot * 0.68 / max(ns, 1))
        for i, category in enumerate(categories):
            group_left = left + i * slot + (slot - ns * bw) / 2
            for j, s in enumerate(series):
                value = s["values"][i]
                if value is None:
                    continue
                x = group_left + j * bw
                y = bottom - plot_h * (value - ymin) / (ymax - ymin)
                y0 = bottom - plot_h * (0 - ymin) / (ymax - ymin) if ymin <= 0 else bottom
                parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw-3:.1f}" '
                             f'height="{max(0,y0-y):.1f}" fill="{colors[j%len(colors)]}"/>')
                label = f"{value*100:.1f}%" if percent else f"{value:.3f}×"
                parts.append(f'<text class="label" text-anchor="middle" x="{x+(bw-3)/2:.1f}" y="{y-7:.1f}">{label}</text>')
            parts.append(f'<text class="axis" text-anchor="middle" x="{left+(i+.5)*slot:.1f}" y="{bottom+25}">{html.escape(category)}</text>')
    parts.append(f'<text class="axis" transform="translate(24 {top+plot_h/2}) rotate(-90)" text-anchor="middle">{html.escape(ylabel)}</text>')
    legend_y = 475
    total_legend_w = len(series) * 170
    lx = max(left, (width - total_legend_w) / 2)
    for i, s in enumerate(series):
        x = lx + i * 170
        parts.append(f'<rect x="{x:.1f}" y="{legend_y-12}" width="13" height="13" fill="{colors[i%len(colors)]}"/>')
        parts.append(f'<text class="legend" x="{x+19:.1f}" y="{legend_y}">{html.escape(s["name"])}</text>')
    parts.append('</svg>')
    svg_path = OUT / filename
    svg_path.write_text("\n".join(parts), encoding="utf-8")
    svg_to_pdf(svg_path, svg_path.with_suffix(".pdf"))


def svg_to_pdf(svg_path, pdf_path):
    """Convert this script's simple SVG charts to vector PDF without dependencies."""
    root = ET.parse(svg_path).getroot()
    page_w, page_h = 720.0, 420.0
    svg_w, svg_h = 860.0, 500.0
    sx, sy = page_w / svg_w, page_h / svg_h
    styles = {}
    for style_node in root.findall("{*}style"):
        for name, body in re.findall(r"\.([\w-]+)\s*\{([^}]*)\}", style_node.text or ""):
            styles[name] = {k.strip(): v.strip() for k, v in
                            (pair.split(":", 1) for pair in body.split(";") if ":" in pair)}
    operations = ["1 J 1 j"]

    def pdf_color(value):
        value = value or "#000000"
        if value.startswith("#") and len(value) == 7:
            return tuple(int(value[i:i+2], 16) / 255 for i in (1, 3, 5))
        return (0.0, 0.0, 0.0)

    def color_op(color, stroke=False):
        r, g, b = pdf_color(color)
        return f"{r:.4f} {g:.4f} {b:.4f} {'RG' if stroke else 'rg'}"

    def sy_y(y):
        return page_h - float(y) * sy

    def dim(value, total):
        value = str(value)
        return float(value[:-1]) * total / 100 if value.endswith("%") else float(value)

    for node in list(root):
        tag = node.tag.rsplit("}", 1)[-1]
        if tag == "rect":
            rw, rh = dim(node.attrib.get("width", 0), svg_w), dim(node.attrib.get("height", 0), svg_h)
            x, y = float(node.attrib.get("x", 0))*sx, sy_y(float(node.attrib.get("y", 0)) + rh)
            w, h = rw*sx, rh*sy
            operations += [color_op(node.attrib.get("fill")), f"{x:.2f} {y:.2f} {w:.2f} {h:.2f} re f"]
        elif tag == "line":
            x1, y1 = float(node.attrib["x1"])*sx, sy_y(float(node.attrib["y1"]))
            x2, y2 = float(node.attrib["x2"])*sx, sy_y(float(node.attrib["y2"]))
            stroke = node.attrib.get("stroke", "#000000")
            sw = float(node.attrib.get("stroke-width", 1))*((sx+sy)/2)
            dash = node.attrib.get("stroke-dasharray")
            operations.append(color_op(stroke, True))
            operations.append(f"{sw:.2f} w")
            operations.append(f"[{dash.replace(',', ' ')}] 0 d" if dash else "[] 0 d")
            operations.append(f"{x1:.2f} {y1:.2f} m {x2:.2f} {y2:.2f} l S")
        elif tag == "text":
            cls = node.attrib.get("class", "")
            st = styles.get(cls, {})
            size = float(st.get("font-size", "12px").replace("px", ""))*sy
            font = "F2" if st.get("font-weight") == "700" else "F1"
            fill = st.get("fill", "#182230")
            x = float(node.attrib.get("x", 0))*sx
            y = sy_y(float(node.attrib.get("y", 0)))
            anchor = node.attrib.get("text-anchor", "start")
            txt = "".join(node.itertext())
            approx_w = len(txt) * size * .51
            if anchor == "middle":
                x -= approx_w/2
            elif anchor == "end":
                x -= approx_w
            transform = node.attrib.get("transform", "")
            if transform:
                match = re.search(r"translate\(([-\d.]+)[ ,]+([-\d.]+)\)\s*rotate\(([-\d.]+)\)", transform)
                if match:
                    tx, ty, angle = map(float, match.groups())
                    x, y = tx*sx, sy_y(ty)
                    rad = angle * 3.141592653589793 / 180
                    a, b, c, d = (round(__import__("math").cos(rad), 5),
                                  round(__import__("math").sin(rad), 5),
                                  round(-__import__("math").sin(rad), 5),
                                  round(__import__("math").cos(rad), 5))
                    tm = f"{a} {b} {c} {d} {x:.2f} {y:.2f} Tm"
                else:
                    tm = f"1 0 0 1 {x:.2f} {y:.2f} Tm"
            else:
                tm = f"1 0 0 1 {x:.2f} {y:.2f} Tm"
            encoded = txt.encode("cp1252", errors="replace").hex().upper()
            operations += [color_op(fill), f"BT /{font} {size:.2f} Tf {tm} <{encoded}> Tj ET"]

    stream = ("\n".join(operations) + "\n").encode("ascii")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {page_w:.0f} {page_h:.0f}] /Resources << /Font << /F1 4 0 R /F2 5 0 R >> >> /Contents 6 0 R >>".encode("ascii"),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>",
        b"<< /Length " + str(len(stream)).encode("ascii") + b" >>\nstream\n" + stream + b"endstream",
    ]
    pdf = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]
    for i, obj in enumerate(objects, 1):
        offsets.append(len(pdf))
        pdf += f"{i} 0 obj\n".encode("ascii") + obj + b"\nendobj\n"
    xref = len(pdf)
    pdf += f"xref\n0 {len(objects)+1}\n0000000000 65535 f \n".encode("ascii")
    for offset in offsets[1:]:
        pdf += f"{offset:010d} 00000 n \n".encode("ascii")
    pdf += f"trailer\n<< /Size {len(objects)+1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode("ascii")
    pdf_path.write_bytes(pdf)


def read_summary(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


validation = read_summary(ROOT / "results/reports/b8b-member-a-7b-full-validation-2026-12-17-summary.csv")
test = read_summary(ROOT / "results/reports/b8b-member-a-7b-full-test-2026-12-17-summary.csv")

def metric(rows, variant, workload, k, name):
    row = next(r for r in rows if r["variant"] == variant and r["workload"] == workload
               and r["context_bucket"] == "all" and int(r["k"]) == k)
    return float(row[name])


workloads = ["pg19", "retrieval", "ultrachat"]
write_grouped_bar(
    "validation-k4-speedup.svg",
    "Validation: end-to-end speedup at k=4",
    "Only prompts with exact target-output matches are timed; values are per-workload pooled ratios.",
    ["PG-19", "Retrieval", "UltraChat"],
    [
        {"name": "M0", "values": [metric(validation, "M0", w, 4, "total_speedup") for w in workloads]},
        {"name": "M3 pass 1", "values": [metric(validation, "M3-pass1", w, 4, "total_speedup") for w in workloads]},
    ], ymin=0, ymax=1.8, ylabel="Target-only time / speculative time", reference=1.0)

validation_samples = read_summary(ROOT / "results/reports/b8b-member-a-7b-full-validation-2026-12-17-samples.csv")
totals, coverage = {}, {}
for workload in workloads:
    target_ids = {r["sample_id"] for r in validation_samples if r["variant"] == "M0"
                  and r["workload"] == workload and int(r["k"]) == 0}
    exact_ids = {r["sample_id"] for r in validation_samples if r["variant"] == "M3-pass1"
                 and r["workload"] == workload and int(r["k"]) == 4}
    totals[workload], coverage[workload] = len(target_ids), len(exact_ids)
write_grouped_bar(
    "validation-k4-exact-coverage.svg",
    "Validation: prompts with exact M3 output at k=4",
    "Labels show the share of prompts with exact outputs.",
    [f"PG-19 ({coverage['pg19']}/{totals['pg19']})",
     f"Retrieval ({coverage['retrieval']}/{totals['retrieval']})",
     f"UltraChat ({coverage['ultrachat']}/{totals['ultrachat']})"],
    [
        {"name": "Exact prompts", "values": [coverage[w] / totals[w] for w in workloads]},
        {"name": "Not exact", "values": [(totals[w] - coverage[w]) / totals[w] for w in workloads]},
    ], ymin=0, ymax=1.0, ylabel="Share of validation prompts", percent=True, stacked=True)

test_variants = ["M0", "M2-pass3", "M3-pass1", "M3-Random-pass2", "M-Entropy-pass3"]
test_labels = ["M0", "M2", "M3", "M3-Random", "M-Entropy"]
write_grouped_bar(
    "heldout-retrieval-speedup.svg",
    "Held-out retrieval: end-to-end speedup",
    "All bars use the validation-locked k=8; values above 1.0 are faster than target-only.",
    ["Retrieval"],
    [{"name": label, "values": [metric(test, v, "retrieval", 8, "total_speedup")]}
     for label, v in zip(test_labels, test_variants)],
    ymin=0, ymax=1.2, ylabel="Target-only time / speculative time", reference=1.0)

acceptance = [metric(test, v, "retrieval", 8, "acceptance") for v in test_variants]
write_grouped_bar(
    "heldout-retrieval-acceptance.svg",
    "Held-out retrieval: accepted draft proposals",
    "Acceptance rose after training, but acceptance by itself does not guarantee lower latency.",
    ["Retrieval"],
    [{"name": label, "values": [value]} for label, value in zip(test_labels, acceptance)],
    ymin=0, ymax=1.0, ylabel="Accepted proposals / proposed proposals", percent=True)

# Earlier group B8-E 200-prompt acceptance results.
b8e = [0.45641, 0.46843, 0.46837, 0.46822, 0.46826]
write_grouped_bar(
    "b8e-acceptance.svg",
    "B8-E group evaluation: acceptance at k=4",
    "200 prompts; FP32 target and FP16 drafts. All 1,000 speculative sequences matched target-only.",
    ["B8-E (200 prompts)"],
    [{"name": label, "values": [value]} for label, value in zip(
        ["M0", "M2", "M3", "M3-Random", "M4"], b8e)],
    ymin=0.40, ymax=0.50, ylabel="Accepted proposals / proposed proposals", percent=True)

# Earlier group 17-prompt segmented-graph timing pilot.
b8c2b = [1.049, 1.505, 1.920]
write_grouped_bar(
    "segmented-pilot-speedup.svg",
    "Earlier segmented-graph pilot: M3 at k=4",
    "17 prompts with segmented CUDA Graph drafting; pilot result, reported separately from our full evaluation.",
    ["Retrieval", "PG-19", "UltraChat"],
    [{"name": "End-to-end speedup", "values": b8c2b}],
    ymin=0, ymax=2.2, ylabel="Target-only time / speculative time", reference=1.0)

print(f"Wrote report figures to {OUT}")
