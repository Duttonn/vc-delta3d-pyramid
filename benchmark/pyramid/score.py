"""Table and picture from blocks.csv; no dependency."""
import csv
import pathlib
from collections import OrderedDict

here = pathlib.Path(__file__).parent
volumes = OrderedDict()
for row in csv.DictReader(open(here / "blocks.csv")):
    volumes.setdefault((row["sample"], f"{row['volume']}, {float(row['micrometres']):.1f} um"), []).append([int(row[k]) for k in ("published", "small", "with_copy", "level1")])
title = {"sealed": "10 scrolls chosen before measuring", "new": "8 volumes published on 2026-12-23", "first": "5 scrolls used for the go / no-go test"}
table, groups = [], {k: [] for k in title}
for (sample, name), rows in volumes.items():
    old, small, new, half = (sum(c) for c in zip(*rows))
    half /= 8  # a level 1 chunk serves 8 blocks
    gains = 1 - new / old, 1 - new / small, 1 - (new + half) / (old + half), (new + half) / old - 1
    groups[sample].append((name, gains))
print("| Volume | Blocks | Gain | Against small | Both levels | Level 0 only |\n|---|---:|---:|---:|---:|---:|")
mean = {}
for sample, rows in groups.items():
    for name, g in rows:
        print(f"| {name} | {len(volumes[sample, name])} | " + " | ".join(f"{100 * x:.1f} %" for x in g[:3]) + f" | +{100 * g[3]:.1f} % |")
    mean[sample] = [sum(c) / len(rows) for c in zip(*(g for _, g in rows))]
    print(f"| **mean, {title[sample]}** | | " + " | ".join(f"**{100 * x:.1f} %**" for x in mean[sample][:3]) + f" | **+{100 * mean[sample][3]:.1f} %** |")
left, scale, y, out = 190, 26, 92, []
text = lambda x, y, s, extra="": out.append(f'<text x="{x}" y="{y}" {extra}>{s}</text>')
text(24, 34, "Level 0 shrinks by 13 to 18 % on every volume", 'font-size="19" font-weight="600" fill="#0b0b0b"')
text(24, 56, "Reduction against the published lossless files (preset fast), blocks of 64 cubed, every voxel exact", 'fill="#52514e"')
for sample, rows in groups.items():
    text(24, y + 4, f"{title[sample]}: mean {100 * mean[sample][0]:.1f} %", 'font-weight="600" fill="#0b0b0b"')
    y += 16
    top = y
    for name, g in sorted(rows, key=lambda r: -r[1][0]):
        w = 100 * g[0] * scale
        text(left - 10, y + 11, name, 'text-anchor="end" fill="#52514e"')
        out.append(f'<path d="M{left} {y}h{w - 4:.1f}q4 0 4 4v6q0 4 -4 4h-{w - 4:.1f}z" fill="#2a78d6"/>')
        text(round(left + w + 8, 1), y + 11, f"{100 * g[0]:.1f} %", 'fill="#0b0b0b"')
        y += 18
    out.append(f'<path d="M{left} {top - 3}V{y}" stroke="#c3c2b7"/>')
    y += 24
(here / "gain.svg").write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 {y}" width="760" height="{y}" font-family="system-ui, -apple-system, Segoe UI, sans-serif" font-size="13"><rect width="100%" height="100%" fill="#fcfcfb"/>' + "\n".join(out) + "</svg>\n")
