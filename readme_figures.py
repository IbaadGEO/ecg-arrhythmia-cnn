"""Draw the README's ECG strips (32 consecutive seconds of record 200) and the chart of weighting's effect on V recall."""
import json
from pathlib import Path

import wfdb

from ecgcnn import data

HERE = Path(__file__).parent
MEDIA = HERE / "docs/media"
START, SECONDS, STRIPS = 960, 8, 4
PX = 150  # per second; 60 px per mV keeps the usual 25 mm/s and 10 mm/mV paper proportions
THEMES = {
    "dark": dict(bg="#161c22", ink="#e8e4da", soft="#a9b2b9", fine="#222b33", bold="#33404b", v="#e69f00", s="#56b4e9", up="#f2c94c"),
    "light": dict(bg="#fff7f5", ink="#221a1a", soft="#6b5a5a", fine="#fbe3df", bold="#f0bfb8", v="#b34a00", s="#0072b2", up="#a86400"),
}


def svg(height, c, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 {height}" font-family="ui-monospace,SFMono-Regular,Consolas,monospace" font-size="20">'
            f'<rect width="1200" height="{height}" rx="6" fill="{c["bg"]}"/>{"".join(body)}</svg>')


def strip(signal, beats, start, c):
    grid = "".join(f"M{x} 0V320" for x in range(0, 1201, 30)) + "".join(f"M0 {y}H1200" for y in range(0, 321, 30))
    fine = "".join(f"M{x} 0V320" for x in range(0, 1201, 6)) + "".join(f"M0 {y}H1200" for y in range(0, 321, 6))
    first = start * data.FS
    piece = signal[first:first + SECONDS * data.FS]
    trace = "L".join(f"{i / data.FS * PX:.1f} {165 - v * 60:.1f}" for i, v in enumerate(piece))
    out = [f'<path d="{fine}" stroke="{c["fine"]}"/><path d="{grid}" stroke="{c["bold"]}"/>',
           f'<path d="M{trace}" fill="none" stroke="{c["ink"]}" stroke-width="2" stroke-linejoin="round"/>']
    for sample, name in beats:
        x = (sample - first) / data.FS * PX
        if 8 < x < 1192:
            out.append(f'<text x="{x:.0f}" y="24" text-anchor="middle" font-weight="700" fill="{c.get(name.lower(), c["soft"])}">{name}</text>')
    return svg(320, c, out)


def weighting(c):
    """V recall without and with class weighting: the first experiment beside the repeat."""
    old = json.loads((HERE / "historical/v1/results/metrics.json").read_text())
    new = json.loads((HERE / "runs/strict_2026-11-08/metrics.json").read_text())["runs"]
    first = [(old[f"patient_split/{m}/unweighted"]["recall"]["V"], old[f"patient_split/{m}/weighted"]["recall"]["V"]) for m in ("cnn", "cnn+rr")]
    repeat = [(new[f"{m}/plain/seed{s}"]["strict"]["recall_V"], new[f"{m}/weighted/seed{s}"]["strict"]["recall_V"]) for m in ("cnn", "cnn+rr") for s in range(3)]
    y = lambda v: 420 - (v - 0.5) * 640
    out = [f'<text x="40" y="44" fill="{c["soft"]}">Share of V beats found, before and after weighting</text>']
    for v in (0.5, 0.75, 1):
        out.append(f'<path d="M110 {y(v)}H1160" stroke="{c["bold"]}"/><text x="40" y="{y(v) + 7}" fill="{c["soft"]}">{v:.0%}</text>')
    for x0, title, pairs in ((190, "First try: one seed", first), (740, "Repeat: three seeds, stricter split", repeat)):
        out.append(f'<text x="{x0}" y="{y(.5) + 74}" fill="{c["ink"]}">{title}</text><g fill="{c["soft"]}"><text x="{x0}" y="{y(.5) + 34}">plain</text><text x="{x0 + 320}" y="{y(.5) + 34}" text-anchor="end">weighted</text></g>')
        for a, b in pairs:
            col, w = (c["up"], 4) if b > a else (c["soft"], 2.5)
            out.append(f'<path d="M{x0 + 10} {y(a):.1f}L{x0 + 310} {y(b):.1f}" stroke="{col}" stroke-width="{w}"/>'
                       + "".join(f'<circle cx="{x}" cy="{y(v):.1f}" r="6" fill="{col}" stroke="{c["bg"]}" stroke-width="2"/>' for x, v in ((x0 + 10, a), (x0 + 310, b))))
    out.append(f'<text x="{190 + 24}" y="{y(first[1][0]) - 14:.0f}" fill="{c["soft"]}">with beat timing</text>')
    out.append(f'<text x="{190 + 24}" y="{y(first[0][0]) + 30:.0f}" fill="{c["ink"]}">{first[0][0]:.0%}</text><text x="{190 + 326}" y="{y(first[0][1]) + 7:.0f}" fill="{c["ink"]}">{first[0][1]:.0%}</text>')
    print("repeat went up in", sum(b > a for a, b in repeat), "of", len(repeat))
    return svg(520, c, out)


if __name__ == "__main__":
    path = str(HERE / "data/mitdb/200")
    record, notes = wfdb.rdrecord(path), wfdb.rdann(path, "atr")
    signal = record.p_signal[:, record.sig_name.index("MLII")]
    beats = [(s, data.CLASSES[data.AAMI[k]]) for s, k in zip(notes.sample, notes.symbol) if k in data.AAMI]
    for theme, colours in THEMES.items():
        for i in range(STRIPS):
            (MEDIA / f"strip-{i + 1}-{theme}.svg").write_text(strip(signal, beats, START + i * SECONDS, colours), encoding="utf-8")
        (MEDIA / f"weighting-{theme}.svg").write_text(weighting(colours), encoding="utf-8")
