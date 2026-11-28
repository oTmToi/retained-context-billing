#!/usr/bin/env python3
"""Create the vector PDF figure used by Pricing.tex from simulation CSVs."""

from __future__ import annotations

import csv
from pathlib import Path

from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor, black, grey


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "output" / "experiments"
OUT = DATA / "calibrated_simulation_results.pdf"


def read_csv(name: str) -> list[dict[str, float]]:
    with (DATA / name).open(encoding="utf-8") as handle:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(handle)]


def axes(c: canvas.Canvas, x: float, y: float, w: float, h: float, title: str,
         xlabel: str, ylabel: str) -> None:
    c.setStrokeColor(black); c.setLineWidth(.7)
    c.line(x, y, x + w, y); c.line(x, y, x, y + h)
    c.setFont("Helvetica-Bold", 8.5); c.drawCentredString(x + w / 2, y + h + 13, title)
    c.setFont("Helvetica", 7); c.drawCentredString(x + w / 2, y - 17, xlabel)
    c.saveState(); c.translate(x - 25, y + h / 2); c.rotate(90)
    c.drawCentredString(0, 0, ylabel); c.restoreState()


def polyline(c: canvas.Canvas, pts: list[tuple[float, float]], color: str) -> None:
    p = c.beginPath(); p.moveTo(*pts[0])
    for point in pts[1:]: p.lineTo(*point)
    c.setStrokeColor(HexColor(color)); c.setLineWidth(1.4); c.drawPath(p)


def main() -> None:
    session = read_csv("per_round_costs.csv")
    provider = read_csv("provider_elasticity_sensitivity.csv")
    c = canvas.Canvas(str(OUT), pagesize=(510, 225))
    left = (46, 42, 185, 135); right = (304, 42, 165, 135)

    x, y, w, h = left
    axes(c, x, y, w, h, "(a) Corrected per-round charge", "Interaction round", "Charge (USD)")
    xmax = session[-1]["round"]
    ymax = max(row["linear_marginal"] for row in session)
    colors = {"linear": "#222222", "cache": "#2878B5", "weighted": "#D95F02"}
    for tariff, color in colors.items():
        pts = [(x + w * (r["round"] - 1) / (xmax - 1),
                y + h * r[f"{tariff}_marginal"] / ymax) for r in session]
        polyline(c, pts, color)
    c.setFont("Helvetica", 6.5)
    for i, (tariff, color) in enumerate(colors.items()):
        ly = y + h - 9 - i * 10
        c.setStrokeColor(HexColor(color)); c.setLineWidth(1.6); c.line(x + 7, ly, x + 23, ly)
        c.setFillColor(black); c.drawString(x + 27, ly - 2.5, tariff.title())

    x, y, w, h = right
    axes(c, x, y, w, h, "(b) Provider profit sensitivity", "Demand elasticity", "Profit change (%)")
    xmin, xmax = provider[0]["elasticity"], provider[-1]["elasticity"]
    ymin = min(r["profit_change_pct"] for r in provider)
    ymax = max(r["profit_change_pct"] for r in provider)
    scale_y = lambda value: y + h * (value - ymin) / (ymax - ymin)
    c.setStrokeColor(grey); c.setDash(2, 2); c.line(x, scale_y(0), x + w, scale_y(0)); c.setDash()
    pts = [(x + w * (r["elasticity"] - xmin) / (xmax - xmin), scale_y(r["profit_change_pct"])) for r in provider]
    polyline(c, pts, "#6A3D9A")
    crossing = next(r for r in provider if r["profit_change_pct"] >= 0)
    cx = x + w * (crossing["elasticity"] - xmin) / (xmax - xmin)
    cy = scale_y(crossing["profit_change_pct"])
    c.setFillColor(HexColor("#6A3D9A")); c.circle(cx, cy, 2.5, fill=1, stroke=0)
    c.setFont("Helvetica", 6.5); c.setFillColor(black)
    c.drawString(cx - 30, cy + 7, f"Break-even near {crossing['elasticity']:.1f}")

    c.setFont("Helvetica", 6.5); c.setFillColor(HexColor("#555555"))
    c.drawCentredString(255, 10, "Calibrated illustration: default costs and elasticity are assumptions, not empirical estimates.")
    c.showPage(); c.save()
    print(OUT)


if __name__ == "__main__":
    main()
