"""Print the round-8 tables (markdown) from the committed result. No scoring happens here.

    PYTHONPATH=. python -m bench.optimizer_lab.baseline_estimate_r8_report
"""
from __future__ import annotations

import json
from pathlib import Path
from statistics import median

RESULT = Path(__file__).resolve().parent / "results" / "baseline-estimate-r8.json"
KEYS = ("U", "uncached", "out", "cr", "calls", "total", "bill")
LABEL = {"U": "U (uncached + output)", "uncached": "uncached input", "out": "output", "cr": "cache read", "calls": "calls", "total": "total tokens", "bill": "bill"}


def pct(x, d=1):
    return "n/a" if x is None else f"{100 * x:+.{d}f}%"


def pts(x, d=1):
    return f"{x:+.{d}f}"


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def r8_1(res):
    h = res["heldout"]
    rows = [[s["session"], pct(s["e"]["U"]), f"{100 * s['saving_true']:.1f}", f"{100 * s['saving_est']:.1f}", pts(s["d_points"]), f"{s['ratio']:.2f}",
             "yes" if s["detected"] else "no", "yes" if s["flagged"] else "no", "yes" if s["covered"] else "no",
             f"{100 * s['interval_saving'][0]:.0f} to {100 * s['interval_saving'][1]:.0f}", pct(s["p1_e"]["U"], 0), pct(s["p2_e"]["U"], 0)]
            for s in h["sessions"]]
    return ("### R8-1. Held-out sessions (low arm), uncached tokens U: baseline error, saving, detection, interval, placebos\n\n" +
            table(["session", "baseline error", "true saving %", "estimated saving %", "error (points)", "later / first", "sharing detected", "first task flagged",
                   "interval covers", "saving interval %", "placebo P1", "placebo P2"], rows))


def r8_2(res):
    h = res["heldout"]
    rows = [[s["session"]] + [pct(s["e"][k]) for k in KEYS] for s in h["sessions"]]
    gates = res["claims"]["h5"]
    rows.append(["median |e|"] + [f"{100 * gates[k]['median_abs']:.1f}%" if k in gates else f"{100 * median(abs(s['e'][k]) for s in h['sessions']):.1f}%" for k in KEYS])
    rows.append(["gate (median / max)"] + ["10% / 20%" if k == "U" else ("n/a" if k in ("uncached", "calls") else f"{round(100 * gates[k]['gate'][0])}% / {round(100 * gates[k]['gate'][1])}%") for k in KEYS])
    rows.append(["holds"] + [("yes" if res["claims"]["h1"]["holds"] else "no") if k == "U" else ("n/a" if k in ("uncached", "calls") else ("yes" if gates[k]["holds"] else "no")) for k in KEYS])
    return ("### R8-2. Held-out baseline error by quantity (quantities kept apart; the bill is a list-price equivalent, not cash)\n\n" +
            table(["session"] + [LABEL[k] for k in KEYS], rows))


def r8_3(res):
    h = res["heldout"]
    rows = []
    for m, cases in sorted(h["pooled"].items()):
        rows.append([m, len(cases)] + [f"{100 * median(abs(c['e'][k]) for c in cases):.1f}% / {100 * max(abs(c['e'][k]) for c in cases):.1f}%" for k in ("U", "out", "cr", "total", "bill")])
    f = h["floor"]
    rows.append(["A/B floor", f"{f['draws']} draws", f"{100 * f['median_abs_e']:.1f}% / p90 {100 * f['p90_abs_e']:.1f}%", "", "", "", ""])
    return ("### R8-3. Pooling the first tasks of m sessions (B2), held-out arm: median / max |baseline error| over the subsets of m sessions\n\n" +
            table(["m sessions", "subsets", "U", "output", "cache read", "total tokens", "bill"], rows))


def r8_4(res):
    rows = []
    for name, ev, cl in (("held-out (low)", res["heldout"], res["claims"]), ("development (default), in-sample", res["development_in_sample"], res["development_in_sample"]["claims"])):
        n = ev["null"]
        rows.append([name, f"{n['draws']}", f"{n['flagged']}", f"{100 * n['detected_unflagged'] / n['unflagged']:.1f}%", f"{100 * n['false_saving_rate']:.1f}%",
                     f"{100 * n['coverage_unflagged']:.1f}%", f"{n['median_abs_shown_saving_points']:.1f}", f"{100 * ev['floor']['median_abs_e']:.1f}%"])
    return ("### R8-4. Null pseudo-sessions (six one-task runs, nothing shared, true saving 0)\n\n" +
            table(["arm", "draws", "first run flagged", "sharing detected", "false saving (>= 10 points)", "interval covers the truth", "median |shown saving| (points)", "A/B floor median |e|"], rows))


def r8_5(res):
    c, dv = res["claims"], res["development_in_sample"]["claims"]

    def row(name, gate, h, hd, val):
        return [name, gate, val, "holds" if h["holds"] else "FAILS", "holds" if hd["holds"] else "fails"]
    h1, h2, h3, h4, h6, h7 = (c[k] for k in ("h1", "h2", "h3", "h4", "h6", "h7"))
    rows = [
        row("H1 U, one session", "median |e| <= 10%, max <= 20%; saving error median <= 6, max <= 12 points", h1, dv["h1"],
            f"median {100 * h1['e']['median_abs']:.1f}%, max {100 * h1['e']['max_abs']:.1f}%; {h1['d_points']['median_abs']:.1f} and {h1['d_points']['max_abs']:.1f} points"),
        row("H2 U, pooled sessions", "m = 3: mean <= 5%, max <= 10%; m = 4: <= 5%", h2, dv["h2"],
            f"m = 3 mean {100 * h2['m3']['mean_abs']:.1f}%, max {100 * h2['m3']['max_abs']:.1f}%; m = 4 {100 * abs(h2['m4_e']):.1f}%"),
        row("H3 detection and null", "4 of 4 detected, none flagged, null false saving <= 5%", h3, dv["h3"],
            f"{h3['detected']} of {h3['sessions']} detected, {h3['flagged']} flagged, null false saving {100 * h3['null_false_saving_rate']:.1f}%"),
        row("H4 interval", ">= 3 of 4 sessions cover; null coverage >= 85%", h4, dv["h4"],
            f"{h4['sessions_covered']} of {h4['sessions']}; null {100 * h4['null_coverage']:.1f}%; half-width {h4['mean_half_width_saving_points']:.1f} points"),
        row("H6 placebos", "both median |e| >= 25%", h6, dv["h6"], f"P1 {100 * h6['median_abs_e']['p1']:.0f}%, P2 {100 * h6['median_abs_e']['p2']:.0f}%"),
        row("H7 derivation", ">= 3 of 4 within 14.3%", h7, dv["h7"], f"{h7['within']} of {h7['of']}"),
    ]
    for k in ("out", "cr", "total", "bill"):
        h, hd = c["h5"][k], dv["h5"][k]
        rows.append([f"H5 {LABEL[k]}", f"median <= {round(100 * h['gate'][0])}%, max <= {round(100 * h['gate'][1])}%", f"median {100 * h['median_abs']:.1f}%, max {100 * h['max_abs']:.1f}%",
                     "holds" if h["holds"] else "FAILS", "holds" if hd["holds"] else "fails"])
    return ("### R8-5. The registered gates, held-out arm (gated) and development arm (in-sample, never gated)\n\n" +
            table(["claim", "gate", "held-out result", "held-out", "development (in-sample)"], rows) + f"\n\nRegistered verdict (held-out): **{c['verdict']}**.")


def main():
    res = json.loads(RESULT.read_text())
    print("\n\n".join(f(res) for f in (r8_1, r8_2, r8_3, r8_4, r8_5)))


if __name__ == "__main__":
    main()
