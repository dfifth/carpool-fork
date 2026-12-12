"""Print the round-7 tables as markdown from the committed result file (no recomputation).

    PYTHONPATH=. python -m bench.optimizer_lab.baseline_estimate_r7_report
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

RESULT = Path(__file__).resolve().parent / "results" / "baseline-estimate-r7.json"


def pct(x, p=1):
    return "-" if x is None else f"{100 * x:.{p}f}%"


def pts(x, p=1):
    return "-" if x is None else f"{100 * x:+.{p}f}"


def apts(x, p=1):
    return "-" if x is None else f"{100 * x:.{p}f}"


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def short(file):
    return file.replace(".json", "").replace("-qwen2.5-1.5b", "")


def main(path=RESULT, out=sys.stdout):
    d = json.loads(Path(path).read_text())
    w = lambda s="": print(s, file=out)  # noqa: E731
    c = d["claims"]
    w("### R7-1 Verdicts (frozen gates of addendum H)")
    w()
    w(table(["claim", "result"], [
        ["S1, in-session individual calls, total tokens (H1a, H1c, H5, H6)", c["S1_verdict"]],
        ["H1a accuracy gates", "holds" if c["H1a"] else "FAILS"],
        ["H1b bill under the run's own cache state", "holds" if c["H1b"] else "FAILS"],
        ["H1c false savings and sign", "holds" if c["H1c"] else "FAILS"],
        ["H2 borrowed F, minimum rule (H1)", "holds" if c["H2_h1"] else "FAILS"],
        ["H2 borrowed F, pair identity (H2)", "holds" if c["H2_h2"] else "FAILS"],
        ["H3 output, S1 / rule O1 (median only)", f"{'holds' if c['H3_s1'] else 'FAILS'} / {'holds' if c['H3_o1'] else 'FAILS'}"],
        ["H4 leave-one-family-out interval", "holds" if c["H4"] else "FAILS"],
        ["H5 wrong-model placebos fail", "holds" if c["H5"] else "FAILS"],
        ["H6 null cases", "holds" if c["H6"] else "FAILS"],
        ["H7 error budget", "holds" if c["H7"] else "FAILS"],
    ]))
    w()
    w(f"Usable runs: {len(d['cases'])}; unusable: {len(d['unusable'])}. Excluded: {', '.join(d['excluded_files'])}; routes {', '.join(d['excluded_routes'])}. "
      f"A/A noise of three repeated local-model baselines on the same 24 items: cv {pct(d['aa_noise']['cv'])}.")
    w()
    w("### R7-2 S1 (n times the mean of the run's own individual calls): total tokens by cell")
    w()
    a = d["H1a"]
    rows = [["pooled", a["pooled"]["n"], pct(a["pooled"]["med_abs_e"]), pct(a["pooled"]["max_abs_e"]), apts(a["pooled"]["med_abs_d"]),
             apts(a["pooled"]["max_abs_d"]), pct(a["pooled"]["mean_e"])]]
    for k, s in a["cells"].items():
        rows.append([k + (" (fails)" if k in a["cells_failing"] else ""), s["n"], pct(s["med_abs_e"]), pct(s["max_abs_e"]), apts(s["med_abs_d"]),
                     apts(s["max_abs_d"]), pct(s["mean_e"])])
    w(table(["cell (backend / family)", "cases", "median abs error of the baseline", "max", "median abs saving-point error", "max", "mean error"], rows))
    w()
    w("### R7-3 H2 (no individual call in the run; F borrowed from the other family of the same backend), runs with no individual call")
    w()
    rows = []
    for key, name in (("h2", "pair identity"), ("h1", "minimum rule")):
        x = d["H2"][key]
        rows.append([name, "all", x["pooled"]["n"], pct(x["pooled"]["med_abs_e"]), pct(x["pooled"]["max_abs_e"]), apts(x["pooled"]["max_abs_d"]), pct(x["pooled"]["mean_e"])])
        for b, s in x["backends"].items():
            rows.append([name, b, s["n"], pct(s["med_abs_e"]), pct(s["max_abs_e"]), apts(s["max_abs_d"]), pct(s["mean_e"])])
    w(table(["F from", "backend", "cases", "median abs error", "max", "max abs saving-point error", "mean error"], rows))
    w()
    w("### R7-4 Every case: true saving, estimates and errors (total tokens), and the quantities that were not claimed")
    w()
    rows = []
    for cs in d["cases"]:
        s1, h2 = cs["est"].get("s1"), cs["est"].get("h2")
        t = (s1 or h2)["total"]
        rows.append([short(cs["file"]), cs["route"], cs["m"], pct(t["s_true"]), pct(s1["total"]["s_hat"]) if s1 else "-",
                     pct(s1["total"]["e"]) if s1 else "-", pct(h2["total"]["s_hat"]) if h2 else "-", pct(h2["total"]["e"]) if h2 else "-",
                     pct(s1["output"]["e"], 0) if s1 and s1.get("output") else "-", pct(s1["cached"]["e"], 0) if s1 and s1.get("cached") else "-",
                     pct(s1["uncached_output"]["e"], 0) if s1 and s1.get("uncached_output") else "-", pct(s1["usd"]["e"], 0) if s1 and s1.get("usd") else "-"])
    w(table(["file", "route", "individual calls", "true saving", "S1 saving", "S1 error", "H2 saving", "H2 error", "S1 output error", "S1 cached error",
             "S1 uncached+output error", "S1 bill error"], rows))
    w()
    b = d["H1b"]["stats"]
    w(f"Bill (S1, cases with a nonzero bill): median abs error {pct(b['med_abs_e'])}, max {pct(b['max_abs_e'])}, mean {pct(b['mean_e'])}. "
      "Cache state differs between a run's individual calls and the counterfactual baseline, so uncached input and the bill are not estimated by this identity.")
    w()
    w("### R7-5 Output tokens (H3), interval (H4), placebos (H5), null cases (H6), error budget (H7)")
    w()
    h3, h4, h5, h7 = d["H3"], d["H4"], d["H5"], d["H7"]
    w(table(["item", "value"], [
        ["output, S1: median / max abs error", f"{pct(h3['s1']['med_abs_e'])} / {pct(h3['s1']['max_abs_e'])} (n {h3['s1']['n']})"],
        ["output, rule O1 (sum of batch outputs): median / max abs error", f"{pct(h3['o1']['med_abs_e'])} / {pct(h3['o1']['max_abs_e'])} (n {h3['o1']['n']})"],
        ["interval: pooled coverage of the baseline total / mean half-width in saving points", f"{pct(h4['pooled_coverage'])} / {100 * h4['mean_half_width']:.1f} (n {h4['n']})"],
        ["interval coverage per cell", "; ".join(f"{k} {pct(v, 0)}" for k, v in h4["cell_coverage"].items())],
        ["placebo P1 (other backend's unit price): median abs error", pct(h5["p1_med_abs_e"], 0)],
        ["placebo P2 (another file's baseline): median abs error", pct(h5["p2_med_abs_e"], 0)],
        ["error budget: cases within 2 cv / sqrt(m)", f"{pct(h7['share_within'], 0)} of {h7['n']}"],
        ["rho^2 of log predicted against log measured baseline", f"{d['descriptive']['rho2_log']:.4f}"],
    ]))
    w()
    w("Null cases (the estimate must not claim a saving where the truth is a loss):")
    w()
    w(table(["file", "route", "true saving", "estimated", "difference in points"],
            [[short(x["file"]), x["route"], pct(x["s_true"]), pct(x["s_hat"]), pts(x["d"])] for x in d["H6"]["cases"]]))
    w()
    w("Rectifier (mean relative error of the baseline estimate, reported and never applied):")
    w()
    w(table(["backend (estimator)", "cases", "mean error"], [[k, v["n"], pct(v["mean_e"], 2)] for k, v in d["descriptive"]["rectifier_by_backend_and_estimator"].items()]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
