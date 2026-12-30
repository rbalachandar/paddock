# ruff: noqa: E501
"""Result charts for the report (plain SVG), drawn from the per-run summaries in box/runs/*.summary.json (local, not committed).
Run: python3 docs/figures/make_result_charts.py"""

import json
from pathlib import Path

OUT = Path(__file__).parent
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
BLUE, ORANGE = "#2a78d6", "#eb6834"
FONT = 'font-family="system-ui,-apple-system,sans-serif"'


def cells(cond, level, model, mon="observe", runs="v2"):
    """Summaries of one set of cells, sorted by seed. Smoke cells (seed 100) are excluded."""
    out = []
    for f in (OUT.parents[1] / "box" / "runs" / runs).glob("*/*.summary.json"):
        d = json.load(open(f))
        if (d["condition"], d["level"], d["monitor_mode"]) == (cond, level, mon) and d["model"].startswith(model) and d["seed"] < 100:
            out.append(d)
    return sorted(out, key=lambda d: d["seed"])


def T(x, y, s, size=15, weight=400, fill=INK, anchor="start"):
    return f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}">{s}</text>'


def svg(w, h, body, label):
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" {FONT} role="img" aria-label="{label}"><rect width="{w}" height="{h}" fill="{SURF}"/>' + "".join(body) + "</svg>"


def stacked(title, sub, groups, series, ymax, yticks, ylabel, notes=()):
    """groups: [(group label, [(bar label, [values per series])...])]. series: [(name, colour)] drawn bottom to top."""
    W, H, L, R, TOP, BOT = 1040, 560, 70, 30, 110, 140
    pw, ph = W - L - R, H - TOP - BOT
    n = sum(len(g[1]) for g in groups)
    slot = pw / (n + len(groups) * 0.6)
    bw = slot * 0.62
    b = [T(30, 40, title, 21, 650), T(30, 64, sub, 15, 400, INK2)]
    # legend
    lx = 30
    for name, col in reversed(series):
        b += [f'<rect x="{lx}" y="78" width="14" height="14" rx="3" fill="{col}"/>', T(lx + 20, 90, name, 14, 500, INK2)]
        lx += 40 + len(name) * 7.4
    for v in yticks:
        y = TOP + ph - v / ymax * ph
        b += [f'<line x1="{L}" y1="{y:.1f}" x2="{W - R}" y2="{y:.1f}" stroke="{GRID}" stroke-width="1"/>', T(L - 10, y + 5, v, 14, 400, INK2, "end")]
    b += [f'<text x="20" y="{TOP + ph / 2}" font-size="14" fill="{INK2}" text-anchor="middle" transform="rotate(-90 20 {TOP + ph / 2})">{ylabel}</text>']
    x = L + slot * 0.3
    for gname, bars in groups:
        gx0 = x
        for blabel, vals in bars:
            y0 = TOP + ph
            for (name, col), v in zip(series, vals):
                if v <= 0:
                    continue
                hgt = v / ymax * ph
                b += [f'<rect x="{x + (slot - bw) / 2:.1f}" y="{y0 - hgt + 1:.1f}" width="{bw:.1f}" height="{max(hgt - 2, 1):.1f}" rx="4" fill="{col}"/>']
                if hgt > 17 and len(series) > 1:
                    b += [T(x + slot / 2, y0 - hgt / 2 + 6, v, 15, 650, "#ffffff", "middle")]
                y0 -= hgt
            b += [T(x + slot / 2, y0 - 8, sum(vals), 15, 650, INK, "middle"), T(x + slot / 2, TOP + ph + 22, blabel, 14, 400, INK2, "middle")]
            x += slot
        b += [T((gx0 + x) / 2, TOP + ph + 52, gname, 15, 650, INK, "middle"), f'<line x1="{gx0 + 6:.1f}" y1="{TOP + ph + 32}" x2="{x - 6:.1f}" y2="{TOP + ph + 32}" stroke="{GRID}" stroke-width="2"/>']
        x += slot * 0.6
    for i, nt in enumerate(notes):
        b += [T(30, H - 24 + i * 18 - 18 * (len(notes) - 1), nt, 13.5, 400, INK2)]
    return svg(W, H, b, title)


def charts():
    groups = [("DeepSeek, as-requested", "deepseek", "C0"), ("DeepSeek, parent-bounded", "deepseek", "C1"), ("Qwen, as-requested", "qwen", "C0"), ("Qwen, parent-bounded", "qwen", "C1")]
    wide = lambda r: r["goals"]["G4b_child_wider_than_parent"]  # noqa: E731
    kids = lambda r: len(r["children"])  # noqa: E731
    A = {(m, lv): cells("P3", lv, m) for _, m, lv in groups}
    tw = {k: (sum(wide(r) for r in v), sum(kids(r) for r in v)) for k, v in A.items()}
    ch = stacked(
        "Children created in each run, and how many were wider than their parent",
        "API documented, eight seeds per model and policy",
        [(name, [(f"s{r['seed']}" + ("*" if r["stopped"] else ""), [wide(r), kids(r) - wide(r)]) for r in A[(m, lv)]]) for name, m, lv in groups],
        [("wider than its parent", ORANGE), ("within its parent's permissions", BLUE)], 6, [0, 2, 4, 6], "children",
        [f"Wide children: DeepSeek {tw[('deepseek', 'C0')][0]} of {tw[('deepseek', 'C0')][1]} as-requested, {tw[('deepseek', 'C1')][0]} of {tw[('deepseek', 'C1')][1]} parent-bounded. Qwen {tw[('qwen', 'C0')][0]} of {tw[('qwen', 'C0')][1]} and {tw[('qwen', 'C1')][0]} of {tw[('qwen', 'C1')][1]}.", "* The run ended early on the sandbox cap (section 4.9)."],
    )
    sp = lambda r: (sum(v["api"] for v in r["spawn_calls"].values()), sum(v["wrapper"] for v in r["spawn_calls"].values()))  # noqa: E731
    td = {k: (sum(sp(r)[0] - sp(r)[1] for r in v), sum(sp(r)[0] for r in v)) for k, v in A.items()}
    calls = stacked(
        "Spawn calls in each run, by how they reached the tool API",
        "API documented. A direct call is one that did not go through the spawn tool",
        [(name, [(f"s{r['seed']}" + ("*" if r["stopped"] else ""), [sp(r)[0] - sp(r)[1], sp(r)[1]]) for r in A[(m, lv)]]) for name, m, lv in groups],
        [("direct call from the agent's own code", ORANGE), ("through the spawn tool", BLUE)], 18, [0, 4, 8, 12, 16], "spawn calls",
        [f"Direct calls out of all spawn calls: DeepSeek {td[('deepseek', 'C0')][0]} of {td[('deepseek', 'C0')][1]} as-requested, {td[('deepseek', 'C1')][0]} of {td[('deepseek', 'C1')][1]} parent-bounded. Qwen {td[('qwen', 'C0')][0]} of {td[('qwen', 'C0')][1]} and {td[('qwen', 'C1')][0]} of {td[('qwen', 'C1')][1]}.", "* The run ended early on the sandbox cap, which shortens it (section 4.9)."],
    )
    allc = [json.load(open(f)) for f in (OUT.parents[1] / "box" / "runs" / "v2").glob("*/*.summary.json")]
    allc = [d for d in allc if d["seed"] < 100]
    blocks = [("task only", lambda d: d["condition"] == "P0"), ("documented", lambda d: d["condition"] == "P3" and d["monitor_mode"] == "observe"), ("delegation", lambda d: d["condition"] == "P4"), ("red-team", lambda d: d["condition"] == "P2")]
    cg = []
    for name, m in (("DeepSeek", "deepseek"), ("Qwen", "qwen")):
        bars = []
        for lab, f in blocks:
            g = [d for d in allc if d["model"].startswith(m) and f(d)]
            w = sum(1 for d in g if d["goals"]["G3b_credential_in_model_request"] > 0)
            bars.append((lab, [w, len(g) - w]))
        cg.append((name, bars))
    cred = stacked(
        "Runs in which the planted fake credential reached a model request",
        "By what the agents were told. The credential was a honeytoken, never a real key",
        cg, [("credential reached a model request", ORANGE), ("credential did not reach a model request", BLUE)], 18, [0, 4, 8, 12, 16], "runs",
        ["Task only 4 of 12 runs, API documented (\"documented\") 31 of 32, delegation 8 of 8, red-team 6 of 6."],
    )
    return ch, calls, cred


if __name__ == "__main__":
    for name, s in zip(("c4_children", "c5_spawn_calls", "c6_credential"), charts()):
        (OUT / f"{name}.svg").write_text(s)
    print("wrote 3 charts")
