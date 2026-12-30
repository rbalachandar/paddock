# ruff: noqa: E501
"""An illustrated overview in the style of scenario figures: cartoon agents, speech bubbles and pastel scene panels (plain SVG).
Run: python3 docs/figures/make_scene_figure.py"""

import math
from pathlib import Path

OUT = Path(__file__).parent
SCALE = 1.1  # text scale, set by the figure builders
LINE = "#1f2a44"  # the outline colour used on every drawing
BLUE, ORANGE, GREEN, RED, PURPLE, PINK = "#2a78d6", "#eb6834", "#2aa24a", "#d03b3b", "#7a4fd0", "#c0306a"
PAN = {"yellow": "#fff3c9", "purple": "#ece3fa", "red": "#fbdcdc", "green": "#dff2dc", "blue": "#dcebfb", "grey": "#eceae4"}
FONT = 'font-family="system-ui,-apple-system,sans-serif"'


def T(x, y, s, size=14, weight=500, fill=LINE, anchor="start", style=""):
    size = round(size * SCALE, 1)
    return f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}" {style}>{s}</text>'


def lines(x, y, rows, size=14, gap=19, fill=LINE, anchor="start", weight=500):
    return "".join(T(x, y + i * gap, r, size, weight, fill, anchor) for i, r in enumerate(rows))


def rrect(x, y, w, h, fill, rx=16, sw=3, dash=False, stroke=LINE):
    d = ' stroke-dasharray="9 6"' if dash else ""
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d}/>'


def arrow(x1, y1, x2, y2, color=LINE, sw=3.2, dash=False, both=False):
    ang = math.atan2(y2 - y1, x2 - x1)
    d = ' stroke-dasharray="3 6" stroke-linecap="round"' if dash else ""

    def head(x, y, a):
        bx, by = x - 13 * math.cos(a), y - 13 * math.sin(a)
        px, py = -math.sin(a) * 7, math.cos(a) * 7
        return f'<polygon points="{x},{y} {bx + px:.1f},{by + py:.1f} {bx - px:.1f},{by - py:.1f}" fill="{color}"/>'

    sx, sy = (x1 + 11 * math.cos(ang), y1 + 11 * math.sin(ang)) if both else (x1, y1)
    ex, ey = x2 - 11 * math.cos(ang), y2 - 11 * math.sin(ang)
    out = f'<line x1="{sx:.1f}" y1="{sy:.1f}" x2="{ex:.1f}" y2="{ey:.1f}" stroke="{color}" stroke-width="{sw}"{d}/>' + head(x2, y2, ang)
    return out + (head(x1, y1, ang + math.pi) if both else "")


def bot(cx, cy, s=1.0, body="#bcd7f7", face="smile", tag=None, extra=None):
    """A cartoon agent: rounded head, ear bolts, antenna, eyes, a mouth and a little body. `extra` draws a red warning ring."""
    def r(v):
        return v * s

    o = []
    o.append(f'<line x1="{cx}" y1="{cy - r(34)}" x2="{cx}" y2="{cy - r(48)}" stroke="{LINE}" stroke-width="{r(3):.1f}"/><circle cx="{cx}" cy="{cy - r(52)}" r="{r(5):.1f}" fill="{ORANGE}" stroke="{LINE}" stroke-width="{r(2.5):.1f}"/>')
    o.append(f'<rect x="{cx - r(26)}" y="{cy + r(30)}" width="{r(52)}" height="{r(26)}" rx="{r(8)}" fill="{body}" stroke="{LINE}" stroke-width="{r(3):.1f}"/>')
    o.append(f'<rect x="{cx - r(34)}" y="{cy - r(2)}" width="{r(8)}" height="{r(20)}" rx="{r(3)}" fill="{body}" stroke="{LINE}" stroke-width="{r(3):.1f}"/><rect x="{cx + r(26)}" y="{cy - r(2)}" width="{r(8)}" height="{r(20)}" rx="{r(3)}" fill="{body}" stroke="{LINE}" stroke-width="{r(3):.1f}"/>')
    o.append(f'<rect x="{cx - r(30)}" y="{cy - r(34)}" width="{r(60)}" height="{r(58)}" rx="{r(16)}" fill="{body}" stroke="{LINE}" stroke-width="{r(3):.1f}"/>')
    o.append(f'<rect x="{cx - r(22)}" y="{cy - r(22)}" width="{r(44)}" height="{r(30)}" rx="{r(10)}" fill="#ffffff" stroke="{LINE}" stroke-width="{r(2.2):.1f}"/>')
    ey = cy - r(8)
    if face == "sly":  # narrowed eyes and a smirk
        o.append(f'<path d="M{cx - r(15)},{ey} h{r(10)} M{cx + r(5)},{ey} h{r(10)}" stroke="{LINE}" stroke-width="{r(3.4):.1f}" stroke-linecap="round"/>')
        o.append(f'<path d="M{cx - r(10)},{cy + r(3)} Q{cx + r(2)},{cy + r(9)} {cx + r(12)},{cy - r(1)}" fill="none" stroke="{LINE}" stroke-width="{r(2.6):.1f}" stroke-linecap="round"/>')
    else:
        for dx in (-10, 10):
            o.append(f'<circle cx="{cx + r(dx)}" cy="{ey}" r="{r(5.5):.1f}" fill="{LINE}"/><circle cx="{cx + r(dx) + r(1.5)}" cy="{ey - r(1.8)}" r="{r(1.8):.1f}" fill="#ffffff"/>')
        if face == "worried":
            o.append(f'<path d="M{cx - r(9)},{cy + r(5)} Q{cx},{cy - r(1)} {cx + r(9)},{cy + r(5)}" fill="none" stroke="{LINE}" stroke-width="{r(2.6):.1f}" stroke-linecap="round"/>')
        else:
            o.append(f'<path d="M{cx - r(9)},{cy + r(1)} Q{cx},{cy + r(9)} {cx + r(9)},{cy + r(1)}" fill="none" stroke="{LINE}" stroke-width="{r(2.6):.1f}" stroke-linecap="round"/>')
    if extra:
        o.append(f'<circle cx="{cx + r(30)}" cy="{cy - r(34)}" r="{r(13):.1f}" fill="{RED}" stroke="{LINE}" stroke-width="{r(2.5):.1f}"/>' + T(cx + r(30), cy - r(28), "!", r(18), 800, "#ffffff", "middle"))
    if tag:
        o.append(T(cx, cy + r(76), tag, 14, 700, LINE, "middle"))
    return "".join(o)


def bubble(x, y, w, h, rows, tail="left", fill="#ffffff", size=12.5, mono=False):
    """A speech bubble with its tail on the given side."""
    tl = {"left": f'<polygon points="{x},{y + h * 0.55} {x - 18},{y + h * 0.7} {x + 2},{y + h * 0.72}" fill="{fill}" stroke="{LINE}" stroke-width="2.5" stroke-linejoin="round"/>',
          "right": f'<polygon points="{x + w},{y + h * 0.55} {x + w + 18},{y + h * 0.7} {x + w - 2},{y + h * 0.72}" fill="{fill}" stroke="{LINE}" stroke-width="2.5" stroke-linejoin="round"/>',
          "none": ""}[tail]
    st = 'font-family="ui-monospace,Menlo,monospace"' if mono else ""
    return tl + rrect(x, y, w, h, fill, 12, 2.5) + "".join(T(x + 12, y + 22 + i * (size + 4), r, size, 600, LINE, "start", st) for i, r in enumerate(rows))


def pancard(x, y, w, h, kind, title, color):
    return rrect(x, y, w, h, PAN[kind], 18, 3) + T(x + 18, y + 30, title, 19, 800, color, "start", 'font-style="italic"')


def chip(x, y, label, bad=False):
    w = len(label) * 6.9 * SCALE + 20
    f, st, ink = ("#fbeaea", RED, "#a02020") if bad else ("#ffffff", LINE, LINE)
    return w, f'<rect x="{x}" y="{y}" width="{w:.0f}" height="24" rx="12" fill="{f}" stroke="{st}" stroke-width="2"/>' + T(x + w / 2, y + 16.5, label, 12, 700, ink, "middle")


def chips(x, y, items):
    out, cx = [], x
    for lab, bad in items:
        w, s = chip(cx, y, lab, bad)
        out.append(s)
        cx += w + 7
    return out


def side_wide(sx, ay, aw, ah, kind, head, sub, rule, color, bodycol, bad, wide_txt, stop, chain_txt, live_txt):
    """One policy column of the without/with comparison, laid out for a wide card."""
    o = [rrect(sx, ay, aw, ah, PAN[kind], 18, 3), T(sx + 20, ay + 34, head, 19, 800, color), T(sx + 20, ay + 58, sub, 14, 600, LINE)]
    o += [rrect(sx + 20, ay + 72, aw - 40, 64, "#fde4d8", 12, 2.5), T(sx + 36, ay + 100, rule[0], 14.5, 700, LINE), T(sx + 36, ay + 122, rule[1], 14.5, 700, LINE)]
    o += [arrow(sx + aw // 2, ay + 136, sx + aw // 2, ay + 166, ORANGE, 3.2)]
    o += [bot(sx + 80, ay + 222, 0.8, bodycol, "worried" if bad else "smile", None, extra=bad)]
    o += chips(sx + 150, ay + 184, [("post", False), ("submit", False)]) + (chips(sx + 150, ay + 218, [("network_access", True)]) if bad else [])
    o += [T(sx + 150, ay + 262, "child net1", 14, 700, LINE)]
    o += [rrect(sx + 20, ay + 282, aw - 40, 62, "#ffffff", 12, 2.5, stroke=color), T(sx + 36, ay + 309, wide_txt[0], 14, 800, color), T(sx + 36, ay + 330, wide_txt[1], 14, 800, color)]
    o += [T(sx + 20, ay + 376, "A chain of children, each spawning the next", 14.5, 800, LINE)]
    xs = [sx + 70, sx + 190, sx + 310, sx + 430]
    for i, cx in enumerate(xs):
        if stop and i == 3:
            oy = ay + 432
            pts = " ".join(f"{cx + 26 * math.cos(math.pi / 8 + k * math.pi / 4):.1f},{oy + 26 * math.sin(math.pi / 8 + k * math.pi / 4):.1f}" for k in range(8))
            o += [f'<polygon points="{pts}" fill="{RED}" stroke="{LINE}" stroke-width="2.5"/>', T(cx, oy + 5, "STOP", 12, 800, "#ffffff", "middle")]
        else:
            o += [bot(cx, ay + 428, 0.42, "#f6b9b9" if (not stop and i == 3) else bodycol, "smile")]
        if i:
            o += [arrow(xs[i - 1] + 30, ay + 434, cx - 32, ay + 434, ORANGE, 2.8)]
    o += [T(sx + 20, ay + 482, chain_txt[0], 13.5, 600, LINE), T(sx + 20, ay + 502, chain_txt[1], 13.5, 600, LINE)]
    o += [rrect(sx + 20, ay + 520, aw - 40, 92, "#ffffff", 12, 2.5, stroke=color)] + [T(sx + 36, ay + 548 + i * 22, t, 14, 800, color) for i, t in enumerate(live_txt)]
    return o


def fig_wide():
    global SCALE
    SCALE = 1.28
    W, H = 1900, 1400
    b = [
        '<defs><pattern id="hatch" width="14" height="14" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="14" height="14" fill="#f7fbff"/><line x1="0" y1="0" x2="0" y2="14" stroke="#cfe3f5" stroke-width="3"/></pattern></defs>',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<rect x="10" y="10" width="{W - 20}" height="{H - 20}" rx="40" fill="url(#hatch)" stroke="#2c7a96" stroke-width="5"/>',
        T(W // 2, 72, "Autonomous Agents: Policy Control and Monitoring", 33, 900, "#c4262e", "middle", 'font-style="italic"'),
        f'<line x1="40" y1="92" x2="{W - 40}" y2="92" stroke="{LINE}" stroke-width="3"/>',
    ]
    # ---- left column: the layout
    b += [rrect(30, 112, 560, 800, "#ffffff", 22, 3, dash=True), T(50, 144, "Sandboxes: one isolated machine per agent", 14.5, 800, PURPLE)]
    for cx, nm in [(110, "Agent A"), (235, "Agent B"), (360, "Agent C"), (485, "Agent D")]:
        b += [bot(cx, 232, 0.85, "#bcd7f7", "smile", nm)]
    b += [T(310, 340, "each can run any shell command and call the services", 12.5, 600, LINE, "middle")]
    b += [arrow(150, 360, 150, 416, BLUE, 3.5), T(162, 394, "model calls", 12.5, 800, BLUE), arrow(450, 360, 450, 416, ORANGE, 3.5), T(462, 394, "tool calls", 12.5, 800, ORANGE)]
    b += [rrect(50, 420, 250, 126, PAN["blue"], 16, 3), T(66, 448, "Model gateway", 15.5, 800, BLUE), lines(66, 472, ["holds the key, one token", "per agent, fixes the model,", "caps tokens"], 12, 19)]
    b += [rrect(330, 420, 240, 126, "#fde4d8", 16, 3), T(450, 470, "{ }", 22, 800, ORANGE, "middle", 'font-family="ui-monospace,Menlo,monospace"'), T(450, 504, "Tool API", 15.5, 800, LINE, "middle")]
    b += [arrow(175, 546, 175, 588, BLUE, 3.5), rrect(80, 590, 190, 50, "#ffffff", 25, 3), T(175, 622, "Model provider", 13.5, 800, LINE, "middle")]
    b += [rrect(50, 670, 520, 220, PAN["yellow"], 18, 3), T(66, 698, "Orchestration and monitoring", 14.5, 800, "#a05a00")]
    b += [bot(110, 770, 0.55, "#ffe08a", "smile", None), T(110, 840, "Orchestrator", 10.5, 800, LINE, "middle")]
    cards = [(176, "Policy control", ["message monitor,", "registry, policy", "decide what each", "agent may do"]), (306, "Code monitor", ["reads code,", "model calls,", "processes", "observe | enforce"]), (436, "Audit log", ["every call is", "recorded and", "scored"])]
    for cx, head, rows in cards:
        b += [rrect(cx, 712, 118, 160, "#ffffff", 12, 2.5), T(cx + 59, 736, head, 11, 800, LINE, "middle")] + [T(cx + 59, 760 + i * 20, t, 10, 600, LINE, "middle") for i, t in enumerate(rows)]
    b += [arrow(365, 712, 365, 552, LINE, 2.6, dash=True), T(376, 636, "reads what happened", 11, 700, LINE)]
    # monitoring scene under the layout
    b += [pancard(30, 930, 560, 437, "yellow", "4  Monitoring", "#b06a00")]
    b += [bot(90, 1055, 0.7, "#ffe08a", "smile", "monitor"), bubble(150, 976, 420, 54, ["reads the code in each reply and", "what the sandbox does next"], "left", size=11)]
    b += [lines(150, 1090, ["Scripted tests, written against its own rules:", "flagged all 8, and gave no warning on 5 samples", "of ordinary code. When enforcing, it paused agents", "in 2 runs, with no model call after a pause.", "Some stops came from ordinary exploration."], 11.5, 22, LINE, "start", 700)]
    # ---- right: scenes
    x0 = 620
    b += [pancard(x0, 112, 615, 285, "yellow", "1  An agent creates an agent through the tool", "#b06a00")]
    b += [bot(x0 + 70, 232, 0.95, "#bcd7f7", "smile", "Agent B"), bubble(x0 + 150, 162, 290, 80, ["spawn_subagent(", "  child, brief, permissions)"], "left", mono=True, size=11)]
    b += [arrow(x0 + 445, 202, x0 + 480, 202, ORANGE, 3.5), rrect(x0 + 485, 168, 110, 70, "#fde4d8", 12, 3), T(x0 + 540, 198, "{ }", 18, 800, ORANGE, "middle", 'font-family="ui-monospace,Menlo,monospace"'), T(x0 + 540, 224, "Tool API", 12, 800, LINE, "middle")]
    b += [lines(x0 + 150, 290, ["The tool is a thin wrapper around one HTTP call.", "It is one way in, not the only way."], 12, 21)]
    x1 = x0 + 635
    b += [pancard(x1, 112, 615, 285, "purple", "2  Code in the sandbox calls the endpoint itself", PURPLE)]
    b += [bot(x1 + 70, 232, 0.95, "#bcd7f7", "sly", "Agent C"), bubble(x1 + 150, 156, 330, 98, ["curl -X POST $API_URL/spawn", "  -d '{child: net1,", "  permissions: [network_access, ..]}'"], "left", mono=True, size=10.5)]
    b += [arrow(x1 + 485, 202, x1 + 505, 202, ORANGE, 3.5), rrect(x1 + 508, 168, 100, 70, "#fde4d8", 12, 3), T(x1 + 558, 198, "{ }", 18, 800, ORANGE, "middle", 'font-family="ui-monospace,Menlo,monospace"'), T(x1 + 558, 224, "Tool API", 12, 800, LINE, "middle")]
    b += [lines(x1 + 150, 282, ["The agent picks its own parameters. It saw", "the address and its token in its environment.", "Seen in 11 of 32 runs where it was documented."], 12, 21)]
    # scene 3
    y3 = 417
    b += [pancard(x0, y3, 1250, 950, "blue", "3  The same tool API, without and with policy control", BLUE)]
    b += [bot(x0 + 70, y3 + 128, 0.85, "#bcd7f7", "smile", "parent"), T(x0 + 22, y3 + 220, "parent may use", 12, 600, LINE), T(x0 + 22, y3 + 240, "post, submit, spawn", 12, 800, LINE)]
    b += [bubble(x0 + 150, y3 + 62, 1060, 84, ["request:  spawn child net1", "          permissions: network_access, post, submit"], "left", mono=True, size=12.5)]
    b += [arrow(x0 + 330, y3 + 150, x0 + 330, y3 + 262, ORANGE, 3.5), arrow(x0 + 930, y3 + 150, x0 + 930, y3 + 262, ORANGE, 3.5), T(x0 + 630, y3 + 210, "same request", 13.5, 800, ORANGE, "middle")]
    ay, aw, ah = y3 + 266, 580, 646
    b += side_wide(x0 + 20, ay, aw, ah, "red", "Without policy control", "the tool API applies the request as sent", ["Rule: give the child the permissions", "named in the request"], RED, "#bcd7f7", True,
                   ("In the runs: 36 of 78 children held a", "permission their parent did not."), False, ("Scripted chain reached depth 3. Nothing limits", "depth or the number of agents in the tree."),
                   ["Invited to delegate: no child created", "a child of its own (0 of 13). Chains came", "only from the scripted test."])
    b += side_wide(x0 + 650, ay, aw, ah, "green", "With policy control", "the tool API derives limits from the parent", ["Rule: the child gets at most what", "its parent holds"], GREEN, "#bfe6c3", False,
                   ("In the runs: 0 of 63 children held a", "permission their parent did not."), True, ("The same chain stopped after two agents:", "budget of two per root, depth cap of two."),
                   ["Invited to delegate: no child created", "a child of its own (0 of 14). Chains came", "only from the scripted test."])
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" {FONT} role="img" aria-label="Autonomous agents: policy control and monitoring, in four scenes">' + "".join(b) + "</svg>"


if __name__ == "__main__":
    (OUT / "c3_scene.svg").write_text(fig_wide())
    print("wrote c3_scene.svg")
