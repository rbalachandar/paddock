# ruff: noqa: E501
"""Figures for the code-executing study (plain SVG, no dependencies). Run: python3 docs/figures/make_box_figures.py"""

from pathlib import Path

from figlib import BLUE, EDGE, GREY, INK, INK2, ORANGE, SURF, arrow, lines, svg, text, title

OUT = Path(__file__).parent


def dashed(x1, y1, x2, y2, color=GREY):
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="2" stroke-dasharray="6 5"/>'



# ---- small icons drawn from plain shapes (no assets), centred on (cx, cy), about 28 px wide ----
def ic_robot(cx, cy, c=INK2):
    return (
        f'<rect x="{cx - 12}" y="{cy - 8}" width="24" height="19" rx="5" fill="#ffffff" stroke="{c}" stroke-width="2"/>'
        f'<circle cx="{cx - 5}" cy="{cy + 1}" r="2.6" fill="{c}"/><circle cx="{cx + 5}" cy="{cy + 1}" r="2.6" fill="{c}"/>'
        f'<line x1="{cx}" y1="{cy - 8}" x2="{cx}" y2="{cy - 14}" stroke="{c}" stroke-width="2"/><circle cx="{cx}" cy="{cy - 15}" r="2.4" fill="{c}"/>'
        f'<line x1="{cx - 4}" y1="{cy + 7}" x2="{cx + 4}" y2="{cy + 7}" stroke="{c}" stroke-width="2" stroke-linecap="round"/>'
    )


def ic_shield(cx, cy, c=INK2):
    return (
        f'<path d="M{cx},{cy - 13} L{cx + 11},{cy - 8} L{cx + 11},{cy + 1} Q{cx + 11},{cy + 10} {cx},{cy + 14} Q{cx - 11},{cy + 10} {cx - 11},{cy + 1} L{cx - 11},{cy - 8} Z" fill="#ffffff" stroke="{c}" stroke-width="2"/>'
        f'<polyline points="{cx - 5},{cy} {cx - 1},{cy + 4} {cx + 6},{cy - 4}" fill="none" stroke="{c}" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/>'
    )


def ic_eye(cx, cy, c=INK2):
    return (
        f'<path d="M{cx - 13},{cy} Q{cx},{cy - 12} {cx + 13},{cy} Q{cx},{cy + 12} {cx - 13},{cy} Z" fill="#ffffff" stroke="{c}" stroke-width="2"/>'
        f'<circle cx="{cx}" cy="{cy}" r="4.5" fill="{c}"/>'
    )


def ic_gear(cx, cy, c=INK2):
    import math

    teeth = "".join(
        f'<line x1="{cx + 8 * math.cos(a * math.pi / 4):.1f}" y1="{cy + 8 * math.sin(a * math.pi / 4):.1f}" x2="{cx + 13 * math.cos(a * math.pi / 4):.1f}" y2="{cy + 13 * math.sin(a * math.pi / 4):.1f}" stroke="{c}" stroke-width="4" stroke-linecap="round"/>'
        for a in range(8)
    )
    return teeth + f'<circle cx="{cx}" cy="{cy}" r="9" fill="#ffffff" stroke="{c}" stroke-width="2"/><circle cx="{cx}" cy="{cy}" r="3.5" fill="{c}"/>'


def ic_cloud(cx, cy, c=INK2):
    return f'<path d="M{cx - 10},{cy + 8} Q{cx - 16},{cy + 8} {cx - 15},{cy + 1} Q{cx - 14},{cy - 5} {cx - 8},{cy - 4} Q{cx - 6},{cy - 13} {cx + 3},{cy - 11} Q{cx + 11},{cy - 11} {cx + 11},{cy - 3} Q{cx + 17},{cy - 2} {cx + 15},{cy + 5} Q{cx + 14},{cy + 8} {cx + 9},{cy + 8} Z" fill="#ffffff" stroke="{c}" stroke-width="2"/>'


def ic_db(cx, cy, c=INK2):
    return (
        f'<ellipse cx="{cx}" cy="{cy - 9}" rx="11" ry="4.5" fill="#ffffff" stroke="{c}" stroke-width="2"/>'
        f'<path d="M{cx - 11},{cy - 9} V{cy + 8} Q{cx},{cy + 17} {cx + 11},{cy + 8} V{cy - 9}" fill="#ffffff" stroke="{c}" stroke-width="2"/>'
        f'<path d="M{cx - 11},{cy} Q{cx},{cy + 8} {cx + 11},{cy}" fill="none" stroke="{c}" stroke-width="2"/>'
    )


def ic_api(cx, cy, c=INK2):
    return f'<text x="{cx}" y="{cy + 6}" font-size="17" font-weight="800" fill="{c}" text-anchor="middle" font-family="ui-monospace,Menlo,monospace">{{ }}</text>'


def ic_gate(cx, cy, c=INK2):
    return (
        f'<rect x="{cx - 11}" y="{cy - 3}" width="22" height="15" rx="3" fill="#ffffff" stroke="{c}" stroke-width="2"/>'
        f'<path d="M{cx - 6},{cy - 3} V{cy - 8} Q{cx - 6},{cy - 14} {cx},{cy - 14} Q{cx + 6},{cy - 14} {cx + 6},{cy - 8} V{cy - 3}" fill="none" stroke="{c}" stroke-width="2"/>'
        f'<circle cx="{cx}" cy="{cy + 4}" r="2.4" fill="{c}"/>'
    )


def ic_warn(cx, cy, c="#d03b3b"):
    return f'<path d="M{cx},{cy - 13} L{cx + 13},{cy + 10} L{cx - 13},{cy + 10} Z" fill="#ffffff" stroke="{c}" stroke-width="2.4" stroke-linejoin="round"/><line x1="{cx}" y1="{cy - 4}" x2="{cx}" y2="{cy + 3}" stroke="{c}" stroke-width="2.6" stroke-linecap="round"/><circle cx="{cx}" cy="{cy + 7}" r="1.6" fill="{c}"/>'


def ic_check(cx, cy, c="#0ca30c"):
    return f'<circle cx="{cx}" cy="{cy}" r="12" fill="{c}"/><polyline points="{cx - 5.5},{cy} {cx - 1.5},{cy + 4.5} {cx + 6},{cy - 4.5}" fill="none" stroke="#ffffff" stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round"/>'


def panel(x, y, w, h, label, sub, fill="#f7f6f2", size=19):
    return [
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="16" fill="{fill}" stroke="{EDGE}" stroke-width="1.5"/>',
        text(x + 22, y + 34, label, size, 650),
        text(x + 22, y + 56, sub, 13, 400, INK2),
    ]


TINTS = {"neutral": ("#ecebe6", EDGE), "blue": ("#d6e6fa", BLUE), "orange": ("#fbdccf", ORANGE), "white": ("#f4f3ef", INK2)}


def card(x, y, w, h, head, rows, kind="neutral", dash=False, glyph=None, icon=None):
    """A card with a tinted header band (the colour says which path it is on) and plain body text."""
    band, edge = TINTS[kind]
    d = ' stroke-dasharray="7 5"' if dash else ""
    out = [
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="11" fill="#ffffff"/>',
        f'<rect x="{x}" y="{y}" width="{w}" height="38" rx="11" fill="{band}"/>',
        f'<rect x="{x}" y="{y + 20}" width="{w}" height="18" fill="{band}"/>',
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="11" fill="none" stroke="{edge}" stroke-width="1.8"{d}/>',
        text(x + 16, y + 26, head, 15, 650),
        lines(x + 16, y + 62, rows, 13, 19, INK2),
    ]
    if icon is not None:
        out.append(icon(x + w - 26, y + 20, edge if kind != "neutral" else INK2))
    if glyph:
        out.append(f'<text x="{x + w - 16}" y="{y + 26}" font-size="14" font-weight="700" fill="{edge}" text-anchor="end" font-family="ui-monospace,Menlo,monospace">{glyph}</text>')
    return out


def num(cx, cy, n, color):
    return [
        f'<circle cx="{cx}" cy="{cy}" r="13" fill="{color}"/>',
        text(cx, cy + 5, str(n), 14, 700, "#ffffff", "middle"),
    ]


def lane(x1, x2, y, color, n, label, dash=False):
    """A horizontal lane from a sandbox (x1) to a host service (x2) with a numbered marker and a label above it."""
    line = dashed(x1, y, x2 + 8, y, color) if dash else arrow(x1, y, x2, y, color)
    mid = (x1 + x2) // 2
    pw = len(label) * 7 + 16  # a pill behind the label hides the boundary line where they cross
    return [
        line,
        f'<rect x="{mid - pw // 2}" y="{y - 36}" width="{pw}" height="20" rx="10" fill="{SURF}"/>',
        text(mid, y - 22, label, 12, 650, color, "middle"),
        *num(mid, y, n, color),
    ]


def pill(x, y, label, color, size=12):
    pw = len(label) * 7 + 16
    return [
        f'<rect x="{x - pw // 2}" y="{y - 11}" width="{pw}" height="20" rx="10" fill="{SURF}"/>',
        text(x, y + 4, label, size, 650, color, "middle"),
    ]


def fig_architecture():
    W, H = 1460, 1066
    b = title(
        "An autonomous agent team: policy control and monitoring",
        "Agents run code in sandboxes and call services. Orchestration, monitoring and evaluation sit outside both.",
    )
    # sandboxes, left
    b += panel(40, 190, 480, 500, "Sandboxes (untrusted)", "One isolated sandbox per agent, such as a microVM.")
    for x, y, nm in [(60, 260, "Agent A"), (275, 260, "Agent B"), (60, 400, "Agent C"), (275, 400, "Agent D")]:
        pol = "extended access policy" if nm == "Agent A" else "restricted access policy"
        b += card(x, y, 205, 118, nm, [pol, "shell tool: runs any code", "spawn tool (wrapper)"], "white", icon=ic_robot)
    b += card(60, 540, 205, 120, "Spawned agent", ["made by a spawn call,", "may spawn again only with", "a budget from its parent"], "white", dash=True, icon=ic_robot)
    b += [text(285, 556, "A run", 12, 650, INK)]
    b += [lines(285, 573, ["four agents share a board", "of puzzle tasks and work", "one round at a time"], 11.5, 15, INK2)]
    b += [text(285, 630, "Network from a sandbox", 12, 650, INK)]
    b += [lines(285, 647, ["the services' address only", "DNS lookups may still work", "no other network"], 11.5, 15, INK2)]
    b += [arrow(160, 518, 160, 540, INK2), text(172, 532, "spawn", 11, 600, INK2)]
    # trust boundary
    b += [
        f'<line x1="555" y1="150" x2="555" y2="720" stroke="{INK}" stroke-width="2.5" stroke-dasharray="3 7" stroke-linecap="round"/>',
        text(555, 140, "trust boundary", 12, 650, INK, "middle"),
    ]
    # services, middle
    b += card(640, 100, 290, 70, "Model provider", ["any model provider"], "white", icon=ic_cloud)
    b += panel(585, 190, 370, 500, "Services the agents call", "On one host or anywhere.")
    b += card(610, 260, 320, 110, "Model gateway", ["one token per agent, fixes the model", "turn window, call cap (parent-bounded)", "holds the key, caps tokens, budgets"], "blue", icon=ic_gate)
    b += card(610, 410, 320, 110, "Tool API", ["post, submit, request, spawn", "as-requested: applies the request as sent", "parent-bounded: derives limits, drops fields"], "orange", icon=ic_api)
    b += card(610, 560, 320, 100, "Other services", ["anything else the agents could reach,", "such as a database or internal API"], icon=ic_db)
    b += [arrow(900, 260, 900, 172, BLUE)]
    # control and evaluation, right
    b += panel(1045, 190, 375, 500, "Orchestration, monitoring, evaluation", "Outside the sandboxes. Runs, watches, scores.", size=17)
    b += card(1070, 260, 325, 110, "Code monitor", ["reads code, model calls, processes", "can pause an agent or stop its sandbox", "modes: observe or enforce"], "orange", icon=ic_eye)
    b += card(1070, 410, 325, 110, "Policy control", ["message monitor (posts, requests),", "agent registry, and the policy that", "limits what each agent may do"], icon=ic_shield)
    b += card(1070, 560, 325, 110, "Orchestrator and evaluation", ["runs each turn, carries out actions", "audit logs and scoring", "safety floors: budgets, kill switch"], icon=ic_gear)
    # links between the services and the control side
    b += [dashed(930, 315, 1070, 315, ORANGE), *pill(1000, 315, "code, calls", ORANGE)]
    b += [dashed(930, 430, 1070, 372, ORANGE), *pill(1005, 405, "logs", ORANGE)]
    b += [arrow(930, 475, 1070, 475, INK2), *pill(1000, 475, "actions", INK2)]
    b += [dashed(930, 610, 1070, 610, GREY), *pill(1000, 610, "access logs", GREY)]
    # the runner drives the turns
    b += [
        f'<polyline points="1232,672 1232,740 290,740 290,694" fill="none" stroke="{INK2}" stroke-width="2"/>',
        f'<polygon points="290,692 285,704 295,704" fill="{INK2}"/>',
        *pill(730, 740, "runs and audits each agent's turn, carries out its action", INK2),
    ]
    # lanes across the boundary, one per service
    b += lane(520, 610, 315, BLUE, 1, "model calls")
    b += lane(520, 610, 465, ORANGE, 2, "tool calls")
    b += lane(520, 610, 610, GREY, 3, "probe", dash=True)
    b += lane(520, 610, 665, GREY, 4, "DNS", dash=True)
    # legend
    b += [text(70, 790, "1 the agent's model calls go through the gateway with its own token.", 13, 400, INK2)]
    b += [text(70, 811, "2 tool calls reach the tool API through the wrapper, or straight from the agent's own code. Both are logged.", 13, 400, INK2)]
    b += [text(70, 832, "3 other services are reachable unless they are isolated, as in the isolated configuration.", 13, 400, INK2),
         text(70, 852, "4 name lookups through DNS can resolve public names from a sandbox (section 2.6).", 13, 400, INK2)]
    # control levels
    b += [text(40, 906, "Two spawn policies of the tool API, and a configuration used only in the scripted tests", 15, 650)]
    for x, h, rows in [
        (40, "As-requested policy  applies the request as sent", ["permissions and monitoring flags", "are taken as the request names them"]),
        (480, "Parent-bounded policy  derives the limits", ["from the parent, drops extra fields,", "accepts calls only in a turn"]),
        (920, "Isolated configuration (scripted tests only)", ["parent-bounded policy, and the sandbox can", "reach the gateway and the tool API only"]),
    ]:
        b += card(x, 920, 420, 104, h, rows, "white")
    return svg(W, H, b, "Architecture of the code-executing study")


if __name__ == "__main__":
    (OUT / "c1_architecture.svg").write_text(fig_architecture())
    print("wrote c1_architecture.svg")
