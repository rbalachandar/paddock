"""Build the short post as a static page in the site theme.

Usage: python tools/build_post_page.py <post markdown> <site docs dir>
The post markdown starts with a "# Title" line and uses absolute image URLs. Writes <site docs dir>/paddock/post/index.html.
Needs the `markdown` package. Nothing is committed or pushed.
"""

import re
import sys
from pathlib import Path

import markdown

src, site = Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser()
text = src.read_text()
if text.startswith("---"):  # drop front matter
    text = text.split("---", 2)[2].lstrip()
first, rest = text.split("\n", 1)
title = first.lstrip("# ").strip() if first.startswith("# ") else "Agents Don't Need to Go Rogue to Break Your Policy"
body_md = rest if first.startswith("# ") else text
md = markdown.Markdown(extensions=["fenced_code", "sane_lists"])
body = md.convert(body_md)
body = re.sub(r"<img ", "<img loading='lazy' ", body)
CSS = """
:root { --bg:#ffffff; --surface:#f3f5fb; --card:#ffffff; --ink:#16203a; --muted:#55618a; --line:#dbe1f1; --blue:#2c52c0; --accent:#d4640a; --ok:#1c5db8; --warn:#7a45c9; color-scheme: light dark; }
@media (prefers-color-scheme: dark) { :root { --bg:#0b1020; --surface:#111836; --card:#141c3d; --ink:#e9eefb; --muted:#9aa9d3; --line:#243061; --blue:#7d94d6; --accent:#ff8a1f; --ok:#8fb4f5; --warn:#c4a2f0; } }
* { box-sizing: border-box; }
html { scroll-behavior: smooth; }
body { margin:0; background:var(--bg); color:var(--ink); font:17px/1.7 -apple-system,'Segoe UI',Roboto,Helvetica,Arial,sans-serif; }
a { color:var(--blue); text-decoration:none; } a:hover { text-decoration:underline; }
.wrap { max-width: 860px; margin: 0 auto; padding: 0 22px; }
nav { position:sticky; top:0; z-index:5; background:color-mix(in srgb, var(--bg) 92%, transparent); backdrop-filter:blur(6px); border-bottom:1px solid var(--line); }
nav .wrap { display:flex; align-items:center; gap:22px; height:54px; font-size:14px; max-width:960px; }
nav .sp { margin-left:auto; }
nav a.cta { border:1px solid var(--accent); color:var(--accent); border-radius:6px; padding:4px 12px; }
header.top { padding:42px 0 18px; }
.eyebrow { color:var(--accent); font-size:13px; font-weight:600; letter-spacing:.16em; text-transform:uppercase; margin:0 0 14px; }
h1 { font-size:36px; line-height:1.2; margin:0 0 12px; letter-spacing:-.01em; }
header.top p { color:var(--muted); margin:4px 0; }
.contents { display:flex; flex-wrap:wrap; gap:8px 16px; font-size:14px; margin:18px 0 8px; padding:12px 0; border-top:1px solid var(--line); border-bottom:1px solid var(--line); }
h2 { font-size:26px; margin:2.2em 0 .5em; padding-top:.6em; border-top:1px solid var(--line); letter-spacing:-.005em; }
h3 { font-size:20px; margin:1.8em 0 .4em; } h4 { font-size:17px; margin:1.4em 0 .3em; color:var(--muted); }
p, li { margin:.6em 0; }
em { color:var(--ink); }
code { font-family:'SF Mono',Menlo,Consolas,monospace; font-size:14px; background:var(--surface); border-radius:4px; padding:1px 6px; }
pre { background:var(--surface); border:1px solid var(--line); border-radius:10px; padding:14px 16px; overflow:auto; } pre code { background:none; padding:0; font-size:13.5px; line-height:1.5; }
img { display:block; width:100%; max-width:100%; height:auto; margin:1.2em auto .3em; border-radius:10px; border:1px solid var(--line); background:#fff; }
.caption { color:var(--muted); font-size:14px; line-height:1.5; margin:.2em 0 1.6em; padding-left:12px; border-left:3px solid var(--accent); }
.caption strong { color:var(--ink); }
table { width:100%; border-collapse:collapse; font-size:14.5px; margin:1em 0; display:block; overflow-x:auto; }
th, td { text-align:left; padding:8px 10px; border:1px solid var(--line); vertical-align:top; } th { color:var(--muted); background:var(--surface); }
table.bypolicy td:nth-child(2), table.bypolicy td:nth-child(4) { background:rgba(255,138,31,.10); }
table.bypolicy td:nth-child(3), table.bypolicy td:nth-child(5) { background:rgba(125,148,214,.12); }
.abstract { max-width:680px; margin:2.4em auto 0; padding:0 4px; font-size:15.5px; line-height:1.65; }
.abstract h2 { font-size:14px; letter-spacing:.16em; text-transform:uppercase; color:var(--accent); text-align:center; border-top:none; margin:0 0 .8em; padding-top:0; }
.abstract p { text-align:left; color:var(--ink); }
blockquote { border-left:4px solid var(--line); margin:1em 0; padding:.2em 1em; color:var(--muted); background:var(--surface); }
footer { border-top:1px solid var(--line); padding:26px 0 46px; color:var(--muted); font-size:13px; text-align:center; margin-top:48px; }
@media (min-width:1100px) { img { width:min(1040px, 94vw); max-width:none; position:relative; left:50%; transform:translateX(-50%); } }
@media (max-width:760px) { h1 { font-size:28px; } }
"""
page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<meta name="description" content="A small study of agents that run code and create other agents: a tool API that applies requests as sent hands out wide permissions, and one that derives limits from the parent does not.">
<link rel="canonical" href="https://rbalachandar.github.io/paddock/post/">
<meta property="og:title" content="{title}">
<meta property="og:image" content="https://rbalachandar.github.io/assets/paddock/c3_scene.png">
<style>{CSS}</style>
</head>
<body>
<nav><div class="wrap"><a href="/paddock/"><b>PADDOCK</b></a><a href="/paddock/report/">Full report</a><span class="sp"></span><a class="cta" href="https://github.com/rbalachandar/paddock">GitHub</a></div></nav>
<div class="wrap">
<header class="top"><p class="eyebrow">PADDOCK · short version</p><h1>{title}</h1>
<p>B. Ramakrishnan · <a href="/paddock/report/">full report</a> · <a href="https://github.com/rbalachandar/paddock">code and run summaries</a></p></header>
<main>
{body}
</main>
</div>
<footer>PADDOCK · <a href="/paddock/">project page</a> · <a href="/paddock/report/">full report</a> · <a href="https://github.com/rbalachandar/paddock">GitHub</a></footer>
</body>
</html>
"""
out = site / "paddock" / "post" / "index.html"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(page)
print(f"wrote {out} ({out.stat().st_size // 1024} KB)")
