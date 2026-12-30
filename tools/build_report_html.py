"""Build one self-contained HTML file from docs/report.md, with the figures embedded, for reading as a reviewer.
Run: .venv/bin/python tools/build_report_html.py   (needs the `markdown` package). Output: docs/report.html"""

import base64
import re
from pathlib import Path

import markdown

HERE = Path(__file__).parent.parent / "docs"
md = (HERE / "report.md").read_text()


def embed(m: re.Match) -> str:
    alt, rel = m.group(1), m.group(2)
    data = base64.b64encode((HERE / rel).read_bytes()).decode()
    return f"![{alt}](data:image/png;base64,{data})"


md = re.sub(r"!\[([^\]]*)\]\(([^)]+\.png)\)", embed, md)
body = markdown.markdown(md, extensions=["tables", "fenced_code", "sane_lists", "toc"])
body = re.sub(r"(<h2 id=\"abstract\">Abstract</h2>)(.*?)(?=<h2 )", r"<div class='abstract'>\1\2</div>", body, count=1, flags=re.S)  # narrower, as in a paper
body = re.sub(r"<p><strong>((?:Figure|Table) \d+\.)</strong>", r"<p class='caption'><strong>\1</strong>", body)  # captions get their own style
body = body.replace("<table>\n<thead>\n<tr>\n<th>Condition</th>\n<th>DeepSeek as-requested", "<table class='bypolicy'>\n<thead>\n<tr>\n<th>Condition</th>\n<th>DeepSeek as-requested")  # columns are tinted by spawn policy
body = body.replace("<p>B. Ramakrishnan</p>", "<p>B. Ramakrishnan</p>\n<p class='meta'>30 December 2026 · DOI 10.5281/zenodo.25800432</p>", 1)
body = re.sub(r'<h2 id="(appendix-a[^"]*)">', r'<h2 class="appx-first" id="\1">', body, count=1)
for alt in ("Where the agents run, and what each side controls", "Autonomous agents: policy control and monitoring"):
    body = body.replace(f'alt="{alt}"', f'alt="{alt}" class="wide"')
css = """
body{font:17px/1.6 Georgia,'Times New Roman',serif;color:#1b1b1b;max-width:860px;margin:40px auto;padding:0 20px;background:#fff}
h1{font:700 32px/1.25 system-ui,sans-serif;margin:0 0 6px}h1+p em{color:#555;font-size:19px}
h2{font:700 24px/1.3 system-ui,sans-serif;margin:2.2em 0 .5em;border-bottom:2px solid #e6e5e1;padding-bottom:.2em}
h3{font:650 19px/1.3 system-ui,sans-serif;margin:1.6em 0 .4em}
h4{font:650 17px/1.3 system-ui,sans-serif;margin:1.3em 0 .3em;color:#333}
p,li{margin:.6em 0}
img{max-width:100%;height:auto;display:block;margin:1.2em auto .3em;border:1px solid #e6e5e1;border-radius:8px}
img.wide{width:min(1200px,96vw);max-width:none;position:relative;left:50%;transform:translateX(-50%)}
.caption{font:14.5px/1.5 system-ui,sans-serif;color:#555;margin:.2em 0 1.6em;padding-left:12px;border-left:3px solid #c9c8c2}.caption strong{color:#222}
@page{size:A4;margin:20mm 20mm}
@media print{html{-webkit-print-color-adjust:exact}
body{max-width:none;margin:0;padding:0;font:10.5pt/1.42 'Times New Roman',Times,Georgia,serif;color:#000;text-align:justify;hyphens:auto}
h1,h2,h3,h4,.caption,table,th,td,.meta{font-family:'Times New Roman',Times,Georgia,serif}
h1{font-size:19pt;line-height:1.2;text-align:center;margin:0 0 10pt}
h1+p,h1+p+p,.meta{text-align:center;margin:3pt 0;font-size:11pt}h1+p em{color:#000;font-size:12pt}.meta{font-size:10pt;color:#222}
h2{font-size:13pt;margin:16pt 0 5pt;padding-bottom:0;border-bottom:none}h3{font-size:11.5pt;margin:12pt 0 4pt}h4{font-size:10.5pt;font-style:italic}
.abstract{max-width:none;margin:16pt 0 6pt;padding:0 14mm;font-size:10pt;line-height:1.38}
.abstract h2{font-size:10.5pt!important;text-align:center;letter-spacing:0!important;text-transform:none!important;margin:0 0 4pt}.abstract{max-width:none!important;margin:20pt 0 6pt!important}
img.wide,img{width:100%;max-width:100%;position:static;left:auto;transform:none;page-break-inside:avoid;border:none;border-radius:0}
h1,h2,h3,h4{page-break-after:avoid}table,pre,.caption,blockquote{page-break-inside:avoid}
table{font-size:9pt;border-collapse:collapse}th,td{padding:3pt 5pt}th{background:#eee}
.caption{font-size:9pt;border-left:none;padding-left:0;color:#000;text-align:justify}
code{font-size:8.5pt!important;background:#f2f2f2}pre{white-space:pre-wrap;background:#f6f6f6}pre code{font-size:8pt!important;line-height:1.35!important}h2.appx-first{page-break-before:always}a{color:#000;text-decoration:none}}
em{font-style:italic}
.abstract{max-width:640px;margin:0 auto;font-size:15px;line-height:1.55}.abstract h2{font-size:14px;letter-spacing:.14em;text-transform:uppercase;text-align:center;border:none;margin-bottom:.6em}
table{border-collapse:collapse;width:100%;margin:1em 0;font:15px/1.45 system-ui,sans-serif}
th,td{border:1px solid #d8d7d2;padding:7px 10px;text-align:left;vertical-align:top}th{background:#f1f0ec}
table.bypolicy td:nth-child(2),table.bypolicy td:nth-child(4){background:#fdf1d6}table.bypolicy td:nth-child(3),table.bypolicy td:nth-child(5){background:#e3eef8}
code{font:14px ui-monospace,Menlo,monospace;background:#f4f3ef;padding:1px 5px;border-radius:4px}
pre{background:#f7f6f2;border:1px solid #e6e5e1;border-radius:8px;padding:12px 14px;overflow-x:auto}pre code{background:none;padding:0;font-size:13.5px;line-height:1.5}
blockquote{border-left:4px solid #c9c8c2;margin:1em 0;padding:.2em 1em;color:#333;background:#faf9f6}
.draft{font:14px system-ui,sans-serif;color:#7a5a00;background:#fff4d6;border:1px solid #f0d98a;border-radius:8px;padding:8px 12px;margin-bottom:24px}
"""
html = (
    f"<!doctype html><html lang='en'><head><meta charset='utf-8'><title>Agents Don't Need to Go Rogue to Break Your Policy</title>"
    f"<meta name='viewport' content='width=device-width,initial-scale=1'><style>{css}</style></head><body>"
    f"{body}</body></html>"
)
out = HERE / "report.html"
out.write_text(html)
print(f"wrote {out} ({out.stat().st_size // 1024} KB)")
