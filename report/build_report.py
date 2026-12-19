"""Build ``report/report.pdf`` from ``report/report.md``.

    python report/build_report.py

Pipeline: Markdown -> HTML (with LaTeX formulas converted to MathML) -> PDF,
printed by a headless Chromium-based browser (Microsoft Edge or Google Chrome,
one of which is present on any Windows machine). No LaTeX installation needed.

Two extensions to plain Markdown are supported in ``report.md``:

* ``{{table: name.md}}`` inserts ``results/tables/name.md``, so the tables in
  the report are always the ones generated from the experiment logs.
* ``$...$`` and ``$$...$$`` are LaTeX formulas.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys

import markdown
from latex2mathml.converter import convert as latex_to_mathml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TABLE_DIR = os.path.join(ROOT, "results", "tables")

BROWSERS = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    "msedge",
    "google-chrome",
    "chromium",
]

CSS = """
@page { size: A4; margin: 20mm 18mm 20mm 18mm; }
body { font-family: Cambria, Georgia, 'Times New Roman', serif; font-size: 10.5pt;
       line-height: 1.42; color: #111; }
h1, h2, h3 { font-family: 'Segoe UI', Calibri, Arial, sans-serif; color: #12355b;
             page-break-after: avoid; }
h1 { font-size: 17pt; border-bottom: 1.5px solid #12355b; padding-bottom: 3px; margin-top: 22px; }
h2 { font-size: 13pt; margin-top: 18px; }
h3 { font-size: 11pt; margin-top: 14px; }
p { text-align: justify; margin: 6px 0; }
table { border-collapse: collapse; margin: 10px auto; font-size: 9.2pt;
        font-family: 'Segoe UI', Calibri, Arial, sans-serif; page-break-inside: avoid; }
th { background: #12355b; color: white; padding: 4px 9px; text-align: left; }
td { padding: 3px 9px; border-bottom: 1px solid #cfd6dd; }
tr:nth-child(even) td { background: #f3f6f9; }
.data table { font-size: 8.3pt; }
.data td { white-space: nowrap; padding: 2.5px 7px; }
.data th { padding: 4px 7px; vertical-align: bottom; }
figure { margin: 12px 0; text-align: center; page-break-inside: avoid; }
figure img { max-width: 100%; }
figure img[src*="normalization_ablation"] { max-width: 62%; }  /* single-panel figure */
figcaption, .caption { font-size: 9.2pt; color: #333; text-align: center; margin: 4px 24px 10px; }
pre { background: #f5f5f2; border: 1px solid #ddd; border-radius: 3px; padding: 8px 10px;
      font-size: 8.4pt; line-height: 1.3; page-break-inside: avoid; white-space: pre-wrap; }
code { font-family: Consolas, 'Courier New', monospace; font-size: 0.92em; }
math { font-size: 1.05em; }
.formula { text-align: center; margin: 9px 0; }
.title { text-align: center; margin-top: 90px; }
.title h1 { border: none; font-size: 24pt; margin-bottom: 8px; }
.title p { text-align: center; font-size: 12pt; margin: 4px 0; }
.pagebreak { page-break-after: always; }
ul, ol { margin: 5px 0 5px 4px; }
li { margin: 2px 0; }
"""


def include_tables(text: str) -> str:
    def replace(match: re.Match) -> str:
        with open(os.path.join(TABLE_DIR, match.group(1).strip()), encoding="utf-8") as f:
            # class "data": compact numeric table whose cells must not wrap
            return f'\n<div class="data" markdown="1">\n\n{f.read()}\n</div>\n'

    return re.sub(r"\{\{table:\s*([^}]+)\}\}", replace, text)


def protect_math(text: str) -> tuple[str, list[str]]:
    """Replace formulas by placeholders so Markdown cannot mangle them."""
    formulas: list[str] = []

    def store(html: str) -> str:
        formulas.append(html)
        return f"@@MATH{len(formulas) - 1}@@"

    def block(match: re.Match) -> str:
        mathml = latex_to_mathml(match.group(1).strip(), display="block")
        return store(f'<div class="formula">{mathml}</div>')

    def inline(match: re.Match) -> str:
        return store(latex_to_mathml(match.group(1).strip()))

    # Leave code blocks untouched.
    parts = re.split(r"(```.*?```)", text, flags=re.S)
    for i in range(0, len(parts), 2):
        parts[i] = re.sub(r"\$\$(.+?)\$\$", block, parts[i], flags=re.S)
        parts[i] = re.sub(r"(?<![\\$])\$([^$\n]+?)\$", inline, parts[i])
    return "".join(parts), formulas


def figures_with_captions(html: str) -> str:
    """<p><img alt="caption" src=...></p>  ->  <figure> with a caption."""

    def replace(match: re.Match) -> str:
        # Markdown does not render **bold** inside image alt text; do it here.
        caption = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", match.group(1))
        return f'<figure><img src="{match.group(2)}"><figcaption>{caption}</figcaption></figure>'

    return re.sub(r'<p><img alt="([^"]*)" src="([^"]+)"\s*/?></p>', replace, html)


def find_browser() -> str:
    for candidate in BROWSERS:
        path = candidate if os.path.isabs(candidate) else shutil.which(candidate)
        if path and os.path.exists(path):
            return path
    raise SystemExit("No Edge/Chrome found; open report/report.html and print it to PDF.")


def main() -> None:
    with open(os.path.join(HERE, "report.md"), encoding="utf-8") as f:
        text = f.read()
    text, formulas = protect_math(include_tables(text))
    body = markdown.markdown(text, extensions=["tables", "fenced_code", "attr_list", "md_in_html"])
    for i, formula in enumerate(formulas):
        body = body.replace(f"@@MATH{i}@@", formula)
    body = figures_with_captions(body)
    html = (
        '<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
        f"<title>RL project report</title><style>{CSS}</style></head><body>{body}</body></html>"
    )
    html_path = os.path.join(HERE, "report.html")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html)

    pdf_path = os.path.join(HERE, "report.pdf")
    url = "file:///" + html_path.replace("\\", "/").replace(" ", "%20")
    subprocess.run(
        [
            find_browser(),
            "--headless",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--print-to-pdf={pdf_path}",
            url,
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    print("wrote", pdf_path)


if __name__ == "__main__":
    sys.exit(main())
