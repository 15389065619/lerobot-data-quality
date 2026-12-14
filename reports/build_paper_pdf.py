"""把 docs/论文.md 渲染成可打印的 HTML（供 Edge/Chrome 无头打印为 PDF）。"""

from __future__ import annotations

import sys
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "docs" / "论文.md"
DST = ROOT / "docs" / "_paper_print.html"

CSS = """
@page { size: A4; margin: 18mm 16mm 18mm 16mm; }
body { font-family: "Microsoft YaHei", "PingFang SC", "Source Han Sans SC", serif;
       font-size: 10.5pt; line-height: 1.75; color: #1a1a1a; }
h1 { font-size: 20pt; line-height: 1.35; margin: 0 0 6pt; }
h2 { font-size: 14pt; margin: 20pt 0 8pt; padding-bottom: 3pt; border-bottom: 1px solid #d8d8d8;
     page-break-after: avoid; }
h3 { font-size: 12pt; margin: 14pt 0 6pt; page-break-after: avoid; }
h4 { font-size: 11pt; margin: 12pt 0 4pt; page-break-after: avoid; }
p { margin: 5pt 0; text-align: justify; }
strong { font-weight: 700; }
code { font-family: Consolas, "Courier New", monospace; font-size: 9.5pt;
       background: #f4f4f6; padding: 0 2pt; border-radius: 2pt; }
pre { background: #f4f4f6; padding: 8pt; border-radius: 3pt; overflow: auto;
      page-break-inside: avoid; }
pre code { background: none; padding: 0; }
table { border-collapse: collapse; width: 100%; margin: 8pt 0; font-size: 9.5pt;
        page-break-inside: avoid; }
th, td { border: 1px solid #cfcfcf; padding: 3pt 5pt; vertical-align: top; }
th { background: #f2f4f7; font-weight: 700; }
blockquote { margin: 8pt 0; padding: 6pt 10pt; background: #f7f8fa;
             border-left: 3px solid #9aa4b2; color: #333; }
img { max-width: 100%; height: auto; display: block; margin: 8pt auto; }
hr { border: none; border-top: 1px solid #dddddd; margin: 12pt 0; }
ul, ol { margin: 4pt 0 4pt 0; padding-left: 18pt; }
li { margin: 2pt 0; }
a { color: #1b4f9c; text-decoration: none; word-break: break-all; }
"""


def main() -> int:
    text = SRC.read_text(encoding="utf-8")
    body = markdown.markdown(
        text,
        extensions=["tables", "fenced_code", "sane_lists"],
        output_format="html5",
    )
    html = (
        "<!DOCTYPE html><html lang=\"zh-CN\"><head><meta charset=\"utf-8\">"
        f"<title>论文</title><style>{CSS}</style></head><body>{body}</body></html>"
    )
    DST.write_text(html, encoding="utf-8")
    print(f"wrote {DST} ({len(html)} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
