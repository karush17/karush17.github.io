#!/usr/bin/env python3
"""Convert a Markdown file to a standalone HTML page styled by style.css.

The HTML is shaped to match a Markdeep-style stylesheet:
  * <body id="md" class="md">  so `body#md ...` and `.md ...` rules apply
  * **bold** -> <b>            so the "Computer Modern Bold" rule for `b` applies
  * list items and table cells use the regular (non-bold) serif font
  * a list right after a paragraph line works without a blank line (like GitHub)
  * a paragraph that starts with an image -> <div class="flex-container">
    (image on the left, text on the right)
  * LaTeX math ($...$, $$...$$, \\(...\\), \\[...\\]) is protected from Markdown
    and rendered with MathJax (a lone '$' such as "$5" stays plain text)
  * code blocks get syntax colours that suit a dark <pre> background

Usage:
    python md2html.py notes.md                      # -> notes.html, links ./style.css
    python md2html.py notes.md -o out/notes.html -c path/to/style.css
    python md2html.py notes.md --inline             # embed the CSS (font urls are rewritten)
    python md2html.py notes.md --no-math

Requires:  pip install markdown pygments
"""
from __future__ import annotations

import argparse
import html
import os
import re
import sys
import xml.etree.ElementTree as etree
from pathlib import Path

try:
    import markdown
    from markdown.extensions import Extension
    from markdown.treeprocessors import Treeprocessor
except ImportError:
    sys.exit("Missing dependency: pip install markdown")

try:
    from pygments.formatters import HtmlFormatter
    from pygments.styles import get_all_styles
    HAVE_PYGMENTS = True
except ImportError:
    HAVE_PYGMENTS = False


# --------------------------------------------------------------------------- #
# HTML template
# --------------------------------------------------------------------------- #
TEMPLATE = """<!DOCTYPE html>
<html lang="{lang}">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
{head}
</head>
<body id="md" class="md">
{body}
</body>
</html>
"""

# Fallback styling for elements style.css does not cover. It is emitted BEFORE
# style.css, so any rule in style.css with the same specificity wins.
BASE_CSS = """\
.md table { border-collapse: collapse; margin: 1em 0; }
.md th, .md td { border: 1px solid #ccc; padding: 4px 10px; text-align: left; }
.md th { background: #f3f3f3; }
.md blockquote { margin: 1em 0; padding: 0 1em; border-left: 4px solid #ddd; color: #555; }
.md hr { border: none; border-top: 1px solid #ccc; margin: 2em 0; }
.md p code, .md li code, .md td code, .md th code {
  font-family: "Fira Code", "Courier New", monospace; font-size: 0.9em;
  background: #f0f0f0; padding: 1px 4px; border-radius: 4px; }
.md pre code { background: none; padding: 0; font-size: inherit; }
.md .flex-container p { margin: 0; }
.md li, .md td, .md dd, .md dt, .md blockquote {
  font-family: "Computer Modern Serif", serif; }  /* body#md uses the bold face */
.md li b, .md td b, .md th, .md dt { font-family: "Computer Modern Bold", serif; }
.md .MathJax_Display, .md mjx-container[display="true"] { overflow-x: auto; }
"""

MATHJAX = """\
<script>
window.MathJax = {
  tex: { inlineMath: [['\\\\(', '\\\\)']], displayMath: [['\\\\[', '\\\\]']],
         processEscapes: false },
  options: { skipHtmlTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code'] }
};
</script>
<script defer src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script>"""


# --------------------------------------------------------------------------- #
# Tree processor: <strong> -> <b>, image-led paragraphs -> flex-container
# --------------------------------------------------------------------------- #
def _blank(s: str | None) -> bool:
    return s is None or not s.strip()


class StyleCssTreeprocessor(Treeprocessor):
    def run(self, root: etree.Element) -> None:
        for el in root.iter():
            if el.tag == "strong":
                el.tag = "b"
        self._flexify(root)

    def _flexify(self, parent: etree.Element) -> None:
        for idx, child in enumerate(list(parent)):
            if child.tag != "p":
                self._flexify(child)
                continue
            kids = list(child)
            if not kids or kids[0].tag != "img" or not _blank(child.text):
                continue
            # leading run of images (separated only by whitespace)
            n = 0
            while n < len(kids) and kids[n].tag == "img" and (n == 0 or _blank(kids[n - 1].tail)):
                n += 1
            rest_text = kids[n - 1].tail
            rest = kids[n:]
            if _blank(rest_text) and not rest:
                continue  # paragraph is only images: leave it alone
            flex = etree.Element("div", {"class": "flex-container"})
            for img in kids[:n]:
                img.tail = None
                flex.append(img)
            text_p = etree.SubElement(flex, "p")
            text_p.text = (rest_text or "").lstrip()
            for k in rest:
                text_p.append(k)
            flex.tail = child.tail
            parent.remove(child)
            parent.insert(idx, flex)


class StyleCssExtension(Extension):
    def extendMarkdown(self, md):
        # run after inline patterns (priority 20) so <strong>/<img> exist
        md.treeprocessors.register(StyleCssTreeprocessor(md), "style_css", 5)


# --------------------------------------------------------------------------- #
# Math protection: keep Markdown from mangling _ * \ inside LaTeX
# --------------------------------------------------------------------------- #
FENCE_RE = re.compile(r"^([ \t]*)(`{3,}|~{3,}).*?^\1\2[ \t]*$", re.MULTILINE | re.DOTALL)
INLINE_CODE_RE = re.compile(r"(`+)(?!`).+?(?<!`)\1(?!`)", re.DOTALL)
MATH_RE = re.compile(
    r"\$\$.+?\$\$"                                  # $$ display $$
    r"|\\\[.+?\\\]"                                 # \[ display \]
    r"|\\\(.+?\\\)"                                 # \( inline \)
    r"|(?<![\\$\w])\$(?![\s$])[^$\n]+?(?<![\s\\])\$(?![\w$])",  # $inline$ (not $5 or $10)
    re.DOTALL,
)


def protect_math(text: str) -> tuple[str, list[str]]:
    stash: list[str] = []

    def keep(m: re.Match) -> str:
        stash.append(m.group(0))
        return f"MATHPLACEHOLDER{len(stash) - 1}X"

    def in_prose(segment: str) -> str:
        out, last = [], 0
        for m in INLINE_CODE_RE.finditer(segment):  # don't touch `inline code`
            out.append(MATH_RE.sub(keep, segment[last:m.start()]))
            out.append(m.group(0))
            last = m.end()
        out.append(MATH_RE.sub(keep, segment[last:]))
        return "".join(out)

    out, last = [], 0
    for m in FENCE_RE.finditer(text):               # don't touch fenced code
        out.append(in_prose(text[last:m.start()]))
        out.append(m.group(0))
        last = m.end()
    out.append(in_prose(text[last:]))
    return "".join(out), stash


def _normalise_math(tex: str) -> str:
    """$$..$$ -> \\[..\\], $..$ -> \\(..\\): MathJax then never sees a bare '$',
    so prices like "$5 or $10" in prose are left alone."""
    if tex.startswith("$$"):
        return r"\[" + tex[2:-2] + r"\]"
    if tex.startswith("$"):
        return r"\(" + tex[1:-1] + r"\)"
    return tex


def restore_math(html_text: str, stash: list[str]) -> str:
    return re.sub(r"MATHPLACEHOLDER(\d+)X",
                  lambda m: html.escape(_normalise_math(stash[int(m.group(1))]), quote=False),
                  html_text)


# --------------------------------------------------------------------------- #
# Lists that start right under a paragraph line
# --------------------------------------------------------------------------- #
LIST_ITEM_RE = re.compile(r"^\s{0,3}([*+-]|\d+[.)])\s+\S")


def _blank_before_lists(segment: str) -> str:
    out: list[str] = []
    in_list = False
    for line in segment.split("\n"):
        if not line.strip():
            in_list = False
        elif LIST_ITEM_RE.match(line):
            prev = out[-1] if out else ""
            if not in_list and prev.strip() and not prev.lstrip().startswith(("|", ">")):
                out.append("")
            in_list = True
        out.append(line)
    return "\n".join(out)


def fix_lists(text: str) -> str:
    """Insert the blank line Python-Markdown needs before a list (code fences untouched)."""
    out, last = [], 0
    for m in FENCE_RE.finditer(text):
        out.append(_blank_before_lists(text[last:m.start()]))
        out.append(m.group(0))
        last = m.end()
    out.append(_blank_before_lists(text[last:]))
    return "".join(out)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def extract_title(md_text: str, fallback: str) -> str:
    m = re.search(r"^#\s+(.+?)\s*#*\s*$", md_text, flags=re.MULTILINE)
    if m:
        return re.sub(r"[*_`]", "", m.group(1)).strip()
    m = re.search(r"^(.+)\n=+\s*$", md_text, flags=re.MULTILINE)
    return m.group(1).strip() if m else fallback


URL_RE = re.compile(r"""url\(\s*(['"]?)(?!data:|https?:|//|/|#)([^'")]+)\1\s*\)""")


def rebase_css_urls(css: str, css_dir: Path, out_dir: Path) -> str:
    """Rewrite relative url(...) paths so they still work when the CSS is inlined."""
    def fix(m: re.Match) -> str:
        target = (css_dir / m.group(2)).resolve()
        rel = Path(os.path.relpath(target, out_dir.resolve())).as_posix()
        return f"url('{rel}')"
    return URL_RE.sub(fix, css)


def check_fonts(css: str, css_dir: Path) -> None:
    for m in URL_RE.finditer(css):
        if not (css_dir / m.group(2)).exists():
            print(f"warning: font file {css_dir / m.group(2)} not found; "
                  "the browser will fall back to another font", file=sys.stderr)


def pygments_css(style: str) -> str:
    """Token colours for code blocks, without backgrounds (style.css's <pre> keeps its own)."""
    css = HtmlFormatter(style=style).get_style_defs(".highlight")
    css = "\n".join(l for l in css.splitlines() if l.startswith(".highlight"))  # no global pre/td rules
    css = re.sub(r"background(-color)?:\s*[^;}]+;?", "", css)
    return css + "\n"


# --------------------------------------------------------------------------- #
# Conversion
# --------------------------------------------------------------------------- #
def convert(md_path: Path, out_path: Path, css_path: Path, *, inline: bool, title: str | None,
            lang: str, math: bool, code_style: str | None,
            base_css: bool) -> None:
    md_text = md_path.read_text(encoding="utf-8")

    stash: list[str] = []
    src = fix_lists(md_text)
    if math:
        src, stash = protect_math(src)

    extensions = ["extra", "sane_lists", "smarty", StyleCssExtension()]
    configs: dict = {}
    if HAVE_PYGMENTS and code_style:
        extensions.append("codehilite")
        configs["codehilite"] = {"guess_lang": False, "css_class": "highlight"}

    md = markdown.Markdown(extensions=extensions, extension_configs=configs, output_format="html")
    body = md.convert(src)
    if stash:
        body = restore_math(body, stash)

    # <head>: our fallbacks first, then style.css (so it wins), then MathJax
    head: list[str] = []
    early = ""
    if HAVE_PYGMENTS and code_style:
        early += pygments_css(code_style)
    if base_css:
        early += BASE_CSS
    if early:
        head.append(f"<style>\n{early}</style>")

    if css_path.is_file():
        css_text = css_path.read_text(encoding="utf-8")
        check_fonts(css_text, css_path.parent)
    else:
        css_text = None
        print(f"warning: {css_path} not found; linking it anyway", file=sys.stderr)

    if inline:
        if css_text is None:
            sys.exit(f"--inline needs the CSS file: {css_path} not found")
        head.append("<style>\n" + rebase_css_urls(css_text, css_path.parent, out_path.parent)
                    + "\n</style>")
    else:
        href = Path(os.path.relpath(css_path.resolve(), out_path.resolve().parent)).as_posix()
        head.append(f'<link rel="stylesheet" href="{html.escape(href, quote=True)}">')

    if stash:
        head.append(MATHJAX)

    page = TEMPLATE.format(
        lang=html.escape(lang, quote=True),
        title=html.escape(title or extract_title(md_text, md_path.stem)),
        head="\n".join(head),
        body=body,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(page, encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description="Convert Markdown to HTML styled by style.css.")
    p.add_argument("input", type=Path, help="Markdown file to convert")
    p.add_argument("-o", "--output", type=Path, help="output HTML (default: input with .html)")
    p.add_argument("-c", "--css", type=Path, help="stylesheet (default: style.css next to the input)")
    p.add_argument("--inline", action="store_true", help="embed the CSS instead of linking it")
    p.add_argument("--title", help="page title (default: first # heading, else file name)")
    p.add_argument("--lang", default="en", help="html lang attribute (default: en)")
    p.add_argument("--no-math", action="store_true", help="don't treat $...$ as LaTeX math")
    p.add_argument("--code-style", default="monokai",
                   help="pygments colour scheme for code blocks, or 'none' (default: monokai)")
    p.add_argument("--no-base-css", action="store_true",
                   help="don't add fallback styles for tables, blockquotes, inline code, lists")
    args = p.parse_args()

    if not args.input.is_file():
        sys.exit(f"Input file not found: {args.input}")
    code_style = None if args.code_style.lower() == "none" else args.code_style
    if code_style and HAVE_PYGMENTS and code_style not in set(get_all_styles()):
        sys.exit(f"Unknown --code-style {code_style!r}; try monokai, dracula, one-dark, native")
    if code_style and not HAVE_PYGMENTS:
        print("note: pip install pygments for coloured code blocks", file=sys.stderr)

    out = args.output or args.input.with_suffix(".html")
    css = args.css or args.input.parent / "style.css"
    convert(args.input, out, css, inline=args.inline, title=args.title, lang=args.lang,
            math=not args.no_math,
            code_style=code_style, base_css=not args.no_base_css)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
