"""Turn an email draft (email_rodadaN.md) into the inline-styled HTML that is pasted into Gmail.

The markdown stays the source. This script only styles it (Gmail drops <style> blocks) and embeds the
figures as base64, as the earlier email_rodada*_gmail.html files do.

Run from bodysite_xproject/:
    python .audit/email_md_to_gmail_html.py email_rodada8.md email_rodada8_gmail.html
Reads: the .md, and every image path it cites (relative to bodysite_xproject/).
Writes: the .html. The header lines above the first '---' (Subject, Attachment, Figure) are not part
of the email: the subject goes into an HTML comment, as in the earlier files.
"""
import base64
import html as htmllib
import mimetypes
import re
import sys
from pathlib import Path

import markdown

P = 'style="margin:0 0 12px 0;"'
H = 'style="margin:18px 0 6px 0;"'
UL = 'style="margin:0 0 12px 0;padding-left:22px;"'
LI = 'style="margin:0 0 4px 0;"'
TABLE = ('style="border-collapse:collapse;margin:0 0 10px 0;font-family:Arial,Helvetica,sans-serif;'
         'font-size:13px;color:#222222;"')
TH = 'style="border:1px solid #cccccc;padding:5px 10px;text-align:left;background-color:#f1f3f4;"'
TD = 'style="border:1px solid #cccccc;padding:5px 10px;text-align:left;"'
IMG = 'style="max-width:100%;height:auto;margin:0 0 10px 0;"'


def style(h):
    h = re.sub(r"<p>", f"<p {P}>", h)
    h = re.sub(r"<h2>(.*?)</h2>", rf"<p {H}><b>\1</b></p>", h, flags=re.S)
    h = re.sub(r"<ul>", f"<ul {UL}>", h)
    h = re.sub(r"<li>", f"<li {LI}>", h)
    h = re.sub(r"<table>", f"<table {TABLE}>", h)
    h = re.sub(r"<th(?: [^>]*)?>", f"<th {TH}>", h)
    h = re.sub(r"<td(?: [^>]*)?>", f"<td {TD}>", h)
    return h


def embed(h, root):
    def sub(m):
        alt, src = m.group(1), m.group(2)
        p = root / src
        data = base64.b64encode(p.read_bytes()).decode("ascii")
        mime = mimetypes.guess_type(p.name)[0] or "image/png"
        return f'<img src="data:{mime};base64,{data}" alt="{alt}" {IMG}>'
    return re.sub(r'<img alt="([^"]*)" src="([^"]+)"\s*/?>', sub, h)


def main(src, dst):
    root = Path.cwd()
    text = Path(src).read_text(encoding="utf-8")
    head, body = text.split("\n---\n", 1)
    subject = re.search(r"\*\*Subject:\*\*\s*(.+)", head).group(1).strip()
    # Python-markdown needs a blank line before a list that follows a paragraph line.
    lines, fixed = body.strip().split("\n"), []
    for i, line in enumerate(lines):
        if line.startswith("- ") and fixed and fixed[-1].strip() and not fixed[-1].startswith("- "):
            fixed.append("")
        fixed.append(line)
    h = markdown.markdown("\n".join(fixed), extensions=["tables"])
    h = embed(style(h), root)
    out = (
        '<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        f"<title>{htmllib.escape(Path(src).stem)} (para colar no Gmail)</title>\n</head>\n"
        '<body style="margin:24px;background:#ffffff;">\n'
        f"<!-- Assunto: {htmllib.escape(subject)} -->\n"
        '<div style="font-family:Arial,Helvetica,sans-serif;font-size:14px;line-height:1.5;'
        'color:#222222;max-width:860px;">\n\n' + h + "\n\n</div>\n</body>\n</html>\n"
    )
    Path(dst).write_text(out, encoding="utf-8")
    print(f"{dst}: {len(out)/1e3:.0f} kB, {h.count('<table')} tables, {h.count('<img')} images")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
