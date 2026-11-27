import re
import html
from pathlib import Path

md_path = Path("submission_evidence/MILESTONE_2_REPORT.md")
html_path = Path("submission_evidence/MILESTONE_2_REPORT.html")

with open(md_path, "r", encoding="utf-8") as f:
    text = f.read()

# Base64 or absolute paths for images
# Replace relative image links with file:/// absolute paths
base_dir = Path("submission_evidence").resolve()
screenshots_dir = base_dir / "screenshots"

css = """
@page {
  size: A4 portrait;
  margin: 15mm 15mm 15mm 15mm;
  @bottom-right {
    content: counter(page);
    font-size: 8pt;
    color: #64748b;
  }
}
body {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  font-size: 9pt;
  line-height: 1.45;
  color: #1e293b;
  margin: 0;
  padding: 0;
}
.cover-header {
  border-bottom: 2pt solid #1e3a8a;
  padding-bottom: 8px;
  margin-bottom: 16px;
}
.univ-title {
  font-size: 14pt;
  font-weight: 800;
  color: #1e3a8a;
  letter-spacing: -0.3px;
}
.project-title {
  font-size: 13pt;
  font-weight: 700;
  color: #0f172a;
  margin-top: 4px;
}
.meta-bar {
  font-size: 8.5pt;
  color: #475569;
  margin-top: 6px;
  padding-top: 4px;
  border-top: 1px solid #e2e8f0;
}
.checklist-card {
  background-color: #f8fafc;
  border: 1px solid #cbd5e1;
  border-radius: 6px;
  padding: 12px 14px;
  margin: 12px 0 20px 0;
  font-size: 8.5pt;
}
.checklist-title {
  font-weight: 700;
  color: #1e3a8a;
  font-size: 9pt;
  margin-bottom: 6px;
  text-transform: uppercase;
  letter-spacing: 0.5px;
}
h1 {
  font-size: 12.5pt;
  font-weight: 800;
  color: #1e3a8a;
  border-bottom: 1.5pt solid #cbd5e1;
  padding-bottom: 4px;
  margin-top: 24px;
  margin-bottom: 12px;
  page-break-after: avoid;
}
h2 {
  font-size: 10.5pt;
  font-weight: 700;
  color: #0f172a;
  margin-top: 16px;
  margin-bottom: 8px;
  page-break-after: avoid;
}
h3 {
  font-size: 9.5pt;
  font-weight: 700;
  color: #1e40af;
  margin-top: 12px;
  margin-bottom: 6px;
  page-break-after: avoid;
}
h4 {
  font-size: 9pt;
  font-weight: 700;
  color: #334155;
  margin-top: 10px;
  margin-bottom: 4px;
}
p {
  margin: 4px 0 8px 0;
}
ul, ol {
  margin: 4px 0 8px 0;
  padding-left: 20px;
}
li {
  margin-bottom: 3px;
}
table {
  width: 100%;
  border-collapse: collapse;
  margin: 10px 0 16px 0;
  font-size: 8pt;
  line-height: 1.35;
  page-break-inside: avoid;
}
th, td {
  border: 1px solid #cbd5e1;
  padding: 5px 7px;
  text-align: left;
  vertical-align: top;
}
th {
  background-color: #f1f5f9;
  font-weight: 700;
  color: #1e293b;
}
tr:nth-child(even) td {
  background-color: #f8fafc;
}
pre {
  background-color: #f8fafc;
  border: 1px solid #e2e8f0;
  border-radius: 4px;
  padding: 8px 10px;
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  font-size: 7.5pt;
  line-height: 1.35;
  overflow-x: auto;
  white-space: pre-wrap;
  word-break: break-word;
  margin: 8px 0;
  page-break-inside: avoid;
}
code {
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  font-size: 8pt;
  background-color: #f1f5f9;
  padding: 1px 4px;
  border-radius: 3px;
  color: #0f172a;
}
pre code {
  background-color: transparent;
  padding: 0;
}
img {
  max-width: 95%;
  height: auto;
  border: 1px solid #cbd5e1;
  border-radius: 4px;
  margin: 8px auto;
  display: block;
  page-break-inside: avoid;
}
.caption {
  font-size: 7.5pt;
  color: #64748b;
  text-align: center;
  font-style: italic;
  margin-top: 4px;
  margin-bottom: 12px;
}
hr {
  border: none;
  border-top: 1px solid #e2e8f0;
  margin: 16px 0;
}
.page-break {
  page-break-before: always;
}
"""

def md_to_html(md):
    lines = md.split("\n")
    out = []
    in_code = False
    code_block = []
    in_table = False
    table_rows = []
    
    i = 0
    while i < len(lines):
        line = lines[i]
        
        # Code fence
        if line.startswith("```"):
            if in_code:
                in_code = False
                out.append(f"<pre><code>{html.escape(chr(10).join(code_block))}</code></pre>")
                code_block = []
            else:
                in_code = True
                code_block = []
            i += 1
            continue
            
        if in_code:
            code_block.append(line)
            i += 1
            continue
            
        # Table
        if line.strip().startswith("|") and line.strip().endswith("|"):
            if not in_table:
                in_table = True
                table_rows = []
            table_rows.append(line)
            i += 1
            continue
        elif in_table:
            in_table = False
            # Render table
            out.append("<table>")
            is_header = True
            for r in table_rows:
                cells = [c.strip() for c in r.strip()[1:-1].split("|")]
                if all(re.match(r"^:?-+:?$", c) for c in cells if c):
                    is_header = False
                    continue
                tag = "th" if is_header else "td"
                row_html = "".join(f"<{tag}>{parse_inline(c)}</{tag}>" for c in cells)
                out.append(f"<tr>{row_html}</tr>")
                if is_header:
                    is_header = False
            out.append("</table>")
            
        # Headings
        if line.startswith("# "):
            title = parse_inline(line[2:])
            # Add page break before Section 1-7
            if any(title.startswith(f"{n} ") for n in range(1, 8)):
                out.append(f'<div class="page-break"></div><h1>{title}</h1>')
            else:
                out.append(f"<h1>{title}</h1>")
            i += 1
            continue
        if line.startswith("## "):
            out.append(f"<h2>{parse_inline(line[3:])}</h2>")
            i += 1
            continue
        if line.startswith("### "):
            out.append(f"<h3>{parse_inline(line[4:])}</h3>")
            i += 1
            continue
        if line.startswith("#### "):
            out.append(f"<h4>{parse_inline(line[5:])}</h4>")
            i += 1
            continue
            
        # Horizontal rule
        if line.strip() in ("---", "***", "___"):
            out.append("<hr>")
            i += 1
            continue
            
        # Image
        img_match = re.match(r"^!\[(.*?)\]\((.*?)\)$", line.strip())
        if img_match:
            alt, src = img_match.groups()
            # If src is relative or file://, resolve
            if src.startswith("file://"):
                src_path = src.replace("file://", "")
            else:
                src_path = str(base_dir / src)
            out.append(f'<img src="file://{src_path}" alt="{html.escape(alt)}">')
            i += 1
            continue
            
        # List items
        if line.strip().startswith("* ") or line.strip().startswith("- "):
            out.append(f"<ul><li>{parse_inline(line.strip()[2:])}</li></ul>")
            i += 1
            continue
        if re.match(r"^\d+\.\s", line.strip()):
            m = re.match(r"^\d+\.\s(.*)", line.strip())
            out.append(f"<ol><li>{parse_inline(m.group(1))}</li></ol>")
            i += 1
            continue
            
        # Italic caption
        if line.strip().startswith("*Caption:"):
            out.append(f'<div class="caption">{parse_inline(line.strip()[1:-1])}</div>')
            i += 1
            continue
            
        # Standard paragraph
        if line.strip():
            out.append(f"<p>{parse_inline(line.strip())}</p>")
        else:
            out.append("")
        i += 1
        
    if in_table:
        out.append("<table>")
        is_header = True
        for r in table_rows:
            cells = [c.strip() for c in r.strip()[1:-1].split("|")]
            if all(re.match(r"^:?-+:?$", c) for c in cells if c):
                is_header = False
                continue
            tag = "th" if is_header else "td"
            row_html = "".join(f"<{tag}>{parse_inline(c)}</{tag}>" for c in cells)
            out.append(f"<tr>{row_html}</tr>")
            if is_header:
                is_header = False
        out.append("</table>")
        
    # Merge consecutive <ul> and <ol>
    html_text = "\n".join(out)
    html_text = re.sub(r"</ul>\s*<ul>", "", html_text)
    html_text = re.sub(r"</ol>\s*<ol>", "", html_text)
    return html_text

def parse_inline(text):
    # Escape HTML special characters first (except markdown chars)
    # Inline code
    text = re.sub(r"`([^`]+)`", lambda m: f"<code>{html.escape(m.group(1))}</code>", text)
    # Bold
    text = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", text)
    # Italic
    text = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", text)
    # Links
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', text)
    return text

body_html = md_to_html(text)

full_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>ArogyaSaathi — SCSE4041 Milestone 2 Official Report</title>
<style>
{css}
</style>
</head>
<body>
{body_html}
</body>
</html>"""

with open(html_path, "w", encoding="utf-8") as f:
    f.write(full_html)

print(f"Generated HTML: {html_path} ({len(full_html)} bytes)")
