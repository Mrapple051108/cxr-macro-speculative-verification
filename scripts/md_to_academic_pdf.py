import os
import re
import subprocess
import sys
from pathlib import Path
import fitz  # PyMuPDF

PANDOC = r"C:\Users\17189\AppData\Local\Pandoc\pandoc.EXE"
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
BASE_DIR = Path(r"C:\Users\17189\.gemini\antigravity\brain\87baea0d-f26f-49b9-a65e-1f1ae3ee6c14")
SCRATCH = BASE_DIR / "scratch"
AUDIT_DIR = SCRATCH / "pdf_audit"
AUDIT_DIR.mkdir(parents=True, exist_ok=True)


def make_arch_svg(lang: str) -> str:
    if lang == "zh":
        t = {
            "cap": "图 1：风险约束的报告级选择性复审框架与无参考胸片独立扩展",
            "main_lbl": "主任务：有参考报告的文本事实验证（含独立 CRC 风险校准）",
            "in1": "参考 + 候选报告",
            "in2": "文本配对输入",
            "d1": "1. 轻量错误预测器",
            "d2": "110M 分布 · 4.5–4.9 ms",
            "d3": "六类分布与不确定性",
            "g1": "2. 报告级风险门控",
            "g2": "独立 600 例 CRC",
            "fast": "低风险放行草稿：96.25% (1,155 / 1,200 例) · 零图谱 / 零大模型",
            "esc": "高风险升级：3.75% (45 / 1,200 例)",
            "s1": "3. 按需知识冲突",
            "s2": "仅升级报告构冲突图",
            "v1": "4. 大模型六类复审",
            "v2": "原生批量模板推理",
            "out1": "最终输出",
            "out2": "六类计数 · 存在",
            "out3": "排序 · 漏报告警",
            "ext_lbl": "独立跨模态扩展：无参考正面胸片图文验证（不共享文本 CRC 校准流程）",
            "e1": "正面胸片 + 候选报告",
            "e2": "医学图文融合 (10.6 ms)",
            "e3": "四类可观察错 + 既往不可判",
            "e4": "独立评估视觉与 VLM 边界",
        }
        font_fam = "'Microsoft YaHei', 'Segoe UI', sans-serif"
    else:
        t = {
            "cap": "Figure 1: Report-Level Selective Verification Framework and Independent CXR Extension",
            "main_lbl": "Primary Task: Reference-Based Text Verification (with Independent CRC Risk Calibration)",
            "in1": "Ref + Candidate",
            "in2": "Paired Text Input",
            "d1": "1. Lightweight Predictor",
            "d2": "110M Dist. · 4.5–4.9 ms",
            "d3": "6-Cat Dist. & Uncertainty",
            "g1": "2. Report Risk Gate",
            "g2": "Independent 600-Case CRC",
            "fast": "Fast Accept Draft: 96.25% (1,155 / 1,200) · Zero Graph / Zero LLM Cost",
            "esc": "Escalate: 3.75% (45 / 1,200)",
            "s1": "3. On-Demand Conflict",
            "s2": "Escalation-Only Graph",
            "v1": "4. LLM 6-Cat Verifier",
            "v2": "Native Batched Template",
            "out1": "Final Outputs",
            "out2": "Counts & Presence",
            "out3": "Rank & OM Alert",
            "ext_lbl": "Independent Multimodal Extension: Reference-Free Frontal CXR Verification (Does NOT Share Text CRC)",
            "e1": "Frontal CXR + Report",
            "e2": "Medical Fusion (10.6 ms)",
            "e3": "4 Observable + Prior Unk.",
            "e4": "Visual Gain & VLM Audit",
        }
        font_fam = "'Segoe UI', Arial, sans-serif"

    return f"""
<figure class="fig-block arch-figure">
<svg viewBox="0 0 980 356" width="100%" xmlns="http://www.w3.org/2000/svg" style="font-family: {font_fam}; background: #ffffff;">
  <defs>
    <marker id="arr" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#334155"/>
    </marker>
    <marker id="arr-grn" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.8" markerHeight="6.8" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#15803D"/>
    </marker>
    <marker id="arr-org" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.8" markerHeight="6.8" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#C2410C"/>
    </marker>
  </defs>

  <!-- Primary Text Spine Outer Frame -->
  <rect x="6" y="6" width="968" height="242" rx="10" fill="#FAFCFF" stroke="#CBD5E1" stroke-width="1.2"/>
  <text x="20" y="27" text-anchor="start" font-size="11.8" font-weight="700" fill="#1F4E79">{t["main_lbl"]}</text>

  <!-- Fast-accept top green highway -->
  <path d="M 418 116 L 418 49 L 896 49 L 896 98" fill="none" stroke="#15803D" stroke-width="2.4" marker-end="url(#arr-grn)"/>
  <rect x="444" y="35" width="428" height="27" rx="13" fill="#DCFCE7" stroke="#22C55E" stroke-width="1.2"/>
  <text x="658" y="53" text-anchor="middle" font-size="11.2" font-weight="700" fill="#166534">{t["fast"]}</text>

  <!-- Input Box -->
  <rect x="18" y="116" width="124" height="76" rx="8" fill="#1F4E79" stroke="#0F2C47" stroke-width="1.5"/>
  <text x="80" y="149" text-anchor="middle" font-size="11.8" font-weight="700" fill="#FFFFFF">{t["in1"]}</text>
  <text x="80" y="172" text-anchor="middle" font-size="10.4" fill="#DBEAFE">{t["in2"]}</text>

  <!-- Stage 1: Draft -->
  <rect x="164" y="108" width="166" height="92" rx="8" fill="#EFF6FF" stroke="#2563B8" stroke-width="1.6"/>
  <text x="247" y="134" text-anchor="middle" font-size="11.8" font-weight="700" fill="#1E3A8A">{t["d1"]}</text>
  <text x="247" y="158" text-anchor="middle" font-size="10.6" font-weight="600" fill="#2563B8">{t["d2"]}</text>
  <text x="247" y="182" text-anchor="middle" font-size="10.2" fill="#334155">{t["d3"]}</text>

  <!-- Stage 2: Gate -->
  <rect x="352" y="114" width="136" height="80" rx="8" fill="#ECFDF5" stroke="#008578" stroke-width="1.8"/>
  <text x="420" y="148" text-anchor="middle" font-size="11.8" font-weight="700" fill="#065F46">{t["g1"]}</text>
  <text x="420" y="172" text-anchor="middle" font-size="10.4" font-weight="600" fill="#0F766E">{t["g2"]}</text>

  <!-- Escalate Badge -->
  <rect x="436" y="210" width="192" height="25" rx="6" fill="#FFEDD5" stroke="#EA580C" stroke-width="1.1"/>
  <text x="532" y="227" text-anchor="middle" font-size="10.6" font-weight="700" fill="#9A3412">{t["esc"]}</text>
  <path d="M 488 154 L 512 154" fill="none" stroke="#C2410C" stroke-width="2.1" marker-end="url(#arr-org)"/>
  <line x1="500" y1="156" x2="500" y2="209" stroke="#EA580C" stroke-width="1.2" stroke-dasharray="3,2"/>

  <!-- Stage 3: Sparse -->
  <rect x="514" y="116" width="144" height="76" rx="8" fill="#F5F3FF" stroke="#7756B5" stroke-width="1.6"/>
  <text x="586" y="148" text-anchor="middle" font-size="11.6" font-weight="700" fill="#4C1D95">{t["s1"]}</text>
  <text x="586" y="172" text-anchor="middle" font-size="10.2" fill="#475569">{t["s2"]}</text>

  <!-- Stage 4: Verify -->
  <rect x="680" y="116" width="146" height="76" rx="8" fill="#FFF7ED" stroke="#C2410C" stroke-width="1.6"/>
  <text x="753" y="148" text-anchor="middle" font-size="11.6" font-weight="700" fill="#9A3412">{t["v1"]}</text>
  <text x="753" y="172" text-anchor="middle" font-size="10.2" fill="#475569">{t["v2"]}</text>

  <!-- Final Output -->
  <rect x="848" y="100" width="114" height="108" rx="8" fill="#FFFFFF" stroke="#1F4E79" stroke-width="1.8"/>
  <rect x="848" y="100" width="114" height="31" rx="7" fill="#1F4E79"/>
  <text x="905" y="120.5" text-anchor="middle" font-size="11.4" font-weight="700" fill="#FFFFFF">{t["out1"]}</text>
  <text x="905" y="156" text-anchor="middle" font-size="10.4" font-weight="600" fill="#0F172A">{t["out2"]}</text>
  <text x="905" y="182" text-anchor="middle" font-size="10.2" fill="#475569">{t["out3"]}</text>

  <!-- Main horizontal arrows -->
  <line x1="142" y1="154" x2="162" y2="154" stroke="#334155" stroke-width="1.9" marker-end="url(#arr)"/>
  <line x1="330" y1="154" x2="350" y2="154" stroke="#008578" stroke-width="1.9" marker-end="url(#arr)"/>
  <line x1="658" y1="154" x2="678" y2="154" stroke="#C2410C" stroke-width="1.9" marker-end="url(#arr-org)"/>
  <line x1="826" y1="154" x2="846" y2="154" stroke="#334155" stroke-width="1.9" marker-end="url(#arr)"/>

  <!-- Bottom Independent Multimodal Extension Container -->
  <rect x="6" y="262" width="968" height="88" rx="10" fill="#F8FAFC" stroke="#64748B" stroke-width="1.3" stroke-dasharray="6,4"/>
  <text x="20" y="283" text-anchor="start" font-size="11.2" font-weight="700" fill="#334155">{t["ext_lbl"]}</text>

  <rect x="18" y="295" width="196" height="43" rx="6" fill="#E0F2FE" stroke="#0284C7" stroke-width="1.3"/>
  <text x="116" y="321" text-anchor="middle" font-size="10.8" font-weight="700" fill="#0C4A6E">{t["e1"]}</text>

  <rect x="242" y="295" width="222" height="43" rx="6" fill="#FFFFFF" stroke="#2563B8" stroke-width="1.3"/>
  <text x="353" y="321" text-anchor="middle" font-size="10.8" font-weight="700" fill="#1E3A8A">{t["e2"]}</text>

  <rect x="492" y="295" width="226" height="43" rx="6" fill="#FFFFFF" stroke="#008578" stroke-width="1.3"/>
  <text x="605" y="321" text-anchor="middle" font-size="10.6" font-weight="700" fill="#065F46">{t["e3"]}</text>

  <rect x="746" y="295" width="216" height="43" rx="6" fill="#FEF2F2" stroke="#CC572E" stroke-width="1.3"/>
  <text x="854" y="321" text-anchor="middle" font-size="10.6" font-weight="700" fill="#9A3412">{t["e4"]}</text>

  <line x1="214" y1="316.5" x2="240" y2="316.5" stroke="#475569" stroke-width="1.7" marker-end="url(#arr)"/>
  <line x1="464" y1="316.5" x2="490" y2="316.5" stroke="#475569" stroke-width="1.7" marker-end="url(#arr)"/>
  <line x1="718" y1="316.5" x2="744" y2="316.5" stroke="#475569" stroke-width="1.7" marker-end="url(#arr)"/>
</svg>
<figcaption>{t["cap"]}</figcaption>
</figure>
"""


def preprocess_markdown(md_text: str, lang: str, base_dir: Path) -> str:
    # 1. Replace mermaid fenced block (and its optional markdown caption line right beneath) with clean placeholder
    md_text = re.sub(
        r"```mermaid\s*\n.*?\n```(?:\s*\n+\*(?:图\s*1|Figure\s*1)[^\n]*\*)?",
        "\n\nARCH_SVG_PLACEHOLDER\n\n",
        md_text,
        flags=re.DOTALL,
    )

    # 2. Replace \mathbb{1} with \mathbf{1} for universal MathML rendering
    md_text = md_text.replace(r"\mathbb{1}", r"\mathbf{1}")

    # 3. Ensure blank line before list start after normal paragraph line, and blank lines around display math
    def normalize_blocks(text: str) -> str:
        lines = text.splitlines()
        out = []
        list_re = re.compile(r"^\s*(?:[-*]|\d+\.)\s+")
        for idx, line in enumerate(lines):
            stripped = line.strip()
            # Blank line before list item if previous line is non-empty prose (not heading, not list, not blockquote, not table)
            if list_re.match(line) and out:
                prev = out[-1]
                prev_s = prev.strip()
                if (
                    prev_s != ""
                    and not list_re.match(prev)
                    and not prev_s.startswith("#")
                    and not prev_s.startswith(">")
                    and not prev_s.startswith("|")
                    and not prev_s.startswith("$$")
                    and not prev.startswith("   ")
                ):
                    out.append("")
            # Blank lines around single-line display math $$...$$
            if stripped.startswith("$$") and stripped.endswith("$$") and len(stripped) > 4:
                if out and out[-1].strip() != "":
                    out.append("")
                out.append(line)
                if idx + 1 < len(lines) and lines[idx + 1].strip() != "":
                    out.append("")
            else:
                out.append(line)
        return "\n".join(out)

    md_text = normalize_blocks(md_text)

    # 4. Prevent line breaks right after tree-indent prefixes in tables
    md_text = md_text.replace("| ├ ", "| ├\u00A0").replace("| └ ", "| └\u00A0")

    # 5. Convert standalone image markdown ![caption](path) into clean HTML <figure> with file:/// URI
    def repl_img(m):
        cap = m.group(1).strip()
        raw_path = m.group(2).strip().replace("\\", "/")
        p = Path(raw_path)
        if not p.is_absolute():
            p = (base_dir / raw_path).resolve()
        if not p.exists():
            raise FileNotFoundError(f"Missing image referenced in markdown: {p}")
        uri = "file:///" + str(p).replace("\\", "/").lstrip("/")
        return (
            f'\n<figure class="fig-block">\n'
            f'  <img src="{uri}" alt="{cap}" />\n'
            f'  <figcaption>{cap}</figcaption>\n'
            f'</figure>\n'
        )

    md_text = re.sub(r"^!\[([^\]]+)\]\(([^)]+)\)\s*$", repl_img, md_text, flags=re.MULTILINE)

    # 6. Clean horizontal rules "---" so they don't add wasted gaps before headings
    md_text = re.sub(r"\n---\n", "\n\n", md_text)

    return md_text


def postprocess_html(html_text: str, lang: str) -> str:
    # 0. Remove Pandoc's default inline <style>...</style> (which forces max-width: 36em!) and title-block-header
    html_text = re.sub(r"<style\b.*?</style>", "", html_text, flags=re.DOTALL)
    html_text = re.sub(r'<header id="title-block-header">.*?</header>', "", html_text, flags=re.DOTALL)

    # 1. Inject inline vector SVG architecture diagram directly into HTML (untouched by Pandoc!)
    svg_block = make_arch_svg(lang)
    html_text = html_text.replace("<p>ARCH_SVG_PLACEHOLDER</p>", svg_block)
    html_text = html_text.replace("ARCH_SVG_PLACEHOLDER", svg_block)

    # 2. Tag tables with >= 8 columns as "wide-table" and >= 10 columns as "xwide-table"
    def tag_table(m):
        tbl = m.group(0)
        thead_m = re.search(r"<thead>(.*?)</thead>", tbl, flags=re.DOTALL)
        if not thead_m:
            return tbl
        ncols = len(re.findall(r"<th[\s>]", thead_m.group(1)))
        if ncols >= 10:
            cls = "xwide-table"
        elif ncols >= 8:
            cls = "wide-table"
        else:
            cls = "std-table"
        if 'class="' in tbl[:80]:
            return tbl.replace('class="', f'class="{cls} ', 1)
        return tbl.replace("<table", f'<table class="{cls}"', 1)

    html_text = re.sub(r"<table\b.*?</table>", tag_table, html_text, flags=re.DOTALL)

    # 3. Wrap real paper <h1> + subtitle/metadata up to first <h2> inside paper-header banner
    m_hdr = re.search(r"(<h1\b.*?)(?=<h2\b)", html_text, flags=re.DOTALL)
    if m_hdr:
        banner = f'<header class="paper-header">\n{m_hdr.group(1).strip()}\n</header>\n'
        html_text = html_text[:m_hdr.start()] + banner + html_text[m_hdr.end():]

    # 4. Inject clean full-width academic stylesheet
    if lang == "zh":
        body_font = "'Microsoft YaHei', 'PingFang SC', 'Segoe UI', sans-serif"
        head_font = "'Microsoft YaHei', 'Segoe UI', sans-serif"
        base_size = "9.1pt"
        line_h = "1.52"
        running_title = "面向胸部影像报告事实验证的风险约束宏观投机推理"
    else:
        body_font = "'Georgia', 'Times New Roman', serif"
        head_font = "'Segoe UI', 'Arial', sans-serif"
        base_size = "9.05pt"
        line_h = "1.41"
        running_title = "Risk-Constrained Macro-Speculative Inference for Chest Radiology Report Verification"

    css = f"""
<style>
  @page {{
    size: A4 portrait;
    margin: 15mm 13.5mm 16mm 13.5mm;
    @top-right {{
      content: "{running_title}";
      font-family: {head_font};
      font-size: 7.2pt;
      color: #64748B;
    }}
    @bottom-center {{
      content: counter(page) " / " counter(pages);
      font-family: {head_font};
      font-size: 8.2pt;
      color: #475569;
    }}
  }}
  @page :first {{
    @top-right {{ content: none; }}
  }}

  * {{
    box-sizing: border-box;
  }}

  html, body {{
    width: 100%;
    max-width: none !important;
    margin: 0 !important;
    padding: 0 !important;
    font-family: {body_font};
    font-size: {base_size};
    line-height: {line_h};
    color: #1E293B;
    text-align: justify;
    hyphens: auto;
    -webkit-print-color-adjust: exact;
    print-color-adjust: exact;
  }}

  /* Header / Title Block */
  .paper-header {{
    text-align: center;
    border-bottom: 2px solid #1F4E79;
    padding-bottom: 10px;
    margin-bottom: 14px;
  }}
  .paper-header h1 {{
    font-family: {head_font};
    font-size: 15.5pt;
    line-height: 1.28;
    color: #0F172A;
    margin: 0 0 4px 0;
    font-weight: 700;
    text-align: center;
  }}
  .paper-header h3 {{
    font-family: {head_font};
    font-size: 10.6pt;
    line-height: 1.32;
    color: #1F4E79;
    margin: 0 0 8px 0;
    font-weight: 600;
    text-align: center;
  }}
  .paper-header p {{
    text-align: center;
    margin: 4px auto 0 auto;
    padding: 6px 14px;
    background: #F8FAFC;
    border-left: 3px solid #1F4E79;
    border-right: 3px solid #1F4E79;
    border-radius: 4px;
    font-size: 8.3pt;
    line-height: 1.46;
    color: #334155;
  }}
  .paper-header blockquote {{
    margin: 8px auto 0 auto;
    padding: 7px 14px;
    background: #F8FAFC;
    border-left: 3px solid #1F4E79;
    border-right: 3px solid #1F4E79;
    border-radius: 4px;
    font-size: 8.4pt;
    line-height: 1.48;
    color: #334155;
    text-align: center;
  }}
  .paper-header blockquote p {{
    font-size: 8.4pt;
    margin: 0;
  }}

  /* Headings */
  h2 {{
    font-family: {head_font};
    font-size: 12.2pt;
    color: #1F4E79;
    border-bottom: 1.2px solid #CBD5E1;
    padding-bottom: 3px;
    margin: 15px 0 8px 0;
    break-after: avoid;
    page-break-after: avoid;
  }}
  h3 {{
    font-family: {head_font};
    font-size: 10.4pt;
    color: #0F172A;
    margin: 11px 0 5px 0;
    break-after: avoid;
    page-break-after: avoid;
  }}
  h4 {{
    font-family: {head_font};
    font-size: 9.0pt;
    color: #1E293B;
    margin: 10px 0 4px 0;
    font-weight: 700;
    break-after: avoid;
    page-break-after: avoid;
  }}

  p {{
    margin: 0 0 6px 0;
  }}
  ul, ol {{
    margin: 4px 0 7px 0;
    padding-left: 20px;
  }}
  li {{
    margin-bottom: 3.5px;
  }}

  blockquote {{
    margin: 6px 0 8px 0;
    padding: 6px 11px;
    background: #F8FAFC;
    border-left: 3px solid #1B7F6E;
    color: #334155;
    font-size: 8.5pt;
    line-height: 1.44;
  }}
  blockquote p {{
    margin: 0;
  }}

  code {{
    font-family: 'Consolas', 'Cascadia Mono', 'Courier New', monospace;
    font-size: 0.88em;
    background: #F1F5F9;
    padding: 0.5px 3px;
    border-radius: 2.5px;
    color: #0F172A;
  }}

  /* MathML styling */
  math {{
    font-family: 'Cambria Math', 'STIX Two Math', 'Latin Modern Math', serif;
    font-size: 1.0em;
  }}
  math[display="block"] {{
    margin: 7px 0;
    font-size: 0.98em;
  }}

  /* Figures */
  .fig-block {{
    break-inside: avoid;
    page-break-inside: avoid;
    margin: 11px 0 13px 0;
    padding: 7px 7px 6px 7px;
    border: 0.7px solid #E2E8F0;
    border-radius: 5px;
    background: #FFFFFF;
    text-align: center;
  }}
  .fig-block img, .fig-block svg {{
    width: 100%;
    max-width: 100%;
    height: auto;
    display: block;
    margin: 0 auto;
  }}
  .fig-block figcaption {{
    font-family: {head_font};
    font-size: 8.3pt;
    color: #334155;
    margin-top: 5px;
    line-height: 1.35;
    text-align: center;
    font-weight: 600;
  }}

  /* Academic Booktabs Tables (full 183mm printable width!) */
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 4px 0 10px 0;
    font-family: {head_font};
    font-size: 7.9pt;
    line-height: 1.28;
    text-align: left;
    border-top: 1.5px solid #1E293B;
    border-bottom: 1.5px solid #1E293B;
    table-layout: auto;
  }}
  table.wide-table {{
    font-size: 7.4pt;
    line-height: 1.24;
  }}
  table.xwide-table {{
    font-size: 6.8pt;
    line-height: 1.22;
    table-layout: fixed;
  }}
  table thead {{
    display: table-header-group;
    background: #F1F5F9;
    border-bottom: 1.1px solid #334155;
  }}
  table tr {{
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  table tbody tr:nth-child(even) {{
    background: #FAFCFF;
  }}
  table th, table td {{
    padding: 3.2px 4.5px;
    vertical-align: middle;
    border-bottom: 0.4px solid #E2E8F0;
    word-wrap: break-word;
    overflow-wrap: break-word;
  }}
  table.wide-table th, table.wide-table td {{
    padding: 2.8px 3.6px;
  }}
  table.xwide-table th, table.xwide-table td {{
    padding: 2.6px 3.0px;
  }}
  table th {{
    font-weight: 700;
    color: #0F172A;
  }}
  table code {{
    background: transparent;
    padding: 0;
    font-size: 0.95em;
  }}
  /* Balanced column widths for 11-column Table 3 */
  table.xwide-table th:nth-child(1), table.xwide-table td:nth-child(1) {{ width: 13.5%; }}
  table.xwide-table th:nth-child(2), table.xwide-table td:nth-child(2) {{ width: 10.5%; }}
  table.xwide-table th:nth-child(3), table.xwide-table td:nth-child(3) {{ width: 9.5%; }}
  table.xwide-table th:nth-child(4), table.xwide-table td:nth-child(4) {{ width: 10.5%; }}
  table.xwide-table th:last-child, table.xwide-table td:last-child {{ width: 15.0%; }}

  /* References tighter */
  h2#参考文献references ~ p, h2#references ~ p {{
    font-size: 8.2pt;
    line-height: 1.38;
    margin-bottom: 3.5px;
    padding-left: 18px;
    text-indent: -18px;
  }}
</style>
"""
    html_text = html_text.replace("</head>", css + "\n</head>", 1)
    return html_text


def build_pdf(md_path: Path, pdf_path: Path, lang: str):
    raw_md = md_path.read_text(encoding="utf-8")
    prep_md = preprocess_markdown(raw_md, lang, md_path.parent)

    prep_md_path = SCRATCH / f"prep_{lang}.md"
    html_path = SCRATCH / f"render_{lang}.html"
    prep_md_path.write_text(prep_md, encoding="utf-8")

    # Run pandoc with MathML (pagetitle only — no auto title banner!)
    cmd_pandoc = [
        PANDOC,
        str(prep_md_path),
        "--from", "markdown+tex_math_dollars+pipe_tables+fenced_code_blocks+raw_html",
        "--to", "html5",
        "--standalone",
        "--mathml",
        "--metadata", f"pagetitle={'KG2026_Academic_Paper_' + lang.upper()}",
        "-o", str(html_path),
    ]
    res = subprocess.run(cmd_pandoc, capture_output=True, text=True, encoding="utf-8")
    if res.returncode != 0:
        print("PANDOC STDERR:", res.stderr)
        raise RuntimeError(f"Pandoc failed for {lang}")

    html_text = html_path.read_text(encoding="utf-8")
    html_text = postprocess_html(html_text, lang)
    html_path.write_text(html_text, encoding="utf-8")

    # Quick HTML integrity check for unrendered LaTeX (excluding hidden MathML <annotation> tags)
    body_only = html_text.split("<body>", 1)[-1]
    body_visible = re.sub(r"<annotation\b.*?</annotation>", "", body_only, flags=re.DOTALL)
    bad_patterns = [r"\$\$", r"\\begin\{", r"\\frac\{", r"\\mathbb\{", r"\\operatorname\{", r"\\text\{"]
    found_bad = []
    for pat in bad_patterns:
        hits = re.findall(pat, body_visible)
        if hits:
            found_bad.append((pat, len(hits)))
    if found_bad:
        print(f"[WARNING {lang}] Potential unrendered LaTeX in visible HTML:", found_bad)
    else:
        print(f"[CHECK {lang}] ZERO unrendered LaTeX patterns in visible HTML!")

    if lang == "en":
        cjk_hits = re.findall(r"[\u4e00-\u9fff]", body_visible)
        print(f"[CHECK en] CJK character count in visible HTML: {len(cjk_hits)}")

    # Render via Edge Headless
    html_uri = "file:///" + str(html_path).replace("\\", "/")
    cmd_edge = [
        EDGE,
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--no-pdf-header-footer",
        f"--print-to-pdf={str(pdf_path)}",
        html_uri,
    ]
    res_e = subprocess.run(cmd_edge, capture_output=True, text=True, encoding="utf-8", timeout=120)
    if not pdf_path.exists() or pdf_path.stat().st_size < 50000:
        print("EDGE STDOUT:", res_e.stdout)
        print("EDGE STDERR:", res_e.stderr)
        raise RuntimeError(f"Edge print-to-pdf failed for {lang}")

    # Inspect via PyMuPDF
    doc = fitz.open(str(pdf_path))
    n_pages = len(doc)
    size_mb = pdf_path.stat().st_size / (1024 * 1024)
    print(f"[OK {lang}] Generated {pdf_path.name}: {n_pages} pages, {size_mb:.2f} MB")

    # Check right-margin overflow & export key pages for visual audit
    overflow_pages = []
    for i, page in enumerate(doc):
        pw = page.rect.width  # ~595 pt for A4
        max_x1 = 0.0
        for b in page.get_text("blocks"):
            if b[2] > max_x1:
                max_x1 = b[2]
        if max_x1 > pw - 20:  # < ~7mm right margin
            overflow_pages.append((i + 1, round(max_x1, 1), round(pw, 1)))
    print(f"[MARGIN AUDIT {lang}] Pages with text x1 > pw-20pt: {overflow_pages}")

    # Render audit PNGs for selected pages (first, arch, wide tables, figures, last)
    # Render ALL pages at 110 dpi to check thumbnails/key pages quickly
    out_sub = AUDIT_DIR / lang
    out_sub.mkdir(parents=True, exist_ok=True)
    for f in out_sub.glob("*.png"):
        f.unlink()
    for i, page in enumerate(doc):
        pix = page.get_pixmap(dpi=130)
        pix.save(str(out_sub / f"page_{i+1:02d}.png"))

    # Also log which pages contain which tables/figures
    for i, page in enumerate(doc):
        txt = page.get_text("text")
        markers = re.findall(r"(?:表\s*\d+|图\s*\d+|Table\s+\d+|Figure\s+\d+)", txt)
        uniq = list(dict.fromkeys(markers))
        imgs = len(page.get_images())
        if uniq or imgs:
            print(f"  [{lang} p.{i+1:02d}] imgs={imgs} refs={uniq[:8]}")
    doc.close()


if __name__ == "__main__":
    zh_md = BASE_DIR / "KG2026_完整学术论文_终稿_答辩修订版.md"
    zh_pdf = BASE_DIR / "KG2026_完整学术论文_终稿_中文版.pdf"

    en_md = BASE_DIR / "KG2026_Final_Academic_Paper_EN.md"
    en_pdf = BASE_DIR / "KG2026_Final_Academic_Paper_EN.pdf"

    build_pdf(zh_md, zh_pdf, "zh")
    build_pdf(en_md, en_pdf, "en")
    print("ALL PDFS BUILT AND AUDITED.")
