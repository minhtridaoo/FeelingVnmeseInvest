"""Dựng docs/BAO_CAO_TIEN_DO_2026-12-07.html từ file Markdown (cùng nội dung) + sơ đồ SVG inline (in được, không cần mạng)."""
import pathlib
import re
import sys

import markdown

SRC = pathlib.Path(sys.argv[1])
OUT = pathlib.Path(sys.argv[2])
md = SRC.read_text(encoding="utf-8")

SVG = r"""<figure class="fig"><svg viewBox="0 0 1200 440" role="img" aria-label="Sơ đồ pipeline: audio qua ASR thành lời và qua Praat thành đặc trưng giọng; đặc trưng thành mô tả chữ hoặc vector; prompt builder; LLM; nhãn; chấm điểm">
<defs><marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#6b6a65"/></marker></defs>
<g font-family="Segoe UI, system-ui, sans-serif">
<rect x="10" y="185" width="120" height="70" rx="10" fill="#1d1d1b"/><text x="70" y="214" text-anchor="middle" fill="#fff" font-size="14" font-weight="700">Audio ViSEC</text><text x="70" y="234" text-anchor="middle" fill="#d9d6cc" font-size="11">4.999 câu · 16 kHz</text>
<rect x="165" y="40" width="170" height="60" rx="9" fill="#fff" stroke="#d9d6cc" stroke-width="1.5"/><text x="250" y="66" text-anchor="middle" font-size="13" font-weight="700">ASR PhoWhisper</text><text x="250" y="85" text-anchor="middle" font-size="11" fill="#6b6a65">medium → lời tiếng Việt</text>
<rect x="165" y="120" width="170" height="50" rx="9" fill="#f6e3e3" stroke="#a33a3a" stroke-dasharray="5 4"/><text x="250" y="141" text-anchor="middle" font-size="12" font-weight="700" fill="#a33a3a">Căn chỉnh âm tiết CTC</text><text x="250" y="158" text-anchor="middle" font-size="10.5" fill="#a33a3a">ALIGN không đạt → dừng</text>
<rect x="165" y="285" width="170" height="80" rx="9" fill="#fff" stroke="#d9d6cc" stroke-width="1.5"/><text x="250" y="309" text-anchor="middle" font-size="13" font-weight="700">Praat: đặc trưng giọng</text><text x="250" y="327" text-anchor="middle" font-size="10.5" fill="#6b6a65">F0, cường độ, tốc độ (5)</text><text x="250" y="342" text-anchor="middle" font-size="10.5" fill="#6b6a65">+ khoảng F0, F0 cuối, HNR,</text><text x="250" y="356" text-anchor="middle" font-size="10.5" fill="#6b6a65">tỉ lệ hữu thanh (= 9)</text>
<rect x="370" y="285" width="150" height="80" rx="9" fill="#fff" stroke="#d9d6cc" stroke-width="1.5"/><text x="445" y="315" text-anchor="middle" font-size="12.5" font-weight="700">z theo người nói</text><text x="445" y="334" text-anchor="middle" font-size="11" fill="#6b6a65">→ 5 mức (phân vị)</text>
<rect x="555" y="250" width="200" height="62" rx="9" fill="#e6f2ea" stroke="#2f7d4f" stroke-width="1.5"/><text x="655" y="274" text-anchor="middle" font-size="12.5" font-weight="700" fill="#2f7d4f">Mô tả giọng bằng chữ</text><text x="655" y="293" text-anchor="middle" font-size="10.5">5 đặc trưng (TP) · 9 (TPI2) · EN/VI</text>
<rect x="555" y="330" width="200" height="62" rx="9" fill="#e5eef9" stroke="#1d5fa8" stroke-width="1.5"/><text x="655" y="354" text-anchor="middle" font-size="12.5" font-weight="700" fill="#1d5fa8">Vector giọng (đợt 3)</text><text x="655" y="373" text-anchor="middle" font-size="10.5">9 z → MLP → 4 token nhúng (TV, TPV)</text>
<rect x="790" y="150" width="150" height="120" rx="10" fill="#fff" stroke="#1d1d1b" stroke-width="1.5"/><text x="865" y="176" text-anchor="middle" font-size="13" font-weight="700">Prompt builder</text><text x="865" y="196" text-anchor="middle" font-size="10.5" fill="#6b6a65">T · TP · TPs · P</text><text x="865" y="212" text-anchor="middle" font-size="10.5" fill="#6b6a65">TPI3 · TPvi · TPI2</text><text x="865" y="228" text-anchor="middle" font-size="10.5" fill="#6b6a65">TV · TPV · TPsp</text><text x="865" y="250" text-anchor="middle" font-size="10" fill="#6b6a65">4 nhãn trong &lt;answer&gt;</text>
<rect x="975" y="150" width="150" height="120" rx="10" fill="#1d1d1b"/><text x="1050" y="186" text-anchor="middle" fill="#fff" font-size="13.5" font-weight="700">LLaMA-3-8B</text><text x="1050" y="205" text-anchor="middle" fill="#d9d6cc" font-size="11">+ LoRA r16 (QLoRA)</text><text x="1050" y="228" text-anchor="middle" fill="#d9d6cc" font-size="11">hoặc Qwen2.5-7B</text>
<rect x="975" y="300" width="150" height="56" rx="9" fill="#fdeee4" stroke="#c2410c" stroke-width="1.5"/><text x="1050" y="323" text-anchor="middle" font-size="12" font-weight="700" fill="#c2410c">Nhãn cảm xúc</text><text x="1050" y="341" text-anchor="middle" font-size="10.5">happy/sad/neutral/angry</text>
<rect x="955" y="380" width="235" height="52" rx="9" fill="#fff" stroke="#d9d6cc" stroke-width="1.5"/><text x="1072" y="401" text-anchor="middle" font-size="11.5" font-weight="700">Chấm điểm</text><text x="1072" y="419" text-anchor="middle" font-size="10">greedy · macro-F1/WF1 · CI theo nhóm</text>
<rect x="975" y="40" width="150" height="56" rx="9" fill="#f2eaf7" stroke="#7a3fa0" stroke-dasharray="5 4"/><text x="1050" y="63" text-anchor="middle" font-size="11.5" font-weight="700" fill="#7a3fa0">Mổ layer (L1, L3)</text><text x="1050" y="81" text-anchor="middle" font-size="10.5" fill="#7a3fa0">probe layer 0 → 32</text>
</g>
<g fill="none" stroke="#6b6a65" stroke-width="2">
<path d="M130,205 C150,205 145,70 163,70" marker-end="url(#ar)"/><path d="M130,235 C150,235 145,325 163,325" marker-end="url(#ar)"/>
<path d="M250,100 L250,118" marker-end="url(#ar)" stroke-dasharray="4 3"/>
<path d="M335,325 L368,325" marker-end="url(#ar)"/><path d="M520,315 C538,315 535,281 553,281" marker-end="url(#ar)"/><path d="M520,335 C538,335 535,361 553,361" marker-end="url(#ar)"/>
<path d="M335,70 C600,70 700,170 788,180" marker-end="url(#ar)"/><path d="M755,281 C772,281 770,230 788,228" marker-end="url(#ar)"/><path d="M755,361 C778,361 772,250 788,250" marker-end="url(#ar)"/>
<path d="M940,210 L973,210" marker-end="url(#ar)"/><path d="M1050,270 L1050,298" marker-end="url(#ar)"/><path d="M1050,356 L1050,378" marker-end="url(#ar)"/>
<path d="M1050,150 L1050,98" stroke="#7a3fa0" stroke-dasharray="4 3" marker-end="url(#ar)"/>
</g></svg><figcaption>Hình 1. Pipeline: đầu vào → từng khối → đầu ra. Khung đỏ nét đứt: nhánh đã dừng. Khung tím: phân tích bên trong LLM.</figcaption></figure>"""

# bỏ khối mermaid (HTML dùng SVG), giữ ASCII dự phòng
md2 = re.sub(r"### 3\.1 Mermaid\s*```mermaid.*?```", "### 3.1 Sơ đồ\n\n[[SVG]]\n\n*(Bản Mermaid có trong file Markdown.)*", md, flags=re.S)
def fix_lists(text):
    """python-markdown: cần dòng trống trước danh sách và thụt 4 dấu cách cho danh sách con (file .md giữ nguyên)."""
    out, in_code = [], False
    item = re.compile(r"^( *)([-*]|\d+\.) ")
    for line in text.split(chr(10)):
        if line.startswith("```"):
            in_code = not in_code
        if not in_code:
            m = item.match(line)
            if m:
                ind = len(m.group(1))
                line = " " * (ind * 2) + line[ind:]
                prev = out[-1] if out else ""
                if ind == 0 and prev.strip() and not item.match(prev) and not prev.startswith("|"):
                    out.append("")
        out.append(line)
    return chr(10).join(out)


html = markdown.markdown(fix_lists(md2), extensions=["tables", "fenced_code", "toc", "sane_lists"])
html = html.replace("<p>[[SVG]]</p>", SVG)

CSS = """
:root{--ink:#1d1d1b;--muted:#6b6a65;--line:#d9d6cc;--bg:#f7f6f2;--acc:#1d5fa8}
*{box-sizing:border-box} body{margin:0;background:var(--bg);color:var(--ink);font:14.5px/1.55 "Segoe UI",system-ui,sans-serif}
.wrap{max-width:1080px;margin:0 auto;padding:30px 34px 60px;background:#fff;box-shadow:0 0 0 1px var(--line)}
h1{font-size:25px;margin:0 0 6px;letter-spacing:-.01em} h2{font-size:19px;margin:34px 0 10px;padding-top:10px;border-top:2px solid var(--ink)}
h3{font-size:15.5px;margin:22px 0 8px} p,li{color:#2b2a27} a{color:var(--acc)}
table{border-collapse:collapse;width:100%;margin:8px 0 14px;font-size:12.8px} th,td{border:1px solid var(--line);padding:6px 8px;vertical-align:top;text-align:left}
th{background:#efede7;font-weight:600} tr:nth-child(even) td{background:#fbfaf7}
code{font:12.5px ui-monospace,Consolas,monospace;background:#f1efe9;padding:1px 4px;border-radius:4px}
pre{background:#f4f3ee;border:1px solid var(--line);border-radius:8px;padding:12px;overflow:auto;font-size:11.5px;line-height:1.35}
pre code{background:none;padding:0}
.fig{margin:10px 0 16px;border:1px solid var(--line);border-radius:10px;padding:12px;background:#fff} .fig svg{width:100%;height:auto} figcaption{font-size:12px;color:var(--muted);margin-top:6px}
hr{border:0;border-top:1px solid var(--line);margin:22px 0}
@media print{body{background:#fff;font-size:11.5px} .wrap{box-shadow:none;padding:0;max-width:none} h2{break-before:page} h2:first-of-type{break-before:auto}
 table,pre,.fig,tr{break-inside:avoid} a{color:inherit;text-decoration:none} @page{size:A4;margin:14mm 12mm}}
"""
doc = f"""<!DOCTYPE html><html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Báo cáo tiến độ — FeelingVnmeseInvest (07/12/2026)</title><style>{CSS}</style></head><body><div class="wrap">{html}</div></body></html>"""
OUT.write_text(doc, encoding="utf-8")
print("wrote", OUT, len(doc) // 1024, "KB")
