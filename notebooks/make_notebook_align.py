"""Đóng notebook Kaggle căn chỉnh âm tiết bằng CTC (PREREG_ALIGN). Chạy: python make_notebook_align.py

Đầu ra notebook: /kaggle/working/align_ctc/{syllables_ctc.parquet, align_report.txt, v1c_ctc.txt} + align_ctc.zip.
Output này dùng làm input cho notebook train TPI3ctc (cell 4 tự tìm syllables_ctc.parquet).
"""
import json
from pathlib import Path

HERE = Path(__file__).parent
SRC = HERE.parent / "src" / "visec"
import sys
# Lần thử lại theo PREREG_ALIGN (model lớn): python make_notebook_align.py --model nguyenvulebinh/wav2vec2-large-vi-vlsp2020 --tag large
_a = sys.argv[1:]
MODEL = _a[_a.index("--model") + 1] if "--model" in _a else ""
TAG = _a[_a.index("--tag") + 1] if "--tag" in _a else ""
OUT = HERE / ("align_ctc_visec_kaggle.ipynb" if not TAG else f"align_ctc_{TAG}_visec_kaggle.ipynb")


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": s.strip("\n").splitlines(True)}


def wf(path):
    return code(f"%%writefile /kaggle/working/{path.name}\n" + path.read_text(encoding="utf-8"))


cells = [
    md("""
# ALIGN — Căn chỉnh âm tiết ViSEC bằng CTC (wav2vec2 tiếng Việt)

Quy tắc quyết định khoá trước: `docs/layers/PREREG_ALIGN.md`.

**Cài đặt:**
- Accelerator: **GPU T4** (x1 là đủ; không có GPU vẫn chạy được, chậm hơn)
- Internet: **bật**

**Input:** dataset `kaggle-upload-l1` (cần `asr_orig.jsonl`, `v1_folds.csv`).

| Bước | Nội dung | Thời gian ước lượng |
|---|---|---|
| 1–3 | Cài thư viện, tải ViSEC, tìm input | khoảng 5 phút |
| 4 | **Chạy thử 8 câu** | khoảng 2 phút |
| 5 | Căn chỉnh 4.999 câu | khoảng 15–30 phút |
| 6 | V1c: R²(thanh) của độ dốc F0 âm tiết với mốc CTC, đóng gói `align_ctc.zip` | dưới 2 phút |

- **Bấm thẳng Save Version** được. Cuối log phải có `ALL OK`.
- Tải `align_ctc.zip` gửi Claude. Claude so với mốc PhoWhisper ở máy, rồi đọc theo PREREG_ALIGN.
- Nếu đạt: notebook train `TPI3ctc` lấy **output của notebook này làm input**.
"""),
    code("""
# 1. Thư viện
!pip -q install -U praat-parselmouth soundfile
import torch, transformers, os, glob, json, shutil, subprocess
print('torch', torch.__version__, '| transformers', transformers.__version__, '| GPU', torch.cuda.device_count())
"""),
    code("""
# 2. Tải ViSEC (cùng file đã kiểm)
import hashlib, urllib.request
os.makedirs('/kaggle/working/data', exist_ok=True)
P = '/kaggle/working/data/visec_hf_mirror.parquet'
if not os.path.exists(P):
    urllib.request.urlretrieve('https://huggingface.co/datasets/Vinh727/HusTep_ViSEC/resolve/main/data/train-00000-of-00001.parquet', P)
assert hashlib.sha256(open(P, 'rb').read()).hexdigest() == '6300d01d81596c98a7eeeb468a713b905fc6071e953467fc3cb2a3c82f97b223', 'DỪNG: file ViSEC khác'
print('ViSEC ok')
"""),
    code("""
# 3. Tìm input
def one(pat):
    hits = sorted(glob.glob('/kaggle/input/**/' + pat, recursive=True))
    assert hits, f'DỪNG: không thấy {pat} trong /kaggle/input'
    return hits[0]
ASR_P, FOLDS_P = one('asr_orig.jsonl'), one('v1_folds.csv')
print(ASR_P, FOLDS_P)
"""),
    wf(SRC / "v1d_ctc_align.py"),
    wf(SRC / "v1c_syllable_tone_slope.py"),
    code("""
# 4. CHẠY THỬ 8 câu
!cd /kaggle/working && rm -rf align_smoke && python v1d_ctc_align.py --parquet data/visec_hf_mirror.parquet --asr "$ASR_P" --folds "$FOLDS_P" --out align_smoke --limit 8 2>&1 | grep -v -i warn | tail -8
assert os.path.exists('/kaggle/working/align_smoke/syllables_ctc.parquet'), 'DỪNG: chạy thử hỏng'
print('SMOKE OK')
"""),
    code("""
# 5. Căn chỉnh toàn bộ
!cd /kaggle/working && python v1d_ctc_align.py --parquet data/visec_hf_mirror.parquet --asr "$ASR_P" --folds "$FOLDS_P" --out align_ctc 2>&1 | grep -v -i warn | tail -20
ALIGN_OK = os.path.exists('/kaggle/working/align_ctc/syllables_ctc.parquet')
print('ALIGN OK' if ALIGN_OK else 'ALIGN HỎNG')
"""),
    code("""
# 6. V1c trên mốc CTC (so với PhoWhisper làm ở máy) + đóng gói
if ALIGN_OK:
    r = subprocess.run(['python', 'v1c_syllable_tone_slope.py', '--syllables', 'align_ctc/syllables_ctc.parquet', '--folds', FOLDS_P],
                       cwd='/kaggle/working', capture_output=True, text=True)
    print(r.stdout[-3000:], r.stderr[-1500:])
    open('/kaggle/working/align_ctc/v1c_ctc.txt', 'w', encoding='utf-8').write(r.stdout + r.stderr)
shutil.make_archive('/kaggle/working/align_ctc', 'zip', '/kaggle/working', 'align_ctc')
print('ALL OK — tải /kaggle/working/align_ctc.zip' if ALIGN_OK else 'HỎNG — tải align_ctc.zip (nếu có) và log gửi Claude')
"""),
]
if TAG:  # đổi tên thư mục/zip đầu ra và truyền --model (không đụng vào các cell %%writefile)
    for c in cells:
        src = "".join(c["source"])
        if src.startswith("%%writefile"):
            continue
        src = src.replace("align_ctc", f"align_ctc_{TAG}").replace("python v1d_ctc_align.py --parquet", f"python v1d_ctc_align.py --model {MODEL} --parquet")
        if c["cell_type"] == "markdown":
            src = src.replace("# ALIGN — Căn chỉnh", f"# ALIGN (lần thử lại, model `{MODEL}`) — Căn chỉnh", 1)
        c["source"] = src.splitlines(True)
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT, len(cells), "cells")
