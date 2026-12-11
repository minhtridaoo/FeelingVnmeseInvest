"""Đóng notebook Kaggle trích embedding SSL đóng băng cho ViSEC (PREREG_P4, bước F-e). Chạy: python make_notebook_ssl.py

Đầu ra notebook: /kaggle/working/ssl_emb/{<model>.npy, layers_<model>.json, uids.txt, embed_report.txt} + ssl_emb.zip.
Sau đó ở máy: python src/baselines/ssl_fusion.py --root . --emb results/B/ssl_emb --out results/B/ssl_fusion
"""
import json
from pathlib import Path

HERE = Path(__file__).parent
SRC = HERE.parent / "src" / "baselines"
OUT = HERE / "ssl_visec_kaggle.ipynb"
MODELS = "facebook/wav2vec2-xls-r-300m,nguyenvulebinh/wav2vec2-base-vietnamese-250h"


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)}


def wf(path):
    return code(f"%%writefile /kaggle/working/{path.name}\n" + path.read_text(encoding="utf-8"))


cells = [
    md(f"""
# P4 / F-e — Trích embedding SSL (đóng băng) cho ViSEC

Quy tắc đọc khoá trước: `docs/layers/PREREG_P4.md`. Notebook này **không train**; chỉ trích embedding (trung bình theo thời gian ở một số layer). Bộ phân loại + ghép muộn với LLM chạy ở máy (CPU).

**Cài đặt:** Accelerator **GPU T4** (x1 là đủ) · Internet **bật** · Input: dataset `kaggle-upload-l1` (cần `v1_folds.csv`).

Mô hình: `{MODELS.replace(',', '`, `')}`.

| Bước | Nội dung | Thời gian ước lượng |
|---|---|---|
| 1–3 | Cài thư viện, tải ViSEC (kiểm sha256), tìm input | khoảng 5 phút |
| 4 | **Chạy thử 8 câu** | khoảng 3 phút |
| 5 | Trích 4.999 câu × 2 mô hình | khoảng 20–40 phút |
| 6 | Đóng gói `ssl_emb.zip` (khoảng 150–200 MB) | dưới 2 phút |

**Bấm thẳng Save Version** được. Cuối log phải có `ALL OK`. Tải `ssl_emb.zip`, bỏ vào `results/results full/`, báo Claude.
"""),
    code("""
# 1. Thư viện
!pip -q install -U soundfile
import torch, transformers, os, glob, shutil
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
hits = sorted(glob.glob('/kaggle/input/**/v1_folds.csv', recursive=True))
assert hits, 'DỪNG: không thấy v1_folds.csv trong /kaggle/input (Add Input: dataset kaggle-upload-l1)'
FOLDS_P = hits[0]; print(FOLDS_P)
"""),
    wf(SRC / "ssl_embed.py"),
    code(f"""
# 4. CHẠY THỬ 8 câu (mô hình nhỏ)
!cd /kaggle/working && rm -rf ssl_smoke && python ssl_embed.py --parquet data/visec_hf_mirror.parquet --folds "$FOLDS_P" --out ssl_smoke --limit 8 --models nguyenvulebinh/wav2vec2-base-vietnamese-250h 2>&1 | grep -v -i warn | tail -6
assert os.path.exists('/kaggle/working/ssl_smoke/embed_report.txt'), 'DỪNG: chạy thử hỏng — gửi log cho Claude'
print('SMOKE OK')
"""),
    code(f"""
# 5. Trích toàn bộ
!cd /kaggle/working && python ssl_embed.py --parquet data/visec_hf_mirror.parquet --folds "$FOLDS_P" --out ssl_emb --models {MODELS} 2>&1 | grep -v -i warn | tail -20
EMB_OK = os.path.exists('/kaggle/working/ssl_emb/embed_report.txt')
print('EMBED OK' if EMB_OK else 'EMBED HỎNG')
"""),
    code("""
# 6. Đóng gói
shutil.make_archive('/kaggle/working/ssl_emb', 'zip', '/kaggle/working', 'ssl_emb')
print(os.path.getsize('/kaggle/working/ssl_emb.zip') // 2**20, 'MB')
print('ALL OK — tải /kaggle/working/ssl_emb.zip' if EMB_OK else 'HỎNG — gửi log cho Claude')
"""),
]
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT, len(cells), "cells")
