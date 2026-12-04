"""Đóng 3 script L1 vào một notebook Kaggle (GPU T4 x2). Chạy: python make_notebook.py <đường dẫn .ipynb ra>"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
SRC = HERE.parent / "src" / "layers"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "l1_layers_visec_kaggle.ipynb"


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": s.strip("\n").splitlines(True)}


def wf(name):
    return code(f"%%writefile /kaggle/working/{name}\n" + (SRC / name).read_text(encoding="utf-8"))


cells = [
    md("""
# L1 — Mổ layer SpeechCueLLM trên tiếng Việt (ViSEC) — Kaggle GPU T4 x2

**Mục tiêu (lời dặn của Thực):** cho LLM đọc tiếng Việt có lời + mô tả giọng, lưu hidden state ở các layer đầu, giữa và cuối, rồi mổ ra phân tích. Quy tắc quyết định đã khoá trước trong `PREREG_L1.md`.

**Cài đặt notebook:**
- Accelerator: **GPU T4 x2**
- Internet: **bật**
- Input: **1 dataset** chứa `asr_orig.jsonl`, `v1_folds.csv` và thư mục `adapter_fold_5/`. Đây là thư mục `kaggle_upload_L1` mà Claude đã chuẩn bị; tên dataset đặt tuỳ ý.

**Các bước:**

| Bước | Nội dung | Thời gian ước lượng |
|---|---|---|
| 1–3 | Cài thư viện, tải ViSEC, tìm input, tải trước LLaMA-3-8B | khoảng 10 phút |
| 4 | Dựng prompt và đặc trưng giọng (CPU Kaggle) | khoảng 5 phút |
| 5 | **Chạy thử 8 câu** | khoảng 3 phút |
| 6 | Chạy đủ trên 2 GPU song song | khoảng 1–2 giờ |
| 7 | Probe trên GPU | khoảng 30–60 phút |
| 8 | Đóng gói kết quả nhỏ | dưới 1 phút |

- Nếu một cell báo **`DỪNG`** hoặc `AssertionError`: **không chạy tiếp**, gửi log của cell đó cho Claude.
- Cell 6 và cell 7 có thể chạy lại: phần nào đã xong sẽ được bỏ qua.
- Khi chạy xong, tải **`l1_results.zip`** (vài MB) ở tab Output. Hidden state (khoảng 7 GB) để lại trên Kaggle; muốn giữ cho vòng sau thì dùng **Save Version → Save & Run All**.
"""),
    code("""
# 1. Thư viện + kiểm GPU
!pip -q install -U "peft>=0.17" bitsandbytes accelerate praat-parselmouth soundfile
import torch, transformers, peft
print("torch", torch.__version__, "| transformers", transformers.__version__, "| peft", peft.__version__)
n = torch.cuda.device_count()
print("GPU:", [torch.cuda.get_device_name(i) for i in range(n)])
assert n == 2, "DỪNG: cần Accelerator = GPU T4 x2"
"""),
    code("""
# 2. Tải ViSEC (bản sao HF, cùng file đã kiểm ở V0/V1)
import os, hashlib, urllib.request
os.makedirs('/kaggle/working/data', exist_ok=True)
P = '/kaggle/working/data/visec_hf_mirror.parquet'
if not os.path.exists(P):
    urllib.request.urlretrieve('https://huggingface.co/datasets/Vinh727/HusTep_ViSEC/resolve/main/data/train-00000-of-00001.parquet', P)
h = hashlib.sha256(open(P, 'rb').read()).hexdigest(); print(h)
assert h == '6300d01d81596c98a7eeeb468a713b905fc6071e953467fc3cb2a3c82f97b223', 'DỪNG: file ViSEC khác bản đã kiểm'
"""),
    code("""
# 3. Tìm input + tải trước LLaMA-3-8B (2 tiến trình sau dùng chung cache)
import glob, json
def one(pat):
    hits = sorted(glob.glob('/kaggle/input/**/' + pat, recursive=True))
    assert hits, f'DỪNG: không thấy {pat} trong /kaggle/input — đã Add Input dataset chưa?'
    return hits[0]
ASR = one('asr_orig.jsonl'); FOLDS = one('v1_folds.csv')
cands = [os.path.dirname(p) for p in glob.glob('/kaggle/input/**/adapter_config.json', recursive=True)]
cands = sorted(cands, key=lambda p: ('fold_5' not in p, p))
assert cands, 'DỪNG: không thấy adapter_config.json'
ADAPTER = cands[0]
assert os.path.exists(os.path.join(ADAPTER, 'adapter_model.safetensors')), 'DỪNG: thiếu adapter_model.safetensors'
cfg = json.load(open(os.path.join(ADAPTER, 'adapter_config.json')))
print('ASR', ASR); print('FOLDS', FOLDS); print('ADAPTER', ADAPTER, '| r', cfg['r'], '| base', cfg['base_model_name_or_path'])
assert cfg['base_model_name_or_path'] == 'unsloth/llama-3-8b-Instruct'
json.dump(dict(ASR=ASR, FOLDS=FOLDS, ADAPTER=ADAPTER), open('/kaggle/working/paths.json', 'w'))
from huggingface_hub import snapshot_download
snapshot_download('unsloth/llama-3-8b-Instruct', allow_patterns=['*.json', '*.safetensors', 'tokenizer*'])
print('base model cached')
"""),
    wf("l1_build_inputs.py"),
    wf("l1_dump_hidden.py"),
    wf("l1_probe.py"),
    code("""
# 4. Dựng prompt + đặc trưng giọng (CPU của Kaggle, 4 nhân)
import json, subprocess
PTH = json.load(open('/kaggle/working/paths.json'))
ASR_P, FOLDS_P, ADAPTER_P = PTH['ASR'], PTH['FOLDS'], PTH['ADAPTER']
!cd /kaggle/working && python l1_build_inputs.py --parquet data/visec_hf_mirror.parquet --asr "$ASR_P" --folds "$FOLDS_P" --out l1_inputs --nproc 4 2>&1 | tail -40
assert os.path.exists('/kaggle/working/l1_inputs/examples.parquet'), 'DỪNG: bước dựng prompt hỏng'
"""),
    code("""
# 5. CHẠY THỬ 8 câu trên GPU0 (cả adapter lẫn base, đủ 4 điều kiện) + đối chiếu với sinh chữ thật
!cd /kaggle/working && rm -rf l1_smoke && CUDA_VISIBLE_DEVICES=0 python l1_dump_hidden.py --inputs l1_inputs --adapter "$ADAPTER_P" --out l1_smoke --limit 8 --gen_check 8 2>&1 | grep -v -i -E "warn|Loading" | tail -45
import pandas as pd
g = pd.read_csv('/kaggle/working/l1_smoke/gen_check_shard0.csv')
print(g[['uid', 'gold', 'gen', 'scored']])
done = glob.glob('/kaggle/working/l1_smoke/*/*/shard0_DONE.json')
assert len(done) == 8, f'DỪNG: chỉ xong {len(done)}/8 (biến thể x điều kiện)'
assert (g.gen == g.scored).sum() >= 7, 'DỪNG: nhãn chấm điểm lệch nhãn sinh chữ — gửi log cho Claude'
print('SMOKE OK')
"""),
    code("""
%%bash
# 6. CHẠY ĐỦ: GPU0 = shard 0, GPU1 = shard 1 (chạy lại cell này nếu bị ngắt: phần đã xong được bỏ qua)
cd /kaggle/working
A=$(python -c "import json;print(json.load(open('paths.json'))['ADAPTER'])")
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CUDA_VISIBLE_DEVICES=0 nohup python l1_dump_hidden.py --inputs l1_inputs --adapter "$A" --out l1_hs --shard 0 --nshard 2 > dump0.log 2>&1 &
sleep 90   # lệch giờ nạp mô hình để không tranh RAM
CUDA_VISIBLE_DEVICES=1 nohup python l1_dump_hidden.py --inputs l1_inputs --adapter "$A" --out l1_hs --shard 1 --nshard 2 > dump1.log 2>&1 &
wait
grep -h -E "LAST_NORMED|DONE|Error|rror:" dump0.log dump1.log | tail -30
ls l1_hs/*/*/*_DONE.json | wc -l    # phải = 16
du -sh l1_hs
"""),
    code("""
n_done = len(glob.glob('/kaggle/working/l1_hs/*/*/shard*_DONE.json'))
assert n_done == 16, f'DỪNG: mới xong {n_done}/16 — chạy lại cell 6 (xem dump0.log / dump1.log)'
print('DUMP OK')
"""),
    code("""
# 7. Probe trên GPU0 (logistic + ridge theo layer, bootstrap theo nhóm)
!cd /kaggle/working && CUDA_VISIBLE_DEVICES=0 python l1_probe.py --hs l1_hs --inputs l1_inputs --out l1_results 2>&1 | grep -v -i warn | tail -120
assert os.path.exists('/kaggle/working/l1_results/report.txt'), 'DỪNG: probe hỏng'
"""),
    code("""
# 8. Xem hình + đóng gói kết quả nhỏ để tải về
from IPython.display import Image, display
for f in sorted(glob.glob('/kaggle/working/l1_results/fig_*.png')):
    print(f); display(Image(f))
!cd /kaggle/working && cp l1_inputs/build_report.txt l1_inputs/prosody.csv dump0.log dump1.log l1_smoke/gen_check_shard0.csv l1_results/
!cd /kaggle/working && for d in l1_hs/*/*; do v=$(basename $(dirname $d)); c=$(basename $d); mkdir -p l1_results/scores/$v/$c && cp $d/shard*_DONE.json $d/shard*_final.npy $d/shard*_lens.npy $d/shard*_index.csv l1_results/scores/$v/$c/; done
!cd /kaggle/working && zip -qr l1_results.zip l1_results && ls -la l1_results.zip && du -sh l1_hs
print('ALL OK — tải /kaggle/working/l1_results.zip')
"""),
]
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT, len(cells), "cells")
