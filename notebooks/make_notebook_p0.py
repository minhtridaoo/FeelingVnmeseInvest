"""Đóng notebook Kaggle cho P0 (4 phép kiểm rẻ) + P1-I1 (mô tả đặt trước). Chạy: python make_notebook_p0.py [out.ipynb]"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
SRC = HERE.parent / "src" / "layers"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "p0_i1_visec_kaggle.ipynb"


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": s.strip("\n").splitlines(True)}


def wf(name):
    return code(f"%%writefile /kaggle/working/{name}\n" + (SRC / name).read_text(encoding="utf-8"))


cells = [
    md("""
# P0 + I1 — Kiểm rẻ trên hidden state L1 và thử khuôn "mô tả giọng đặt trước" (Kaggle GPU T4 x2)

Quy tắc quyết định khoá trước: `docs/PREREG_P0.md`.

**Cài đặt:**
- Accelerator: **GPU T4 x2**
- Internet: **bật**

**Input** (Add Input):
1. Dataset `visec-l1-inputs`, cái đã dùng cho L1: `asr_orig.jsonl`, `v1_folds.csv`, `adapter_fold_5/`.
2. *(Nếu có)* **Output của notebook L1** đã Save Version: Add Input → Your Work → notebook L1. Có output này thì bỏ qua được bước chạy lại L1 (~65 phút).

**Các bước:**

| Bước | Nội dung | Thời gian ước lượng |
|---|---|---|
| 1–3 | Cài thư viện, tải ViSEC, tìm input, tải trước LLaMA | khoảng 10 phút |
| 4 | Nếu không có output L1: dựng lại và dump lại L1 trên 2 GPU | khoảng 65 phút; có output thì bỏ qua |
| 5 | Dựng prompt I1 + **chạy thử 8 câu** | khoảng 5 phút |
| 6 | Dump I1 trên 2 GPU (chỉ adapter, T/TP/TPs) | khoảng 25 phút |
| 7 | P0 + I1 trên GPU | khoảng 40–60 phút |
| 8 | Đóng gói `p0_results.zip` | dưới 1 phút |

- **Bấm thẳng Save Version → Save & Run All được.** Cell 1–6 tự `DỪNG` nếu sai (GPU, file ViSEC, input, chạy thử 8 câu, số phần dump).
- Bước phân tích (cell 7) có hỏng thì **không** làm version ERROR: notebook vẫn đóng gói log, và hidden đã dump vẫn được lưu ở output, để lần sau dùng lại (cell 3 tự tìm). Kaggle xoá toàn bộ output của version ERROR.
- Cuối log phải có `ALL OK`. Nếu thấy `HỎNG` thì gửi zip/log cho Claude.
"""),
    code("""
# 1. Thư viện + kiểm GPU
!pip -q install -U "peft>=0.17" bitsandbytes accelerate praat-parselmouth soundfile
import torch, transformers, peft, os, glob, json
print("torch", torch.__version__, "| transformers", transformers.__version__, "| peft", peft.__version__)
assert torch.cuda.device_count() == 2, "DỪNG: cần Accelerator = GPU T4 x2"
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
# 3. Tìm input (+ output L1 nếu có) và tải trước LLaMA-3-8B
def one(pat):
    hits = sorted(glob.glob('/kaggle/input/**/' + pat, recursive=True))
    assert hits, f'DỪNG: không thấy {pat} trong /kaggle/input'
    return hits[0]
ASR_P, FOLDS_P = one('asr_orig.jsonl'), one('v1_folds.csv')
ADAPTER_P = sorted([os.path.dirname(p) for p in glob.glob('/kaggle/input/**/adapter_config.json', recursive=True)],
                   key=lambda p: ('fold_5' not in p, p))[0]
done_l1 = glob.glob('/kaggle/input/**/l1_hs/adapter/TP/shard0_DONE.json', recursive=True)
ex_l1 = glob.glob('/kaggle/input/**/l1_inputs/examples.parquet', recursive=True)
if done_l1 and ex_l1:
    HS_L1 = done_l1[0].split('/adapter/TP/')[0]
    IN_L1 = os.path.dirname(ex_l1[0])
    n = len(glob.glob(HS_L1 + '/*/*/shard*_DONE.json'))
    assert n == 16, f'DỪNG: output L1 chỉ có {n}/16 phần'
    RERUN_L1 = False
else:
    HS_L1, IN_L1, RERUN_L1 = '/kaggle/working/l1_hs', '/kaggle/working/l1_inputs', True
print('ADAPTER', ADAPTER_P); print('L1 hidden:', HS_L1, '| inputs:', IN_L1, '| CHẠY LẠI L1:', RERUN_L1)
# I1 đã dump ở lần chạy trước (vd lần chạy hỏng ở P0d) -> dùng lại, bỏ qua cell 6
HS_I1, REUSE_I1 = '/kaggle/working/i1_hs', False
for p in glob.glob('/kaggle/input/**/i1_hs/adapter/TP/shard0_DONE.json', recursive=True):
    h = p.split('/adapter/TP/')[0]
    if len(glob.glob(h + '/adapter/*/shard*_DONE.json')) == 6:
        HS_I1, REUSE_I1 = h, True
        break
print('I1 hidden:', HS_I1, '| DÙNG LẠI I1:', REUSE_I1)
from huggingface_hub import snapshot_download
snapshot_download('unsloth/llama-3-8b-Instruct', allow_patterns=['*.json', '*.safetensors', 'tokenizer*'])
print('base model cached')
"""),
    wf("l1_build_inputs.py"),
    wf("l1_dump_hidden.py"),
    wf("p0_checks.py"),
    code("""
# 4. (CHỈ khi không có output L1) dựng lại + dump lại L1 trên 2 GPU, khoảng 65 phút
import subprocess, time
def dump_2gpu(inputs, out, extra=''):
    procs = []
    for k in (0, 1):
        cmd = (f'cd /kaggle/working && CUDA_VISIBLE_DEVICES={k} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True '
               f'python l1_dump_hidden.py --inputs {inputs} --adapter "{ADAPTER_P}" --out {out} --shard {k} --nshard 2 {extra} '
               f'> {out}_dump{k}.log 2>&1')
        procs.append(subprocess.Popen(cmd, shell=True))
        time.sleep(90)
    for p in procs:
        p.wait()
    print(subprocess.run(f'grep -h -E "DONE|rror" /kaggle/working/{out}_dump0.log /kaggle/working/{out}_dump1.log | tail -20',
                         shell=True, capture_output=True, text=True).stdout)
if RERUN_L1:
    !cd /kaggle/working && python l1_build_inputs.py --parquet data/visec_hf_mirror.parquet --asr "$ASR_P" --folds "$FOLDS_P" --out l1_inputs --nproc 4 2>&1 | tail -5
    dump_2gpu('l1_inputs', 'l1_hs')
    n = len(glob.glob('/kaggle/working/l1_hs/*/*/shard*_DONE.json'))
    assert n == 16, f'DỪNG: L1 mới xong {n}/16 — chạy lại cell này'
print('L1 sẵn sàng')
"""),
    code("""
# 5. Dựng prompt I1 (mô tả giọng đặt TRƯỚC hội thoại) + CHẠY THỬ 8 câu
!cd /kaggle/working && python l1_build_inputs.py --parquet data/visec_hf_mirror.parquet --asr "$ASR_P" --folds "$FOLDS_P" --out i1_inputs --nproc 4 --format desc_first 2>&1 | tail -12
import pandas as pd
a = pd.read_parquet(f'{IN_L1}/examples.parquet'); b = pd.read_parquet('/kaggle/working/i1_inputs/examples.parquet')
assert sorted(a.uid.unique()) == sorted(b.uid.unique()), 'DỪNG: I1 khác tập câu với L1'
pa = pd.read_csv(f'{IN_L1}/prosody.csv', dtype={'uid': str}, encoding='utf-8-sig').set_index('uid').sort_index()
pb = pd.read_csv('/kaggle/working/i1_inputs/prosody.csv', dtype={'uid': str}, encoding='utf-8-sig').set_index('uid').sort_index()
assert (pa.desc == pb.desc).all() and (pa.donor_uid == pb.donor_uid).all(), 'DỪNG: mô tả/donor khác L1'
!cd /kaggle/working && rm -rf i1_smoke && CUDA_VISIBLE_DEVICES=0 python l1_dump_hidden.py --inputs i1_inputs --adapter "$ADAPTER_P" --out i1_smoke --variants adapter --conds T,TP,TPs --limit 8 --gen_check 8 2>&1 | grep -E "span check|GEN_CHECK|DONE|rror" | tail -12
g = pd.read_csv('/kaggle/working/i1_smoke/gen_check_shard0.csv'); print(g[['uid', 'gold', 'gen', 'scored']])
assert (g.gen == g.scored).sum() >= 7, 'DỪNG: nhãn chấm điểm lệch nhãn sinh chữ'
print('SMOKE OK')
"""),
    code("""
# 6. Dump I1 trên 2 GPU (adapter; T, TP, TPs), khoảng 25 phút. Bỏ qua nếu đã có i1_hs trong input (cell 3)
if not REUSE_I1:
    dump_2gpu('i1_inputs', 'i1_hs', '--variants adapter --conds T,TP,TPs')
n = len(glob.glob(HS_I1 + '/*/*/shard*_DONE.json'))
assert n == 6, f'DỪNG: I1 mới xong {n}/6 — chạy lại cell này'
print('I1 DUMP OK')
"""),
    code("""
# 7. P0 + I1 trên GPU0. Hỏng thì KHÔNG raise (để version không ERROR, giữ được i1_hs ở output); log đầy đủ ở p0_results/p0_checks.log
os.makedirs('/kaggle/working/p0_results', exist_ok=True)
!cd /kaggle/working && CUDA_VISIBLE_DEVICES=0 python p0_checks.py --hs "{HS_L1}" --inputs "{IN_L1}" --hs_i1 "{HS_I1}" --inputs_i1 i1_inputs --out p0_results 2>&1 | grep -v -i warn | tee p0_results/p0_checks.log | tail -80
P0_OK = os.path.exists('/kaggle/working/p0_results/p0_report.txt')
print('P0 OK' if P0_OK else 'P0 HỎNG — xem p0_results/p0_checks.log. i1_hs vẫn được lưu ở output để chạy lại nhanh')
"""),
    code("""
# 8. Đóng gói kết quả nhỏ
from IPython.display import Image, display
if os.path.exists('/kaggle/working/p0_results/fig_p0a_fusion.png'):
    display(Image('/kaggle/working/p0_results/fig_p0a_fusion.png'))
import glob, shutil  # chép bằng Python: dòng ! bị IPython thay $d/$v/$c bằng biến Python → thư mục rỗng (lỗi 05/12)
for d in sorted(glob.glob(os.path.join(HS_I1, '*', '*'))):
    v, c = os.path.basename(os.path.dirname(d)), os.path.basename(d)
    dst = os.path.join('/kaggle/working/p0_results/i1_scores', v, c); os.makedirs(dst, exist_ok=True)
    for pat in ('shard*_DONE.json', 'shard*_final.npy', 'shard*_lens.npy', 'shard*_index.csv'):
        for f in glob.glob(os.path.join(d, pat)): shutil.copy(f, dst)
print('đã chép điểm nhãn:', len(glob.glob('/kaggle/working/p0_results/i1_scores/*/*/*')), 'file')
!cd /kaggle/working && cp i1_inputs/build_report.txt p0_results/i1_build_report.txt && cp i1_smoke/gen_check_shard0.csv p0_results/i1_gen_check.csv && cp i1_hs_dump*.log p0_results/ 2>/dev/null; zip -qr p0_results.zip p0_results && ls -la p0_results.zip
print('ALL OK — tải /kaggle/working/p0_results.zip' if P0_OK else 'P0 HỎNG — tải p0_results.zip (có p0_checks.log) gửi Claude')
"""),
]
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT, len(cells), "cells")
