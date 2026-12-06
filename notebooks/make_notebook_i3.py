"""Đóng notebook Kaggle cho I3 (pitch đã trừ khuôn thanh điệu). Chạy: python make_notebook_i3.py [out.ipynb]

Quy tắc khoá trước: docs/layers/PREREG_I3.md. Cần hidden state L1 (biến thể adapter, 4 điều kiện) làm mốc so:
lấy từ output notebook L1 hoặc P0 nếu có, không thì notebook tự dump lại (chỉ adapter, khoảng 35 phút).
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
SRC = HERE.parent / "src" / "layers"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "i3_visec_kaggle.ipynb"


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": s.strip("\n").splitlines(True)}


def wf(name):
    return code(f"%%writefile /kaggle/working/{name}\n" + (SRC / name).read_text(encoding="utf-8"))


cells = [
    md("""
# I3 — Mô tả pitch đã trừ khuôn thanh điệu (Kaggle GPU T4 x2)

Quy tắc quyết định khoá trước: `docs/layers/PREREG_I3.md`.

**Cài đặt:**
- Accelerator: **GPU T4 x2**
- Internet: **bật**

**Input** (Add Input):
1. Dataset `visec-l1-inputs`, cái đã dùng cho L1: `asr_orig.jsonl`, `v1_folds.csv`, `adapter_fold_5/`.
2. *(Nếu có)* **Output của notebook L1 hoặc P0** đã Save Version: Add Input → Your Work → notebook đó. Cần thư mục `l1_hs/` (adapter T, TP, TPs, P) và `l1_inputs/`. Có output này thì bỏ qua được bước dump lại L1 (khoảng 35 phút).

**Các bước:**

| Bước | Nội dung | Thời gian ước lượng |
|---|---|---|
| 1–3 | Cài thư viện, tải ViSEC, tìm input, tải trước LLaMA | khoảng 10 phút |
| 4 | Nếu không có output L1: dựng lại và dump lại L1 (chỉ adapter) trên 2 GPU | khoảng 35 phút; có output thì bỏ qua |
| 5 | Dựng prompt I3 + kiểm hợp lệ + **chạy thử 8 câu** | khoảng 10 phút |
| 6 | Dump I3 trên 2 GPU (adapter; TP, TPs, P) | khoảng 25 phút |
| 7 | Phân tích I3 trên GPU (`p0_checks.py --only_alt`) | khoảng 30–45 phút |
| 8 | Đóng gói `i3_results.zip` | dưới 1 phút |

- **Bấm thẳng Save Version → Save & Run All được.** Cell 1–6 tự `DỪNG` nếu sai (GPU, file ViSEC, input, chạy thử 8 câu, số phần dump).
- Bước phân tích (cell 7) có hỏng thì **không** làm version ERROR: notebook vẫn đóng gói log, và hidden đã dump vẫn được lưu ở output, để lần sau dùng lại (cell 3 tự tìm). Kaggle xoá toàn bộ output của version ERROR.
- Cuối log phải có `ALL OK`. Nếu thấy `HỎNG` thì gửi zip/log cho Claude.
- Chạy song song với P0 trên tài khoản Kaggle thứ hai được: hai notebook không dùng chung file.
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
# 3. Tìm input (+ hidden state L1 nếu có) và tải trước LLaMA-3-8B
def one(pat):
    hits = sorted(glob.glob('/kaggle/input/**/' + pat, recursive=True))
    assert hits, f'DỪNG: không thấy {pat} trong /kaggle/input'
    return hits[0]
ASR_P, FOLDS_P = one('asr_orig.jsonl'), one('v1_folds.csv')
ADAPTER_P = sorted([os.path.dirname(p) for p in glob.glob('/kaggle/input/**/adapter_config.json', recursive=True)],
                   key=lambda p: ('fold_5' not in p, p))[0]
NEED = ['T', 'TP', 'TPs', 'P']
def l1_complete(hs):
    return all(len(glob.glob(f'{hs}/adapter/{c}/shard*_DONE.json')) == 2 for c in NEED)
cands = [p.split('/adapter/TP/')[0] for p in glob.glob('/kaggle/input/**/l1_hs/adapter/TP/shard0_DONE.json', recursive=True)]
cands = [h for h in cands if l1_complete(h)]
ex_l1 = glob.glob('/kaggle/input/**/l1_inputs/examples.parquet', recursive=True)
if cands and ex_l1:
    HS_L1, IN_L1, RERUN_L1 = cands[0], os.path.dirname(ex_l1[0]), False
else:
    HS_L1, IN_L1, RERUN_L1 = '/kaggle/working/l1_hs', '/kaggle/working/l1_inputs', True
print('ADAPTER', ADAPTER_P); print('L1 hidden:', HS_L1, '| inputs:', IN_L1, '| DUMP LẠI L1:', RERUN_L1)
# I3 đã dump ở lần chạy trước -> dùng lại, bỏ qua cell 6
HS_I3, REUSE_I3 = '/kaggle/working/i3_hs', False
for p in glob.glob('/kaggle/input/**/i3_hs/adapter/TP/shard0_DONE.json', recursive=True):
    h = p.split('/adapter/TP/')[0]
    if len(glob.glob(h + '/adapter/*/shard*_DONE.json')) == 6:
        HS_I3, REUSE_I3 = h, True
        break
print('I3 hidden:', HS_I3, '| DÙNG LẠI I3:', REUSE_I3)
from huggingface_hub import snapshot_download
snapshot_download('unsloth/llama-3-8b-Instruct', allow_patterns=['*.json', '*.safetensors', 'tokenizer*'])
print('base model cached')
"""),
    wf("l1_build_inputs.py"),
    wf("l1_dump_hidden.py"),
    wf("p0_checks.py"),
    code("""
# 4. Hàm dump trên 2 GPU + (CHỈ khi không có output L1) dựng lại và dump lại L1, chỉ adapter, khoảng 35 phút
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
    dump_2gpu('l1_inputs', 'l1_hs', '--variants adapter --conds T,TP,TPs,P')
    assert l1_complete('/kaggle/working/l1_hs'), 'DỪNG: L1 (adapter) chưa đủ 8/8 phần — chạy lại cell này'
print('L1 sẵn sàng')
"""),
    code("""
# 5. Dựng prompt I3 (pitch trừ khuôn thanh) + KIỂM HỢP LỆ + CHẠY THỬ 8 câu
!cd /kaggle/working && python l1_build_inputs.py --parquet data/visec_hf_mirror.parquet --asr "$ASR_P" --folds "$FOLDS_P" --out i3_inputs --nproc 4 --pitch tone_residual 2>&1 | grep -E "I3:|logistic|pass2 ok|examples:|rror" | tail -12
import pandas as pd
a = pd.read_parquet(f'{IN_L1}/examples.parquet'); b = pd.read_parquet('/kaggle/working/i3_inputs/examples.parquet')
assert sorted(a.uid.unique()) == sorted(b.uid.unique()), 'DỪNG: I3 khác tập câu với L1'
pa = pd.read_csv(f'{IN_L1}/prosody.csv', dtype={'uid': str, 'donor_uid': str}, encoding='utf-8-sig').set_index('uid').sort_index()
pb = pd.read_csv('/kaggle/working/i3_inputs/prosody.csv', dtype={'uid': str, 'donor_uid': str}, encoding='utf-8-sig').set_index('uid').sort_index()
for f in ['u_int_mean_b', 'u_int_std_b', 'u_rate_b']:
    assert (pa[f] == pb[f]).all(), f'DỪNG: {f} khác L1 — I3 chỉ được đổi phần pitch'
assert (pa.donor_uid == pb.donor_uid).all(), 'DỪNG: donor của TPs khác L1'
no_pitch = float(pb.u_f0_mean.isna().mean())
print(f'pitch giữ nguyên mức như L1: mean {(pa.u_f0_mean_b == pb.u_f0_mean_b).mean():.2f}, std {(pa.u_f0_std_b == pb.u_f0_std_b).mean():.2f}'
      f' | mô tả y hệt L1: {(pa.desc == pb.desc).mean():.2f} | câu không có pitch: {100*no_pitch:.1f}%')
if no_pitch > 0.05:
    print('CẢNH BÁO: > 5% câu không có điểm pitch hợp lệ (PREREG_I3 mục kiểm hợp lệ 4) — vẫn chạy tiếp, ghi vào kết quả')
!cd /kaggle/working && rm -rf i3_smoke && CUDA_VISIBLE_DEVICES=0 python l1_dump_hidden.py --inputs i3_inputs --adapter "$ADAPTER_P" --out i3_smoke --variants adapter --conds TP,TPs,P --limit 8 --gen_check 8 2>&1 | grep -E "span check|GEN_CHECK|DONE|rror" | tail -12
g = pd.read_csv('/kaggle/working/i3_smoke/gen_check_shard0.csv'); print(g[['uid', 'gold', 'gen', 'scored']])
assert (g.gen == g.scored).sum() >= 7, 'DỪNG: nhãn chấm điểm lệch nhãn sinh chữ'
print('SMOKE OK')
"""),
    code("""
# 6. Dump I3 trên 2 GPU (adapter; TP, TPs, P), khoảng 25 phút. Chạy lại được: phần đã xong được bỏ qua
if not REUSE_I3:
    dump_2gpu('i3_inputs', 'i3_hs', '--variants adapter --conds TP,TPs,P')
n = len(glob.glob(HS_I3 + '/*/*/shard*_DONE.json'))
assert n == 6, f'DỪNG: I3 mới xong {n}/6 — chạy lại cell này'
print('I3 DUMP OK')
"""),
    code("""
# 7. Phân tích I3 trên GPU0 (mốc L1 + I3-a..e). Hỏng thì KHÔNG raise (giữ i3_hs ở output); log ở i3_results/i3_checks.log
os.makedirs('/kaggle/working/i3_results', exist_ok=True)
!cd /kaggle/working && CUDA_VISIBLE_DEVICES=0 python p0_checks.py --hs "{HS_L1}" --inputs "{IN_L1}" --hs_alt "{HS_I3}" --inputs_alt i3_inputs --alt_name I3 --alt_conds TP,TPs,P --only_alt --out i3_results 2>&1 | grep -v -i warn | tee i3_results/i3_checks.log | tail -60
I3_OK = os.path.exists('/kaggle/working/i3_results/i3_report.txt')
print('I3 OK' if I3_OK else 'I3 HỎNG — xem i3_results/i3_checks.log. i3_hs vẫn được lưu ở output để chạy lại nhanh')
"""),
    code("""
# 8. Đóng gói kết quả nhỏ
from IPython.display import Image, display
if os.path.exists('/kaggle/working/i3_results/fig_i3.png'):
    display(Image('/kaggle/working/i3_results/fig_i3.png'))
import glob, shutil  # chép bằng Python: dòng ! bị IPython thay $d/$v/$c bằng biến Python → thư mục rỗng (lỗi 05/12)
for d in sorted(glob.glob(os.path.join(HS_I3, '*', '*'))):
    v, c = os.path.basename(os.path.dirname(d)), os.path.basename(d)
    dst = os.path.join('/kaggle/working/i3_results/i3_scores', v, c); os.makedirs(dst, exist_ok=True)
    for pat in ('shard*_DONE.json', 'shard*_final.npy', 'shard*_lens.npy', 'shard*_index.csv'):
        for f in glob.glob(os.path.join(d, pat)): shutil.copy(f, dst)
print('đã chép điểm nhãn:', len(glob.glob('/kaggle/working/i3_results/i3_scores/*/*/*')), 'file')
!cd /kaggle/working && cp i3_inputs/build_report.txt i3_results/i3_build_report.txt && cp i3_inputs/prosody.csv i3_results/i3_prosody.csv && cp i3_smoke/gen_check_shard0.csv i3_results/i3_gen_check.csv && cp i3_hs_dump*.log i3_results/ 2>/dev/null; zip -qr i3_results.zip i3_results && ls -la i3_results.zip
print('ALL OK — tải /kaggle/working/i3_results.zip' if I3_OK else 'I3 HỎNG — tải i3_results.zip (có i3_checks.log) gửi Claude')
"""),
]
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT, len(cells), "cells")
