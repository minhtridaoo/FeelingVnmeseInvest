"""Đóng notebook Kaggle L3 (P3-d): mổ layer trên adapter đã train trên ViSEC, so với adapter IEMOCAP chưa train.
Chạy: python make_notebook_l3.py [TP TPinit TPvi]   -> notebooks/l3_{RUN}_visec_kaggle.ipynb

PHẢI chạy ở CÙNG tài khoản đã chạy notebook train_{RUN} (seed 42), vì cần output của notebook đó làm input
(các adapter fold*/adapter nằm trong /kaggle/working/runs/{RUN}_s42 của notebook train).
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
SRC = HERE.parent / "src"
RUNS = {
    "TP": dict(bextra="", account="2", note="SpeechCue, LoRA mới"),
    "TPinit": dict(bextra="", account="3", note="train tiếp adapter của Thực"),
    "TPvi": dict(bextra="--lang vi", account="1", note="prompt tiếng Việt"),
}


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)}


def wf(path):
    return code(f"%%writefile /kaggle/working/{path.name}\n" + path.read_text(encoding="utf-8"))


def build(run):
    R = RUNS[run]
    cells = [
        md(f"""
# L3 — Mổ layer trên adapter đã train: **{run}** ({R['note']}) so với adapter IEMOCAP chưa train

Quy tắc khoá trước: `docs/layers/PREREG_P3.md` (P3-d). Chạy ở **tài khoản Kaggle {R['account']}**, tức tài khoản đã chạy `train_{run}` (seed 42).

**Cài đặt:** GPU **T4 x2**, Internet **bật**.

**Input** (Add Input):
1. Dataset `kaggle-upload-l1` (lời, fold, adapter IEMOCAP `adapter_fold_5` dùng làm mốc chưa train).
2. **Output của notebook `train_{run}` (seed 42)**: Add Input → Your Work → Notebooks. Cần thư mục `runs/{run}_s42/fold*/adapter`.

| Bước | Nội dung | Thời gian ước lượng |
|---|---|---|
| 1–3 | Cài thư viện, tải ViSEC, tìm input, tải LLaMA | khoảng 10 phút |
| 4 | Dựng prompt giống lúc train | khoảng 5 phút |
| 5 | Dump biểu diễn trên 2 GPU: GPU0 adapter fold 0–2, GPU1 fold 3–4 + adapter chưa train | khoảng 40–60 phút |
| 6 | Probe theo layer + hiệu có CI, đóng gói `l3_{run}_results.zip` | khoảng 10–20 phút (CPU) |

Bấm thẳng **Save Version**. Cuối log phải có `ALL OK`.
"""),
        code(f"""
RUN, BEXTRA = {run!r}, {R['bextra']!r}
!pip -q install -U "peft>=0.17" bitsandbytes accelerate praat-parselmouth soundfile
import torch, os, glob, json, shutil, subprocess, time
assert torch.cuda.device_count() == 2, "DỪNG: cần Accelerator = GPU T4 x2"
"""),
        code("""
import hashlib, urllib.request
os.makedirs('/kaggle/working/data', exist_ok=True)
P = '/kaggle/working/data/visec_hf_mirror.parquet'
if not os.path.exists(P):
    urllib.request.urlretrieve('https://huggingface.co/datasets/Vinh727/HusTep_ViSEC/resolve/main/data/train-00000-of-00001.parquet', P)
assert hashlib.sha256(open(P, 'rb').read()).hexdigest() == '6300d01d81596c98a7eeeb468a713b905fc6071e953467fc3cb2a3c82f97b223', 'DỪNG: file ViSEC khác'
print('ViSEC ok')
"""),
        code("""
def one(pat):
    hits = sorted(glob.glob('/kaggle/input/**/' + pat, recursive=True))
    assert hits, f'DỪNG: không thấy {pat} trong /kaggle/input'
    return hits[0]
ASR_P, FOLDS_P = one('asr_orig.jsonl'), one('v1_folds.csv')
TMPL = sorted(glob.glob('/kaggle/input/**/tokenizer/chat_template.jinja', recursive=True), key=lambda p: ('fold_5' not in p, p))[0]
ZS = sorted([os.path.dirname(p) for p in glob.glob('/kaggle/input/**/adapter_config.json', recursive=True) if 'fold_5' in p and '/runs/' not in p])
assert ZS, 'DỪNG: không thấy adapter_fold_5 (IEMOCAP) của Thực'
ZS = ZS[0]
RD = sorted({p.split('/fold')[0] for p in glob.glob(f'/kaggle/input/**/runs/{RUN}_s42/fold*/adapter/adapter_config.json', recursive=True)})
assert RD, f'DỪNG: không thấy runs/{RUN}_s42/fold*/adapter — chưa Add Input output của notebook train_{RUN}?'
RD = RD[0]
n_ad = len(glob.glob(RD + '/fold*/adapter/adapter_config.json'))
assert n_ad == 5, f'DỪNG: chỉ có {n_ad}/5 adapter'
print('adapter đã train:', RD, '| adapter chưa train:', ZS)
from huggingface_hub import snapshot_download
snapshot_download('unsloth/llama-3-8b-Instruct', allow_patterns=['*.json', '*.safetensors', 'tokenizer*'])
"""),
        wf(SRC / "layers" / "l1_build_inputs.py"),
        wf(SRC / "layers" / "l3_trained_layers.py"),
        code("""
# 4. Dựng prompt giống lúc train (4 nhãn ViSEC + BEXTRA của run)
!cd /kaggle/working && python l1_build_inputs.py --parquet data/visec_hf_mirror.parquet --asr "$ASR_P" --folds "$FOLDS_P" --out tr_inputs --nproc 4 --labels visec4 $BEXTRA 2>&1 | grep -E "examples:|mô tả:|rror" | tail -4
import pandas as pd
EX = pd.read_parquet('/kaggle/working/tr_inputs/examples.parquet'); assert EX.uid.nunique() >= 4900
print('INPUTS OK')
"""),
        code("""
# 5. Dump biểu diễn trên 2 GPU (chạy lại được: phần đã xong bỏ qua). Hỏng KHÔNG raise
procs = []
for gpu, vs in [(0, 'f0,f1,f2'), (1, 'f3,f4,zs')]:
    cmd = (f'cd /kaggle/working && CUDA_VISIBLE_DEVICES={gpu} python l3_trained_layers.py --stage dump --inputs tr_inputs '
           f'--runs_dir "{RD}" --zs_adapter "{ZS}" --chat_template "{TMPL}" --variants {vs} --out l3 > l3_dump{gpu}.log 2>&1')
    procs.append(subprocess.Popen(cmd, shell=True)); time.sleep(90)
for p in procs: p.wait()
print(subprocess.run('grep -h -E "DONE|OK|rror" /kaggle/working/l3_dump*.log | tail -20', shell=True, capture_output=True, text=True).stdout)
N_DONE = len(glob.glob('/kaggle/working/l3/*_DONE.json')); print('đã dump', N_DONE, '/ 6')
"""),
        code("""
# 6. Probe + đóng gói (không kèm .npy)
r = subprocess.run(['python', 'l3_trained_layers.py', '--stage', 'probe', '--inputs', 'tr_inputs', '--out', 'l3'],
                   cwd='/kaggle/working', capture_output=True, text=True)
print(r.stdout[-6000:], r.stderr[-2000:])
OUT = f'/kaggle/working/l3_{RUN}_results'; os.makedirs(OUT, exist_ok=True)
for f in glob.glob('/kaggle/working/l3/*'):
    if os.path.isfile(f) and not f.endswith('.npy'):
        shutil.copy(f, OUT)
for f in glob.glob('/kaggle/working/l3_dump*.log'):
    shutil.copy(f, OUT)
shutil.make_archive(OUT, 'zip', '/kaggle/working', f'l3_{RUN}_results')
ok = os.path.exists('/kaggle/working/l3/l3_report.txt') and N_DONE == 6
print(f'ALL OK — tải /kaggle/working/l3_{RUN}_results.zip' if ok else 'CHƯA ĐỦ — tải zip + log gửi Claude')
"""),
    ]
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    out = HERE / f"l3_{run}_visec_kaggle.ipynb"
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", out)


for r in (sys.argv[1:] or RUNS):
    build(r)
