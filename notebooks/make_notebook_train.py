"""Đóng 3 notebook Kaggle train LoRA trên ViSEC (P2/S6), mỗi tài khoản Kaggle chạy 1 cái:
  train_T_visec_kaggle.ipynb     Text-SFT (R1)              -> tài khoản 1
  train_TP_visec_kaggle.ipynb    SpeechCue (R2)             -> tài khoản 2
  train_TPI3_visec_kaggle.ipynb  SpeechCue đã trừ thanh (I3) -> tài khoản 3
  train_TPvi_visec_kaggle.ipynb  SpeechCue, prompt + mô tả tiếng Việt (P2B)  -> tài khoản 1
  train_TPI2_visec_kaggle.ipynb  SpeechCue + mô tả mịn 9 đặc trưng (P2B)     -> tài khoản 2
  train_TPinit_visec_kaggle.ipynb   "LoRA ít": train TIẾP adapter IEMOCAP fold_5 của Thực trên ViSEC (P2C)
  train_TPI3ctc_visec_kaggle.ipynb  I3 trên mốc âm tiết CTC (P2B-f; CHỈ khi PREREG_ALIGN đạt; input = output notebook align)
Chạy: python make_notebook_train.py [--seed 7] [T TP TPI3 TPvi TPI2]   (mặc định seed 42, cả 5 run; seed khác 42 -> tên file có _s{seed})

Quy tắc khoá trước: docs/layers/PREREG_P2.md. Mỗi notebook: 5 fold V1, GPU0 chạy fold 0,2,4 và GPU1 chạy fold 1,3 (tuần tự trên
mỗi GPU). Có canh giờ: không bắt đầu fold mới nếu có thể vượt 11 giờ. Fold nào chưa xong thì chạy lại version sau: thêm output
version trước làm input, các fold đã xong (DONE.json) được chép sang và bỏ qua.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
SRC = HERE.parent / "src"

RUNS = {
    "T": dict(title="Text-SFT (R1): chỉ lời", train_cond="T", eval_conds="T", pitch="raw", account="1"),
    "TP": dict(title="SpeechCue (R2): lời + mô tả giọng 5 mức", train_cond="TP", eval_conds="T,TP,TPs", pitch="raw", account="2"),
    "TPI3": dict(title="SpeechCue đã trừ thanh (I3): pitch sau khi trừ khuôn thanh điệu", train_cond="TP",
                 eval_conds="T,TP,TPs", pitch="tone_residual", account="3"),
    "TPvi": dict(title="SpeechCue, prompt + mô tả giọng tiếng Việt (P2B-a)", train_cond="TP", eval_conds="T,TP,TPs", pitch="raw",
                 account="1", bextra="--lang vi", prereg="PREREG_P2B"),
    "TPI2": dict(title="SpeechCue + mô tả mịn: 9 đặc trưng (P2B-c)", train_cond="TP", eval_conds="T,TP,TPs", pitch="raw",
                 account="2", bextra="--desc rich", prereg="PREREG_P2B"),
    "TPinit": dict(title="LoRA ít: train tiếp adapter SpeechCueLLM (IEMOCAP fold_5) của Thực trên ViSEC (P2C)", train_cond="TP",
                   eval_conds="T,TP,TPs", pitch="raw", account="3", init=True, prereg="PREREG_P2C"),
    # ---- P3 (PREREG_P3, 07/12/2026)
    "TPviinit": dict(title="P3-a: prompt tiếng Việt + train tiếp adapter của Thực", train_cond="TP", eval_conds="T,TP,TPs",
                     pitch="raw", account="1", bextra="--lang vi", init=True, prereg="PREREG_P3"),
    "TV": dict(title="P3-b: vector giọng vào thẳng LLM (4 token, THAY dòng mô tả chữ)", train_cond="TP", eval_conds="T,TP,TPs",
               pitch="raw", account="2", sftx="--prosody_tokens 4 --prosody_mode replace", prereg="PREREG_P3"),
    "TPV": dict(title="P3-c: mô tả chữ + vector giọng (4 token)", train_cond="TP", eval_conds="T,TP,TPs",
                pitch="raw", account="3", sftx="--prosody_tokens 4 --prosody_mode add", prereg="PREREG_P3"),
    "TPsp": dict(title="P3-e: nhãn có dấu cách (sửa lệch 'sad' do tách token)", train_cond="TP", eval_conds="T,TP,TPs",
                 pitch="raw", account="2", sftx="--answer_space", prereg="PREREG_P3"),
    "TPqwen": dict(title="P3-f: mô hình nền Qwen2.5-7B-Instruct (mạnh tiếng Việt hơn)", train_cond="TP", eval_conds="T,TP,TPs",
                   pitch="raw", account="3", base="Qwen/Qwen2.5-7B-Instruct", own_tmpl=True, prereg="PREREG_P3"),
    "TPI3ctc": dict(title="SpeechCue đã trừ thanh, mốc âm tiết CTC (P2B-f, chỉ chạy khi ALIGN đạt)", train_cond="TP",
                    eval_conds="T,TP,TPs", pitch="tone_residual", account="3", bextra="--syl_align AUTO", prereg="PREREG_ALIGN"),
}


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": s.strip("\n").splitlines(True)}


def wf(path):
    return code(f"%%writefile /kaggle/working/{path.name}\n" + path.read_text(encoding="utf-8"))


def build(run, seed):
    R = RUNS[run]
    cells = [
        md(f"""
# P2 — Train LoRA trên ViSEC: **{run}**, seed {seed} — {R['title']} (Kaggle GPU T4 x2)

Quy tắc quyết định khoá trước: `docs/layers/{R.get('prereg', 'PREREG_P2')}.md`. Dự kiến chạy ở **tài khoản Kaggle {R['account']}**.

**Cài đặt:**
- Accelerator: **GPU T4 x2**
- Internet: **bật**

**Input** (Add Input):
1. Dataset `visec-l1-inputs` (cái đã dùng cho L1/P0): `asr_orig.jsonl`, `v1_folds.csv`, `adapter_fold_5/`. Chỉ lấy `chat_template` của Thực, **không** train tiếp adapter IEMOCAP.
2. *(Chỉ khi chạy tiếp)* output của version trước của chính notebook này. Fold nào đã xong thì được bỏ qua.

**Các bước:**

| Bước | Nội dung | Thời gian ước lượng |
|---|---|---|
| 1–3 | Cài thư viện, tải ViSEC, tìm input, tải trước LLaMA | khoảng 10 phút |
| 4 | Dựng prompt (`--labels visec4`, pitch={R['pitch']}) + kiểm hợp lệ | khoảng 5–10 phút |
| 5 | **Chạy thử**: 3 bước train + chấm 16 câu trên GPU0 | khoảng 5–10 phút |
| 6 | Train + chấm 5 fold: GPU0 chạy fold 0, 2, 4; GPU1 chạy fold 1, 3 | **đo 06/12 (seed 42):** 11–14 s/bước; mỗi fold train 25–50 phút + chấm 4–30 phút; cả notebook khoảng 2,5–3 giờ |
| 7 | Gộp 5 fold (bảng + hiệu ghép cặp) và đóng gói `p2_{run}_s{seed}_results.zip` | dưới 5 phút |

- **Bấm thẳng Save Version → Save & Run All được.** Cell 1–5 tự `DỪNG` nếu sai.
- Cell 6 **canh giờ**: không bắt đầu fold mới nếu có thể vượt khoảng 11 giờ. Fold chưa xong thì chạy version sau, với input là output của version này.
- Cell 6 và 7 hỏng cũng **không** làm version ERROR, để các fold đã xong và adapter vẫn được lưu ở output.
- Cuối log phải có `ALL OK` (đủ 5 fold) hoặc `CHƯA ĐỦ FOLD`. Tải `p2_{run}_s{seed}_results.zip` gửi Claude.
"""),
        code("""
# 0. Cấu hình (không sửa nếu không có lý do; mọi thay đổi phải ghi vào WORKLOG)
RUN = %r
TRAIN_COND, EVAL_CONDS, PITCH = %r, %r, %r
BEXTRA = %r   # tham số builder thêm: '--lang vi' (TPvi), '--desc rich' (TPI2)
INIT = %r     # True = train tiếp adapter của Thực (TPinit, P2C); False = LoRA mới
SFTX = %r     # tham số sft_lora thêm (P3: vector giọng, nhãn có dấu cách)
BASE = %r     # mô hình nền
OWN_TMPL = %r # True = dùng khuôn chat của chính mô hình nền (Qwen); False = khuôn của Thực (LLaMA-3)
SEED = %d
GPU_FOLDS = {0: [0, 2, 4], 1: [1, 3]}
BUDGET_H = 11.0          # Kaggle cắt ở 12 giờ; chừa 1 giờ để gộp + đóng gói
import time; T_NB = time.time()
""" % (run, R["train_cond"], R["eval_conds"], R["pitch"], R.get("bextra", ""), R.get("init", False), R.get("sftx", ""),
       R.get("base", "unsloth/llama-3-8b-Instruct"), R.get("own_tmpl", False), seed)),
        code("""
# 1. Thư viện + kiểm GPU
!pip -q install -U "peft>=0.17" bitsandbytes accelerate praat-parselmouth soundfile
import torch, transformers, peft, os, glob, json, shutil, subprocess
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
# 3. Tìm input, chép các fold đã xong từ version trước, tải trước LLaMA-3-8B
def one(pat):
    hits = sorted(glob.glob('/kaggle/input/**/' + pat, recursive=True))
    assert hits, f'DỪNG: không thấy {pat} trong /kaggle/input'
    return hits[0]
ASR_P, FOLDS_P = one('asr_orig.jsonl'), one('v1_folds.csv')
TMPL = sorted(glob.glob('/kaggle/input/**/tokenizer/chat_template.jinja', recursive=True), key=lambda p: ('fold_5' not in p, p))
assert TMPL, 'DỪNG: không thấy chat_template.jinja (adapter_fold_5/tokenizer) của Thực'
TMPL = TMPL[0]
ADAPTER_P = sorted([os.path.dirname(p) for p in glob.glob('/kaggle/input/**/adapter_config.json', recursive=True)],
                   key=lambda p: ('fold_5' not in p, p))
INIT_ARG = ''
if INIT:
    assert ADAPTER_P and 'fold_5' in ADAPTER_P[0], 'DỪNG: không thấy adapter_fold_5 của Thực trong input'
    INIT_ARG = f'--init_adapter "{ADAPTER_P[0]}"'
    print('TRAIN TIẾP từ adapter:', ADAPTER_P[0])
RUN_DIR = f'/kaggle/working/runs/{RUN}_s{SEED}'
os.makedirs(RUN_DIR, exist_ok=True)
for d in glob.glob(f'/kaggle/input/**/runs/{RUN}_s{SEED}/fold*/DONE.json', recursive=True):
    src = os.path.dirname(d); dst = os.path.join(RUN_DIR, os.path.basename(src))
    if not os.path.exists(dst):
        shutil.copytree(src, dst); print('dùng lại', dst)
print('chat_template', TMPL, '| fold đã xong:', sorted(glob.glob(RUN_DIR + '/fold*/DONE.json')))
from huggingface_hub import snapshot_download
snapshot_download(BASE, allow_patterns=['*.json', '*.safetensors', 'tokenizer*', '*.txt', '*.model'])
TMPL_ARG = '' if OWN_TMPL else f'--chat_template "{TMPL}"'
EXTRA = f'--base {BASE} {SFTX}'
print('mô hình nền:', BASE, '| khuôn chat:', 'của mô hình' if OWN_TMPL else TMPL, '| sft thêm:', SFTX or '—')
print('base model cached')
"""),
        wf(SRC / "layers" / "l1_build_inputs.py"),
        wf(SRC / "train" / "sft_lora.py"),
        wf(SRC / "train" / "aggregate.py"),
        code("""
# 4. Dựng prompt 4 nhãn ViSEC + KIỂM HỢP LỆ
if '--syl_align AUTO' in BEXTRA:   # TPI3ctc: cần output notebook align_ctc làm input
    BEXTRA = BEXTRA.replace('AUTO', one('syllables_ctc.parquet')); print('mốc âm tiết:', BEXTRA)
!cd /kaggle/working && python l1_build_inputs.py --parquet data/visec_hf_mirror.parquet --asr "$ASR_P" --folds "$FOLDS_P" --out tr_inputs --nproc 4 --labels visec4 --pitch $PITCH $BEXTRA 2>&1 | grep -E "I3:|logistic|pass2 ok|examples:|clips used|mô tả:|rror" | tail -14
import pandas as pd
EX = pd.read_parquet('/kaggle/working/tr_inputs/examples.parquet')
assert EX.uid.nunique() >= 4900, f'DỪNG: chỉ có {EX.uid.nunique()} câu'
assert set(EX.gold) == {'happy', 'sad', 'neutral', 'angry'} and (EX.labels == 'visec4').all() and (EX.pitch == PITCH).all()
assert EX.prompt.str.contains('<happy, sad, neutral, angry>').all() and not EX.prompt.str.contains('excited').any()
print(EX[EX.cond == 'T'].groupby('fold').gold.value_counts().unstack())
if '--lang vi' in BEXTRA:
    assert (EX.lang == 'vi').all() and not EX.prompt.str.contains('Please select|Speech Descriptions').any(), 'DỪNG: prompt còn câu tiếng Anh'
if '--desc rich' in BEXTRA:
    pr = pd.read_csv('/kaggle/working/tr_inputs/prosody.csv', encoding='utf-8-sig')
    nan = pr[['u_f0_range', 'u_f0_end', 'u_voiced', 'u_hnr']].isna().mean()
    print('NaN đặc trưng I2:', nan.round(3).to_dict()); assert (nan <= 0.05).all(), 'DỪNG: đặc trưng I2 thiếu > 5%'
    assert (EX.desc_kind == 'rich').all()
print(EX[EX.cond == 'TP'].prompt.iloc[0])
print('INPUTS OK')
"""),
        code("""
# 5. CHẠY THỬ: 3 bước train + chấm 16 câu (GPU0). Lỗi ở đây = dừng trước khi tốn giờ GPU
!cd /kaggle/working && rm -rf runs_smoke && CUDA_VISIBLE_DEVICES=0 python sft_lora.py --inputs tr_inputs --out runs_smoke --train_cond $TRAIN_COND --eval_conds $EVAL_CONDS --test_fold 1 $TMPL_ARG $INIT_ARG $EXTRA --seed $SEED --max_steps 3 --limit_eval 16 --no_val_eval --no_save_adapter --gen_check 4 --log_every 1 2>&1 | grep -v -i warn | tail -25
s = json.load(open('/kaggle/working/runs_smoke/fold1/metrics.json'))
print(json.dumps(s['info'], ensure_ascii=False)[:600])
assert s['info']['sec_per_step'] > 0 and all(v['n'] == 16 for v in s['results'].values()), 'DỪNG: chạy thử hỏng'
if INIT:
    c = s['info'].get('init_adapter_cfg') or {}
    assert c.get('r') == 16 and c.get('lora_alpha') == 32, f'DỪNG: adapter Thực chưa được nạp đúng: {c}'
print(f"SMOKE OK — {s['info']['sec_per_step']:.1f} s/bước, GPU {s['info']['gpu_gib']:.1f} GiB")
"""),
        code("""
# 6. Train + chấm 5 fold trên 2 GPU (mỗi GPU tuần tự), có canh giờ. Hỏng KHÔNG raise
import threading
def worker(gpu, folds):
    last = None
    for k in folds:
        if os.path.exists(f'{RUN_DIR}/fold{k}/DONE.json'):
            print(f'[GPU{gpu}] fold{k} đã xong, bỏ qua'); continue
        used_h = (time.time() - T_NB) / 3600
        need_h = (last or 0) * 1.15 / 3600
        if used_h + need_h > BUDGET_H:
            print(f'[GPU{gpu}] DỪNG trước fold{k}: đã dùng {used_h:.1f} giờ, fold trước mất {need_h/1.15:.1f} giờ'); break
        t = time.time()
        cmd = (f'cd /kaggle/working && CUDA_VISIBLE_DEVICES={gpu} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True '
               f'python sft_lora.py --inputs tr_inputs --out runs/{RUN}_s{SEED} --train_cond {TRAIN_COND} --eval_conds {EVAL_CONDS} '
               f'--test_fold {k} {TMPL_ARG} {INIT_ARG} {EXTRA} --seed {SEED} --gen_check 16 --log_every 10 '
               f'> runs/{RUN}_s{SEED}_fold{k}.log 2>&1')
        rc = subprocess.run(cmd, shell=True).returncode
        last = time.time() - t
        print(f'[GPU{gpu}] fold{k} rc={rc} sau {last/60:.1f} phút')
ths = []
for g, fs in GPU_FOLDS.items():
    th = threading.Thread(target=worker, args=(g, fs)); th.start(); ths.append(th)
    time.sleep(120)  # lệch giờ nạp model giữa 2 tiến trình
for th in ths:
    th.join()
print(subprocess.run(f'grep -h -E "EVAL|GEN_CHECK|DONE|train xong|rror" /kaggle/working/runs/{RUN}_s{SEED}_fold*.log | tail -40',
                     shell=True, capture_output=True, text=True).stdout)
DONE_FOLDS = sorted(int(os.path.basename(os.path.dirname(p))[4:]) for p in glob.glob(RUN_DIR + '/fold*/DONE.json'))
print('fold đã xong:', DONE_FOLDS)
"""),
        code("""
# 7. Gộp + đóng gói kết quả nhỏ (adapter KHÔNG vào zip; vẫn nằm ở output /kaggle/working/runs)
C = [] if RUN == 'T' else ['--contrast', f'{RUN}_s{SEED}:TP - {RUN}_s{SEED}:T', '--contrast', f'{RUN}_s{SEED}:TP - {RUN}_s{SEED}:TPs']
args_ = ['python', 'aggregate.py', '--runs', RUN_DIR, '--out', f'/kaggle/working/p2_{RUN}_s{SEED}_results/agg'] + C + ([] if len(DONE_FOLDS) == 5 else ['--allow_partial'])
r = subprocess.run(args_, cwd='/kaggle/working', capture_output=True, text=True); print(r.stdout[-6000:], r.stderr[-2000:])
args_[args_.index('--out') + 1] += '_greedy'  # bản chính theo PREREG_P2 (06/12): như sinh chữ greedy
r = subprocess.run(args_ + ['--pred_col', 'pred_greedy'], cwd='/kaggle/working', capture_output=True, text=True); print(r.stdout[-6000:], r.stderr[-2000:])
R_OUT = f'/kaggle/working/p2_{RUN}_s{SEED}_results'
for fd in sorted(glob.glob(RUN_DIR + '/fold*')):
    dst = os.path.join(R_OUT, 'runs', f'{RUN}_s{SEED}', os.path.basename(fd)); os.makedirs(dst, exist_ok=True)
    for f in glob.glob(fd + '/*'):
        if os.path.isfile(f) and not f.endswith('.safetensors'):
            shutil.copy(f, dst)
for f in glob.glob(f'/kaggle/working/runs/{RUN}_s{SEED}_fold*.log'):
    shutil.copy(f, R_OUT)
shutil.copy('/kaggle/working/tr_inputs/build_report.txt', R_OUT + '/build_report.txt')
shutil.copy('/kaggle/working/tr_inputs/prosody.csv', R_OUT + '/prosody.csv')
shutil.make_archive(R_OUT, 'zip', '/kaggle/working', f'p2_{RUN}_s{SEED}_results')
print(f'ALL OK — tải /kaggle/working/p2_{RUN}_s{SEED}_results.zip' if len(DONE_FOLDS) == 5 else
      f'CHƯA ĐỦ FOLD ({DONE_FOLDS}) — chạy version sau, input = output version này; vẫn tải zip gửi Claude')
"""),
    ]
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    out = HERE / (f"train_{run}_visec_kaggle.ipynb" if seed == 42 else f"train_{run}_s{seed}_visec_kaggle.ipynb")
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", out, len(cells), "cells")


argv = sys.argv[1:]
SEED_ARG = 42
if "--seed" in argv:
    i = argv.index("--seed")
    SEED_ARG = int(argv[i + 1])
    argv = argv[:i] + argv[i + 2:]
for r in (argv or [k for k in RUNS if k not in ("TPI3ctc",)]):  # TPI3ctc: chỉ dựng khi gọi tên (sau khi ALIGN đạt)
    build(r, SEED_ARG)
