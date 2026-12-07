"""P2/S6: train LoRA (QLoRA 4-bit) trên ViSEC theo công thức SpeechCueLLM của Thực, rồi chấm trên fold test ở nhiều điều kiện.

Một lần chạy = 1 fold test (1 GPU). Fold val = fold kế tiếp (giống Thực: train 3 / val 1 / test 1). Val KHÔNG dùng để
chọn mô hình (1 epoch cố định); chỉ để báo cáo và để fit bước hiệu chỉnh nhãn (kết quả phụ).

Công thức (DONE.json + adapter_config của Thực, 28/11/2026):
  LLaMA-3-8B-Instruct (unsloth), LoRA r16 / alpha 32 / dropout 0.05 trên q,k,v,o,gate,up,down; lr 2e-4; 1 epoch;
  batch 4 x grad_accum 4 (= 16); warmup 3%; seed 42. Loss chỉ trên "<answer>{nhãn}</answer><|eot_id|>".
  Khác Thực (bắt buộc vì T4): base lượng tử nf4 (QLoRA), compute fp16, gradient checkpointing.
  Không rõ trong file của Thực -> chọn mặc định HF: lịch lr tuyến tính, weight decay 0, AdamW. (Xin notebook v3 để khớp.)

Chấm điểm: không sinh chữ; đọc điểm log của từng nhãn từ logits sau "<answer>" (cùng cách với l1_dump_hidden.py,
tự suy cách tách token từ tokenizer). --gen_check N sinh chữ thật N câu để đối chiếu.

Đầu vào : --inputs = thư mục của l1_build_inputs.py (--labels visec4), examples.parquet có các điều kiện T/TP/TPs/P.
Đầu ra  : <out>/fold{k}/ metrics.json, preds_{split}_{cond}.csv, scores_{split}_{cond}.npy, train_log.csv,
          sample_prompt.json, adapter/ (trừ khi --no_save_adapter), DONE.json (có thì bỏ qua -> chạy lại được).

Chạy (Kaggle T4, mỗi GPU 1 tiến trình):
  CUDA_VISIBLE_DEVICES=0 python sft_lora.py --inputs tr_inputs --train_cond TP --test_fold 0 --out runs/TP_s42 \
      --chat_template adapter_fold_5/tokenizer/chat_template.jinja
  Đo thời gian: thêm --max_steps 20 --limit_eval 64.
  Kiểm local không GPU: --tiny_model <model nhỏ> --max_steps 3 --limit_train 32 --limit_eval 16.
"""
import argparse
import json
import math
import os
import random
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--inputs", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--train_cond", default="TP", help="điều kiện dùng để train; nhiều điều kiện cách bằng dấu phẩy = trộn")
ap.add_argument("--eval_conds", default="", help="mặc định: T,TP,TPs nếu train có mô tả giọng, ngược lại T")
ap.add_argument("--test_fold", type=int, required=True)
ap.add_argument("--val_fold", type=int, default=-2, help="-2 = (test+1)%%5 như Thực; -1 = không val (train 4 fold)")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--base", default="unsloth/llama-3-8b-Instruct")
ap.add_argument("--chat_template", default="", help="file .jinja (lấy từ adapter_fold_5/tokenizer của Thực để khớp lúc train)")
ap.add_argument("--init_adapter", default="", help="train tiếp từ adapter có sẵn (vd IEMOCAP fold_5) thay vì LoRA mới")
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--epochs", type=float, default=1.0)
ap.add_argument("--batch", type=int, default=4)
ap.add_argument("--grad_accum", type=int, default=4)
ap.add_argument("--warmup", type=float, default=0.03)
ap.add_argument("--weight_decay", type=float, default=0.0)
ap.add_argument("--r", type=int, default=16)
ap.add_argument("--alpha", type=int, default=32)
ap.add_argument("--dropout", type=float, default=0.05)
ap.add_argument("--max_len", type=int, default=1024)
ap.add_argument("--eval_batch", type=int, default=16)
ap.add_argument("--max_steps", type=int, default=0, help=">0: dừng sau N bước tối ưu (đo thời gian / kiểm)")
ap.add_argument("--limit_train", type=int, default=0)
ap.add_argument("--limit_eval", type=int, default=0)
ap.add_argument("--no_val_eval", action="store_true")
ap.add_argument("--no_save_adapter", action="store_true")
ap.add_argument("--no_grad_ckpt", action="store_true")
ap.add_argument("--gen_check", type=int, default=0)
ap.add_argument("--log_every", type=int, default=10)
ap.add_argument("--tiny_model", default="", help="CHỈ để kiểm local: model nhỏ fp32, không lượng tử hoá")
ap.add_argument("--debug_eval_train", action="store_true", help="CHỈ để kiểm: chấm cả tập train (split 'train', gen_check lấy từ đây)")
ap.add_argument("--answer_space", action="store_true",
                help="P3 TPsp: đích '<answer> {nhãn}</answer>' -> mọi nhãn cùng nhánh token '>' (sửa lệch 'sad' = '>s')")
ap.add_argument("--eot", default="", help="token kết thúc lượt; mặc định <|eot_id|> nếu có trong vocab, không thì eos (Qwen: <|im_end|>)")
ap.add_argument("--prosody_tokens", type=int, default=0,
                help="P3 TV/TPV: số token giọng K; 9 đặc trưng z (prosody.csv) -> MLP -> K vector nhúng đặt ở dòng mô tả")
ap.add_argument("--prosody_mode", choices=["replace", "add"], default="replace",
                help="replace = vector thay dòng mô tả chữ (TV); add = giữ mô tả chữ + thêm vector (TPV)")
ap.add_argument("--proj_lr", type=float, default=1e-3, help="lr của bộ chiếu vector giọng (học từ đầu)")
ap.add_argument("--debug_train_head", action="store_true", help="CHỈ để kiểm local: train thêm lm_head (model tí hon chỉ-LoRA không học nổi)")
args = ap.parse_args()

K = args.test_fold
VAL = (K + 1) % 5 if args.val_fold == -2 else args.val_fold
OUT = Path(args.out) / f"fold{K}"
OUT.mkdir(parents=True, exist_ok=True)
if (OUT / "DONE.json").exists():
    print(f"fold{K} đã xong ({OUT / 'DONE.json'}), bỏ qua")
    raise SystemExit(0)
LOG = open(OUT / "log.txt", "a", encoding="utf-8")
dev = "cuda" if torch.cuda.is_available() else "cpu"
EOT = "<|eot_id|>"
T_START = time.time()


def log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.write(s + "\n")
    LOG.flush()


def hf_token():
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:
        return os.environ.get("HF_TOKEN")


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


seed_all(args.seed)

# ------------------------------------------------------------------ dữ liệu
EX = pd.read_parquet(Path(args.inputs) / "examples.parquet")
lab_kind = EX["labels"].iat[0] if "labels" in EX.columns else "iemocap5"
LABELS = ["happy", "sad", "neutral", "angry"] if lab_kind == "visec4" else ["happy", "sad", "neutral", "angry", "excited"]
if lab_kind != "visec4":
    log("CẢNH BÁO: examples dựng với nhãn iemocap5 (prompt liệt kê 'excited'). Để train trên ViSEC hãy build với --labels visec4")
assert set(EX.gold.unique()) <= set(LABELS), f"nhãn vàng ngoài danh sách: {set(EX.gold.unique()) - set(LABELS)}"
TRAIN_CONDS = args.train_cond.split(",")
has_voice = any(c != "T" for c in TRAIN_CONDS)
EVAL_CONDS = args.eval_conds.split(",") if args.eval_conds else (["T", "TP", "TPs"] if has_voice else ["T"])
for c in TRAIN_CONDS + EVAL_CONDS:
    assert c in set(EX.cond), f"không có điều kiện {c} trong examples ({sorted(EX.cond.unique())})"
assert K in set(EX.fold) and (VAL == -1 or VAL in set(EX.fold)) and VAL != K
tr_folds = sorted(set(EX.fold) - {K, VAL})
TR = EX[EX.cond.isin(TRAIN_CONDS) & EX.fold.isin(tr_folds)].reset_index(drop=True)
if args.limit_train:
    TR = TR.sample(n=min(args.limit_train, len(TR)), random_state=args.seed).reset_index(drop=True)
log(f"test fold {K} | val fold {VAL} | train folds {tr_folds} | train conds {TRAIN_CONDS} | eval conds {EVAL_CONDS}")
log(f"train rows {len(TR)} | nhãn {TR.gold.value_counts().to_dict()} | labels={LABELS}")

# ------------------------------------------------------------------ tokenizer
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained(args.tiny_model or args.base, token=hf_token())
if args.chat_template:
    tok.chat_template = Path(args.chat_template).read_text(encoding="utf-8")
elif args.init_adapter and (Path(args.init_adapter) / "tokenizer" / "chat_template.jinja").exists():
    tok.chat_template = (Path(args.init_adapter) / "tokenizer" / "chat_template.jinja").read_text(encoding="utf-8")
_V = tok.get_vocab()
EOT = args.eot or ("<|eot_id|>" if "<|eot_id|>" in _V else tok.eos_token)
tok.pad_token = "<|end_of_text|>" if "<|end_of_text|>" in _V else (tok.pad_token or tok.eos_token)
assert EOT in _V, f"không có token kết thúc {EOT!r}"
ANS = (lambda l: f"<answer> {l}</answer>") if args.answer_space else (lambda l: f"<answer>{l}</answer>")


def ids_of(s):
    return list(tok(s, add_special_tokens=False)["input_ids"])


def p_ids_of(prompt):
    x = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=True)
    return list(x["input_ids"]) if hasattr(x, "keys") else list(x)


A_PREFIX = ids_of("<answer>")
lab_ids = {l: ids_of(ANS(l) + EOT) for l in LABELS}
gt, pre = A_PREFIX[-1], A_PREFIX[:-1]
SCORE = {}
for l, ids in lab_ids.items():
    assert ids[:len(pre)] == pre, f"nhãn {l}: tiền tố khác giả định {tok.convert_ids_to_tokens(ids)}"
    SCORE[l] = ("A", ids[len(pre) + 1]) if ids[len(pre)] == gt else ("B", ids[len(pre)])
    log(f"label {l}: {tok.convert_ids_to_tokens(ids)} -> {SCORE[l][0]} {tok.convert_ids_to_tokens([SCORE[l][1]])}")
a_t = [v[1] for v in SCORE.values() if v[0] == "A"]
b_t = [v[1] for v in SCORE.values() if v[0] == "B"]
assert len(set(a_t)) == len(a_t) and len(set(b_t)) == len(b_t) and gt not in b_t, "token nhãn bị trùng"
IDX_A = torch.tensor([SCORE[l][1] if SCORE[l][0] == "A" else 0 for l in LABELS])
IDX_B = torch.tensor([SCORE[l][1] for l in LABELS])
IS_A = torch.tensor([SCORE[l][0] == "A" for l in LABELS])
IS_A_NP = IS_A.numpy()


def greedy_pred(s):
    """Nhãn mà sinh chữ greedy sẽ ra (06/12: chấm điểm khớp sinh chữ chỉ 88%, vì 'sad' đi token '>s' khác nhánh '>').
    Bước 1 greedy: chọn giữa '>' (mọi nhãn kiểu A) và token riêng của nhãn kiểu B. p('>') ~ 1 - tổng p(B) khi khối xác
    suất dồn vào nhãn (kiểm 06/12: tổng 4 nhãn >= 0,97). Bước 2: argmax trong các nhãn kiểu A."""
    p = np.exp(s)
    pB = np.where(IS_A_NP, 0.0, p)
    p_gt = 1.0 - pB.sum(1)
    a_best = np.where(IS_A_NP, s, -np.inf).argmax(1)
    return np.array(LABELS)[np.where(pB.max(1) > p_gt, pB.argmax(1), a_best)]


def label_scores(lp_ans, lp_gt):
    a = lp_ans[..., gt:gt + 1] + lp_gt[..., IDX_A.to(lp_gt.device)]
    b = lp_ans[..., IDX_B.to(lp_ans.device)]
    return torch.where(IS_A.to(a.device), a, b)


# ---------------- P3: vector giọng (TV / TPV)
PH = "<|reserved_special_token_10|>"
VFEATS = ["u_f0_mean", "u_f0_std", "u_int_mean", "u_int_std", "u_rate", "u_f0_range", "u_f0_end", "u_voiced", "u_hnr"]
VEC, DONOR = {}, {}
if args.prosody_tokens:
    assert PH in _V, f"tokenizer không có {PH} (chỉ hỗ trợ LLaMA-3)"
    PH_ID = tok.convert_tokens_to_ids(PH)
    PR = pd.read_csv(Path(args.inputs) / "prosody.csv", dtype={"uid": str, "donor_uid": str}, encoding="utf-8-sig")
    miss = [f + "_z" for f in VFEATS if f + "_z" not in PR.columns]
    assert not miss, f"prosody.csv thiếu {miss}: dựng lại bằng builder mới (9 đặc trưng)"
    Z = np.nan_to_num(PR[[f + "_z" for f in VFEATS]].values.astype(np.float32))
    VEC = dict(zip(PR.uid, Z))
    DONOR = dict(zip(PR.uid, PR.donor_uid))
    log(f"vector giọng: K={args.prosody_tokens}, mode={args.prosody_mode}, {len(VFEATS)} đặc trưng z, {len(VEC)} câu")


def prep(row):
    """p_ids (đã qua khuôn chat) + vector giọng (hoặc None). Vector: TP = của chính câu; TPs = của câu cho mô tả (donor)."""
    if not args.prosody_tokens or not row.has_desc:
        return p_ids_of(row.prompt), None
    ph = PH * args.prosody_tokens
    d = row.prompt[row.desc_c0:row.desc_c1]
    new_desc = ph if args.prosody_mode == "replace" else d + " " + ph
    prompt = row.prompt[:row.desc_c0] + new_desc + row.prompt[row.desc_c1:]
    ids = p_ids_of(prompt)
    assert sum(i == PH_ID for i in ids) == args.prosody_tokens, "số token giọng sai"
    src = DONOR[row.uid] if row.cond == "TPs" else row.uid
    return ids, VEC[src]


def encode_train(row):
    p, vec = prep(row)
    t = lab_ids[row.gold]
    ids = p + t
    assert len(ids) <= args.max_len, f"prompt dài {len(ids)} > --max_len {args.max_len} ({row.uid})"
    return ids, [-100] * len(p) + t, vec


train_items = [encode_train(r) for r in TR.itertuples()]
lens = np.array([len(x[0]) for x in train_items])
log(f"độ dài token train: median {np.median(lens):.0f}, max {lens.max()}, tổng {lens.sum()}")
json.dump({"train_cond": TRAIN_CONDS, "prompt": TR.prompt.iat[0], "prosody_tokens": args.prosody_tokens,
           "rendered": tok.decode(train_items[0][0]), "target": tok.decode([t for t in train_items[0][1] if t != -100])},
          open(OUT / "sample_prompt.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

# ------------------------------------------------------------------ mô hình
import transformers
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training

dkey = "dtype" if int(transformers.__version__.split(".")[0]) >= 5 else "torch_dtype"
if args.tiny_model:
    base = AutoModelForCausalLM.from_pretrained(args.tiny_model, **{dkey: torch.float32})
    if not args.no_grad_ckpt:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base.enable_input_require_grads()
else:
    from transformers import BitsAndBytesConfig
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    base = AutoModelForCausalLM.from_pretrained(args.base, quantization_config=bnb, device_map={"": 0},
                                                token=hf_token(), **{dkey: torch.float16})
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=not args.no_grad_ckpt,
                                           gradient_checkpointing_kwargs={"use_reentrant": False})
base.config.use_cache = False
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
if args.init_adapter:
    import dataclasses
    import shutil
    src = Path(args.init_adapter)
    cfg = json.load(open(src / "adapter_config.json"))
    known = {f.name for f in dataclasses.fields(LoraConfig)}
    extra = [k for k in cfg if k not in known and k != "peft_type"]
    if extra:  # adapter lưu bằng peft mới hơn -> bỏ khoá lạ
        dst = OUT / "_init_adapter"
        dst.mkdir(exist_ok=True)
        for f in src.iterdir():
            if f.is_file() and f.name != "adapter_config.json":
                shutil.copy(f, dst / f.name)
        json.dump({k: v for k, v in cfg.items() if k not in extra}, open(dst / "adapter_config.json", "w"), indent=1)
        src = dst
    model = PeftModel.from_pretrained(base, str(src), is_trainable=True)
    # P2C (TPinit): adapter IEMOCAP của Thực có thể lưu ở fp16/bf16 -> nâng tham số train lên fp32 (train fp16 + GradScaler)
    for p_ in model.parameters():
        if p_.requires_grad and p_.dtype != torch.float32:
            p_.data = p_.data.float()
    INIT_CFG = {k: cfg.get(k) for k in ("r", "lora_alpha", "lora_dropout", "target_modules", "base_model_name_or_path")}
    log(f"train TIẾP từ adapter {args.init_adapter}: {INIT_CFG}")
    if src.name == "_init_adapter":
        shutil.rmtree(src, ignore_errors=True)  # đã nạp vào bộ nhớ; không để bản sao 160 MB trong output mỗi fold
else:
    model = get_peft_model(base, LoraConfig(r=args.r, lora_alpha=args.alpha, lora_dropout=args.dropout,
                                            target_modules=TARGETS, bias="none", task_type="CAUSAL_LM",
                                            modules_to_save=["lm_head"] if args.debug_train_head else None))
PROJ = None
if args.prosody_tokens:
    from torch import nn

    class ProsodyProjector(nn.Module):
        """9 đặc trưng z -> K vector nhúng; chuẩn hoá RMS về cỡ nhúng thật của LLM (scale học được, khởi tạo = RMS nhúng)."""

        def __init__(self, d_in, k, h, rms):
            super().__init__()
            self.k, self.h = k, h
            self.net = nn.Sequential(nn.Linear(d_in, 256), nn.GELU(), nn.Linear(256, k * h))
            nn.init.normal_(self.net[2].weight, std=0.02)
            nn.init.zeros_(self.net[2].bias)
            self.scale = nn.Parameter(torch.tensor(float(rms)))

        def forward(self, v):
            x = self.net(v).view(-1, self.k, self.h)
            return x / (x.pow(2).mean(-1, keepdim=True).sqrt() + 1e-6) * self.scale

    W_emb = model.get_input_embeddings().weight
    rms = W_emb.float().pow(2).mean(-1).sqrt().mean().item()
    PROJ = ProsodyProjector(len(VFEATS), args.prosody_tokens, W_emb.shape[1], rms).to(dev).float()
    log(f"bộ chiếu giọng: {sum(p_.numel() for p_ in PROJ.parameters())/1e6:.2f}M tham số, RMS nhúng {rms:.4f}")
trainable = [p for p in model.parameters() if p.requires_grad]
n_tr = sum(p.numel() for p in trainable)
log(f"model {args.tiny_model or args.base} | LoRA trainable {n_tr/1e6:.2f}M | dtype {trainable[0].dtype} | device {dev}")
assert n_tr > 0 and all(p.dtype == torch.float32 for p in trainable), "tham số LoRA phải fp32 để train fp16 ổn định"

# ------------------------------------------------------------------ train
use_amp = dev == "cuda"
opt = torch.optim.AdamW([{"params": trainable, "lr": args.lr}]
                        + ([{"params": list(PROJ.parameters()), "lr": args.proj_lr}] if PROJ is not None else []),
                        weight_decay=args.weight_decay)
ALL_TRAIN = trainable + (list(PROJ.parameters()) if PROJ is not None else [])
scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
n_micro = math.ceil(len(train_items) / args.batch)
total = math.ceil(n_micro * args.epochs / args.grad_accum)
if args.max_steps:
    total = min(total, args.max_steps)
warm = max(1, math.ceil(args.warmup * total))
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (total - s) / max(1, total - warm)))
log(f"bước tối ưu {total} (micro-batch {n_micro}/epoch, epochs {args.epochs}) | warmup {warm} | batch hiệu dụng {args.batch * args.grad_accum}")


def collate(items):
    T = max(len(x[0]) for x in items)
    ids = torch.full((len(items), T), tok.pad_token_id, dtype=torch.long)
    lab = torch.full((len(items), T), -100, dtype=torch.long)
    att = torch.zeros((len(items), T), dtype=torch.long)
    for j, (x, y, _) in enumerate(items):  # pad phải khi train
        ids[j, :len(x)] = torch.tensor(x)
        lab[j, :len(y)] = torch.tensor(y)
        att[j, :len(x)] = 1
    vecs = [x[2] for x in items]
    return ids.to(dev), att.to(dev), lab.to(dev), vecs


def embed(ids, vecs):
    """input_ids -> inputs_embeds; ô token giữ chỗ (PH) được thay bằng vector giọng đã chiếu. None nếu không dùng vector."""
    if PROJ is None or all(v is None for v in vecs):
        return None
    emb = model.get_input_embeddings()(ids)
    has = [j for j, v in enumerate(vecs) if v is not None]
    place = PROJ(torch.tensor(np.stack([vecs[j] for j in has]), device=ids.device)).to(emb.dtype)
    mask = torch.zeros_like(ids, dtype=torch.bool)
    mask[has] = ids[has] == PH_ID
    emb = emb.clone()
    emb[mask] = place.reshape(-1, place.shape[-1])
    return emb


def fwd(ids, att, vecs, **kw):
    e = embed(ids, vecs)
    if e is None:
        return model(input_ids=ids, attention_mask=att, **kw)
    return model(inputs_embeds=e, attention_mask=att, **kw)


def micro_batches():
    rng = random.Random(args.seed)
    ep = 0
    while True:
        order = list(range(len(train_items)))
        rng.shuffle(order)
        for i in range(0, len(order), args.batch):
            yield ep, [train_items[j] for j in order[i:i + args.batch]]
        ep += 1


model.train()
gen = micro_batches()
hist, t0, run_loss, run_n = [], time.time(), 0.0, 0
for step in range(total):
    for _ in range(args.grad_accum):
        ep, B = next(gen)
        ids, att, lab, vecs = collate(B)
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            loss = fwd(ids, att, vecs, labels=lab).loss
        assert torch.isfinite(loss), f"loss không hữu hạn ở bước {step}"
        scaler.scale(loss / args.grad_accum).backward()
        run_loss += loss.item()
        run_n += 1
    scaler.unscale_(opt)
    gn = torch.nn.utils.clip_grad_norm_(ALL_TRAIN, 1.0).item()
    scaler.step(opt)
    scaler.update()
    opt.zero_grad(set_to_none=True)
    sched.step()
    if (step + 1) % args.log_every == 0 or step == 0 or step + 1 == total:
        el = time.time() - t0
        rec = dict(step=step + 1, epoch=ep, loss=run_loss / run_n, lr=sched.get_last_lr()[0], grad_norm=gn,
                   sec_per_step=el / (step + 1), eta_min=(total - step - 1) * el / (step + 1) / 60,
                   gpu_gib=(torch.cuda.max_memory_allocated() / 2**30 if dev == "cuda" else 0.0))
        hist.append(rec)
        log("train " + " | ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in rec.items()))
        run_loss, run_n = 0.0, 0
train_sec = time.time() - t0
pd.DataFrame(hist).to_csv(OUT / "train_log.csv", index=False)
log(f"train xong {total} bước trong {train_sec/60:.1f} phút ({train_sec/max(total,1):.2f} s/bước)")
if not args.no_save_adapter:
    model.save_pretrained(OUT / "adapter")
    if PROJ is not None:
        torch.save(PROJ.state_dict(), OUT / "adapter" / "prosody_projector.pt")
    tok.save_pretrained(OUT / "adapter" / "tokenizer")

# ------------------------------------------------------------------ chấm điểm
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

model.eval()
if PROJ is not None:
    PROJ.eval()


def score_rows(sub):
    items = []
    for i, r in enumerate(sub.itertuples()):
        p_, v_ = prep(r)
        items.append((i, p_ + A_PREFIX, v_))
    items.sort(key=lambda x: len(x[1]))
    out = np.zeros((len(sub), len(LABELS)), np.float32)
    with torch.inference_mode():
        for i in range(0, len(items), args.eval_batch):
            B = items[i:i + args.eval_batch]
            T = max(len(x[1]) for x in B)
            ids = torch.full((len(B), T), tok.pad_token_id, dtype=torch.long)
            att = torch.zeros((len(B), T), dtype=torch.long)
            for j, (_, s, _) in enumerate(B):  # pad trái khi chấm: vị trí cuối thẳng hàng
                ids[j, T - len(s):] = torch.tensor(s)
                att[j, T - len(s):] = 1
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                lg = fwd(ids.to(dev), att.to(dev), [x[2] for x in B]).logits[:, [T - 2, T - 1]]
            lp = torch.log_softmax(lg.float(), -1)
            out[[x[0] for x in B]] = label_scores(lp[:, 0], lp[:, 1]).cpu().numpy()
    return out


def metrics(gold, pred):
    return dict(n=int(len(gold)), wf1=100 * f1_score(gold, pred, labels=LABELS, average="weighted", zero_division=0),
                mf1=100 * f1_score(gold, pred, labels=LABELS, average="macro", zero_division=0),
                acc=100 * accuracy_score(gold, pred),
                f1_per_class=dict(zip(LABELS, (100 * f1_score(gold, pred, labels=LABELS, average=None, zero_division=0)).round(2).tolist())),
                confusion=confusion_matrix(gold, pred, labels=LABELS).tolist(),
                pred_dist=pd.Series(pred).value_counts().to_dict())


splits = [("test", K)] + ([] if (VAL == -1 or args.no_val_eval) else [("val", VAL)])
if args.debug_eval_train:
    splits.append(("train", None))
SC, RES = {}, {}
t1 = time.time()
for sp, f in splits:
    for c in EVAL_CONDS:
        sub = (EX[(EX.cond == c) & (EX.fold == f)] if f is not None else TR[TR.cond == c]).sort_values("uid").reset_index(drop=True)
        if args.limit_eval:
            sub = sub.head(args.limit_eval)
        s = score_rows(sub)
        pred = np.array(LABELS)[s.argmax(1)]
        SC[(sp, c)] = (sub, s)
        RES[f"{sp}/{c}"] = metrics(sub.gold.values, pred)
        pred_g = greedy_pred(s)
        RES[f"{sp}/{c}/greedy"] = metrics(sub.gold.values, pred_g)
        np.save(OUT / f"scores_{sp}_{c}.npy", s)
        pd.DataFrame({"uid": sub.uid, "speaker_id": sub.speaker_id, "group": sub.group, "gold": sub.gold, "pred": pred, "pred_greedy": pred_g,
                      **{f"s_{l}": s[:, i] for i, l in enumerate(LABELS)}}).to_csv(
            OUT / f"preds_{sp}_{c}.csv", index=False, encoding="utf-8-sig")
        m = RES[f"{sp}/{c}"]
        log(f"EVAL {sp}/{c}: n={m['n']} WF1 {m['wf1']:.2f} | macro-F1 {m['mf1']:.2f} | acc {m['acc']:.2f} | pred {m['pred_dist']}"
            f" || greedy macro-F1 {RES[f'{sp}/{c}/greedy']['mf1']:.2f}")
# phụ: hiệu chỉnh nhãn (logistic đa lớp trên điểm nhãn), fit ở val cùng điều kiện, áp lên test
if ("val", EVAL_CONDS[0]) in SC:
    from sklearn.linear_model import LogisticRegression
    for c in EVAL_CONDS:
        (vs, vx), (ts, tx) = SC[("val", c)], SC[("test", c)]
        if vs.gold.nunique() == len(LABELS):
            cal = LogisticRegression(max_iter=2000).fit(vx, vs.gold.values)
            RES[f"test/{c}/calibrated"] = metrics(ts.gold.values, cal.predict(tx))
            log(f"EVAL test/{c} hiệu chỉnh trên val: macro-F1 {RES[f'test/{c}/calibrated']['mf1']:.2f}")
eval_sec = time.time() - t1

# ------------------------------------------------------------------ đối chiếu với sinh chữ thật
gen_info = None
if args.gen_check:
    sub, s = SC[("train" if args.debug_eval_train else "test", EVAL_CONDS[-1] if has_voice else "T")]
    agree, agree_g, rows = 0, 0, []
    for j, r in enumerate(sub.head(args.gen_check).itertuples()):
        p, v_ = prep(r)
        x = torch.tensor([p], device=dev)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            e_ = embed(x, [v_])
            if e_ is None:
                g = model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=10, do_sample=False,
                                   pad_token_id=tok.pad_token_id)
                g = g[:, len(p):]
            else:  # chỉ đưa inputs_embeds thì generate trả về phần sinh mới
                g = model.generate(inputs_embeds=e_, attention_mask=torch.ones_like(x), max_new_tokens=10, do_sample=False,
                                   pad_token_id=tok.pad_token_id)
        txt = tok.decode(g[0], skip_special_tokens=False)
        mm = re.search(r"<answer>\s*([A-Za-z]+)\s*</answer>", txt)
        gl = mm.group(1).lower() if mm else "MALFORMED"
        sc = LABELS[int(s[j].argmax())]
        gr = greedy_pred(s[j:j + 1])[0]
        agree += gl == sc
        agree_g += gl == gr
        rows.append(dict(uid=r.uid, gold=r.gold, gen=gl, scored=sc, greedy=gr, raw=txt))
    pd.DataFrame(rows).to_csv(OUT / "gen_check.csv", index=False, encoding="utf-8-sig")
    gen_info = dict(agree=agree, agree_greedy=agree_g, n=len(rows))
    log(f"GEN_CHECK chấm điểm khớp {agree}/{len(rows)} | greedy dựng lại khớp {agree_g}/{len(rows)}")

info = dict(test_fold=K, val_fold=VAL, train_folds=tr_folds, train_cond=TRAIN_CONDS, eval_conds=EVAL_CONDS,
            labels=LABELS, seed=args.seed, n_train=len(TR), steps=total, train_min=round(train_sec / 60, 2),
            eval_min=round(eval_sec / 60, 2), total_min=round((time.time() - T_START) / 60, 2),
            sec_per_step=round(train_sec / max(total, 1), 3), smoke=bool(args.max_steps or args.limit_train or args.limit_eval),
            hparams={k: getattr(args, k) for k in ("lr", "epochs", "batch", "grad_accum", "warmup", "weight_decay", "r",
                                                    "alpha", "dropout", "init_adapter", "base", "tiny_model", "debug_train_head",
                                                    "answer_space", "prosody_tokens", "prosody_mode", "proj_lr")},
            eot=EOT,
            score_map={l: [SCORE[l][0], tok.convert_ids_to_tokens([SCORE[l][1]])[0]] for l in LABELS},
            init_adapter_cfg=(INIT_CFG if args.init_adapter else None),
            gen_check=gen_info, gpu_gib=(torch.cuda.max_memory_allocated() / 2**30 if dev == "cuda" else 0.0),
            versions=dict(torch=torch.__version__, transformers=transformers.__version__))
json.dump(dict(info=info, results=RES), open(OUT / "metrics.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
json.dump(info, open(OUT / "DONE.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
log(f"DONE fold{K}: {info['total_min']} phút")
