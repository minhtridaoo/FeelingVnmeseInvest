"""L1-dump: chạy LLaMA-3-8B (+ adapter SpeechCueLLM của Thực) trên prompt ViSEC, lưu hidden state layer đầu/giữa/cuối.

Mỗi tiến trình = 1 GPU (đặt CUDA_VISIBLE_DEVICES) + 1 shard dữ liệu. Không sinh chữ: đọc điểm nhãn trực tiếp
từ logits sau tiền tố "<answer>" (đúng chuỗi token lúc train: p_ids + tok("<answer>{nhãn}</answer><|eot_id|>")).

Token hoá nhãn của LLaMA-3:  "<answer>sad" = <, answer, >s, ad   ;  4 nhãn còn lại = <, answer, >, {happy|neutral|ang|exc}...
  => log P(sad)   ~ log p(">s" | ...<answer)
     log P(other) ~ log p(">"  | ...<answer) + log p(token đầu của nhãn | ...<answer>)
  (bỏ qua token thứ 2 'ad'/'ry'/'ited' vì gần như tất định). Một lượt forward cho đủ 5 nhãn.
  Script tự suy ra cách tách này từ tokenizer và dừng nếu khác giả định.

Lưu, cho mỗi (biến thể mô hình, điều kiện):
  last  [n, L, 4096] fp16  hidden tại token '>' cuối cùng (vị trí ra quyết định nhãn)
  text1 [n, L, 4096] fp16  trung bình token lời ở lần 1 (trong ### ###, TRƯỚC dòng mô tả). Vì LLM chỉ nhìn ngược nên
                           giá trị này giống hệt nhau ở T/TP/TPs -> chỉ lưu cho T          -- chỉ biến thể adapter
  text2 [n, L, 4096] fp16  trung bình token lời ở lần 2 (dòng "Please select ... of Speaker_0:...", SAU dòng mô tả)
                           (T, TP, TPs)                                                    -- chỉ biến thể adapter
  desc  [n, L, 4096] fp16  trung bình trên các token của dòng mô tả giọng (TP, TPs, P) -- chỉ biến thể adapter
  lens  [n, L, 5]    fp32  điểm log 5 nhãn đọc thẳng từ từng layer (logit lens)
  final [n, 5]       fp32  điểm log 5 nhãn ở đầu ra thật
  L = các layer trong --layers (0 = embedding, 32 = đầu ra block cuối).

Chạy:
  CUDA_VISIBLE_DEVICES=0 python l1_dump_hidden.py --inputs l1_inputs --adapter <thư mục fold_5> --out l1_hs --shard 0 --nshard 2
  Kiểm nhanh:  ... --limit 8 --gen_check 8 --out l1_smoke
  Kiểm local không GPU: --tiny_model <thư mục model nhỏ> (chỉ để kiểm logic, số liệu vô nghĩa)
"""
import argparse
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--inputs", required=True)
ap.add_argument("--adapter", required=True, help="thư mục có adapter_config.json + adapter_model.safetensors")
ap.add_argument("--base", default="unsloth/llama-3-8b-Instruct")
ap.add_argument("--out", required=True)
ap.add_argument("--shard", type=int, default=0)
ap.add_argument("--nshard", type=int, default=1)
ap.add_argument("--limit", type=int, default=0, help="số câu (mỗi câu có đủ 4 điều kiện)")
ap.add_argument("--variants", default="adapter,base")
ap.add_argument("--conds", default="T,TP,TPs,P")
ap.add_argument("--layers", default="0,2,4,8,12,16,20,24,28,31,32")
ap.add_argument("--max_batch", type=int, default=16)
ap.add_argument("--max_tokens", type=int, default=3200, help="trần (số câu x độ dài) mỗi batch")
ap.add_argument("--gen_check", type=int, default=0, help="sinh chữ thật cho N câu TP (adapter) để đối chiếu cách chấm điểm")
ap.add_argument("--tiny_model", default="", help="CHỈ để kiểm local: model nhỏ, không lượng tử hoá")
args = ap.parse_args()

OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
LAYERS = [int(x) for x in args.layers.split(",")]
LABELS = ["happy", "sad", "neutral", "angry", "excited"]
EOT = "<|eot_id|>"
dev = "cuda" if torch.cuda.is_available() else "cpu"
LOG = open(OUT / f"log_shard{args.shard}.txt", "a", encoding="utf-8")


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


# ------------------------------------------------------------------ dữ liệu
EX = pd.read_parquet(Path(args.inputs) / "examples.parquet")
uids = sorted(EX.uid.unique())
uids = uids[args.shard::args.nshard]
if args.limit:
    uids = uids[:args.limit]
EX = EX[EX.uid.isin(set(uids))]
CONDS = args.conds.split(",")
VARIANTS = args.variants.split(",")
log(f"shard {args.shard}/{args.nshard}: {len(uids)} clips, conds {CONDS}, variants {VARIANTS}, layers {LAYERS}, device {dev}")

# ------------------------------------------------------------------ tokenizer (khuôn chat lấy từ thư mục adapter)
from transformers import AutoTokenizer, AutoModelForCausalLM

tok_src = args.tiny_model or args.base
tok = AutoTokenizer.from_pretrained(tok_src, token=hf_token())
tmpl = None
for cand in [Path(args.adapter) / "tokenizer" / "chat_template.jinja", Path(args.adapter) / "chat_template.jinja"]:
    if cand.exists():
        tmpl = cand.read_text(encoding="utf-8")
        break
if tmpl:
    tok.chat_template = tmpl
tok.pad_token = "<|end_of_text|>"
tok.padding_side = "left"
assert tok.is_fast, "cần fast tokenizer để lấy offset ký tự"


def ids_of(s):
    return list(tok(s, add_special_tokens=False)["input_ids"])


A_PREFIX = ids_of("<answer>")
lab_ids = {l: ids_of(f"<answer>{l}</answer>" + EOT) for l in LABELS}
log("A_PREFIX", A_PREFIX, tok.convert_ids_to_tokens(A_PREFIX))
# tìm điểm rẽ nhánh: token cuối của A_PREFIX là '>' (gt); nhãn nào không đi qua '>' thì rẽ ở vị trí trước đó
gt = A_PREFIX[-1]
assert len(A_PREFIX) >= 2
pre = A_PREFIX[:-1]
SCORE = {}  # nhãn -> ("A", token đầu sau '>') hoặc ("B", token thay cho '>')
for l, ids in lab_ids.items():
    assert ids[:len(pre)] == pre, f"nhãn {l}: tiền tố khác giả định {tok.convert_ids_to_tokens(ids)}"
    nxt = ids[len(pre)]
    if nxt == gt:
        SCORE[l] = ("A", ids[len(pre) + 1])
    else:
        SCORE[l] = ("B", nxt)
    log(f"label {l}: {tok.convert_ids_to_tokens(ids)} -> {SCORE[l][0]} {tok.convert_ids_to_tokens([SCORE[l][1]])}")
a_toks = [v[1] for v in SCORE.values() if v[0] == "A"]
b_toks = [v[1] for v in SCORE.values() if v[0] == "B"]
assert len(set(a_toks)) == len(a_toks) and len(set(b_toks)) == len(b_toks) and gt not in b_toks, "token nhãn bị trùng"
IDX_A = torch.tensor([SCORE[l][1] if SCORE[l][0] == "A" else 0 for l in LABELS])
IS_A = torch.tensor([SCORE[l][0] == "A" for l in LABELS])


def label_scores(lp_ans, lp_gt):
    """lp_ans: log-softmax tại token cuối của tiền tố trước '>' ; lp_gt: tại '>' . Trả [.., 5]."""
    a = lp_ans[..., gt:gt + 1] + lp_gt[..., IDX_A.to(lp_gt.device)]
    b = lp_ans[..., torch.tensor([SCORE[l][1] for l in LABELS], device=lp_ans.device)]
    return torch.where(IS_A.to(a.device), a, b)


def encode(row):
    """p_ids đúng như lúc train (apply_chat_template), rồi nối tiền tố trả lời. Trả ids + tập vị trí token của lời/mô tả."""
    msgs = [{"role": "user", "content": row.prompt}]
    rendered = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    off = rendered.find(row.prompt.strip())
    assert off >= 0, "không tìm thấy prompt trong chuỗi đã render"
    enc = tok(rendered, add_special_tokens=False, return_offsets_mapping=True)
    p_ids = list(enc["input_ids"])
    p_chk = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True)
    p_chk = list(p_chk["input_ids"]) if hasattr(p_chk, "keys") else list(p_chk)
    assert p_ids == p_chk, "token hoá chuỗi render khác apply_chat_template(tokenize=True)"

    def span(c0, c1):
        c0, c1 = c0 + off, c1 + off
        return [i for i, (s, e) in enumerate(enc["offset_mapping"]) if e > c0 and s < c1]

    t_idx = span(row.text_c0, row.text_c1) if row.has_text else []
    t2_idx = span(row.text2_c0, row.text2_c1) if row.has_text else []
    d_idx = span(row.desc_c0, row.desc_c1) if row.has_desc else []
    return p_ids + A_PREFIX, {"text1": t_idx, "text2": t2_idx, "desc": d_idx}, len(p_ids)


# ------------------------------------------------------------------ mô hình
def clean_adapter_dir(src):
    """adapter lưu bằng peft 0.21.2 có thể chứa khoá mà bản peft trên Kaggle chưa biết -> bỏ khoá lạ (giữ bản gốc)."""
    from peft import LoraConfig
    import dataclasses
    import shutil
    src = Path(src)
    cfg = json.load(open(src / "adapter_config.json"))
    known = {f.name for f in dataclasses.fields(LoraConfig)}
    extra = [k for k in cfg if k not in known and k not in ("peft_type",)]
    if not extra:
        return str(src)
    dst = Path("/tmp/adapter_clean" if os.name != "nt" else os.environ.get("TEMP", ".") + "/adapter_clean")
    dst.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.is_file() and f.name != "adapter_config.json":
            tgt = dst / f.name
            if not tgt.exists():
                try:
                    os.symlink(f, tgt)
                except OSError:
                    shutil.copy(f, tgt)
    removed = {}
    for k in extra:
        removed[k] = cfg.pop(k)
    json.dump(cfg, open(dst / "adapter_config.json", "w"), indent=1)
    log("bỏ khoá adapter_config không hỗ trợ:", {k: v for k, v in removed.items()})
    return str(dst)


def load_model():
    from peft import PeftModel
    import transformers
    dkey = "dtype" if int(transformers.__version__.split(".")[0]) >= 5 else "torch_dtype"
    if args.tiny_model:
        base = AutoModelForCausalLM.from_pretrained(args.tiny_model, **{dkey: torch.float32})
    else:
        from transformers import BitsAndBytesConfig
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                 bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
        base = AutoModelForCausalLM.from_pretrained(args.base, quantization_config=bnb, device_map={"": 0},
                                                    token=hf_token(), **{dkey: torch.float16})
    model = PeftModel.from_pretrained(base, clean_adapter_dir(args.adapter))
    model.eval()
    n_lora = sum(p.numel() for n, p in model.named_parameters() if "lora_" in n)
    log(f"model loaded; LoRA params {n_lora/1e6:.1f}M; n_layers {base.config.num_hidden_layers}")
    assert n_lora > 0, "adapter không được nạp"
    return model, base


model, base = load_model()
NL = base.config.num_hidden_layers
assert max(LAYERS) <= NL, f"--layers vượt số layer ({NL})"
inner = base.model  # LlamaModel
NORM, HEAD = inner.norm, base.lm_head
LAST_NORMED = None  # hidden_states[-1] của HF đã qua norm chưa? kiểm ở batch đầu


def lens_scores(h_ans, h_gt, layer):
    """h_*: [B, d] hidden ở layer; trả [B,5] điểm log nhãn (logit lens: norm cuối + lm_head)."""
    hs = torch.stack([h_ans, h_gt], 1)
    if not (layer == NL and LAST_NORMED):
        hs = NORM(hs)
    lp = torch.log_softmax(HEAD(hs.to(HEAD.weight.dtype)).float(), -1)
    return label_scores(lp[:, 0], lp[:, 1])


def batches(items):
    items = sorted(items, key=lambda x: len(x[1]))
    cur = []
    for it in items:
        if cur and (len(cur) >= args.max_batch or (len(cur) + 1) * len(it[1]) > args.max_tokens):
            yield cur
            cur = []
        cur.append(it)
    if cur:
        yield cur


def run(variant, cond):
    global LAST_NORMED
    d = OUT / variant / cond
    d.mkdir(parents=True, exist_ok=True)
    done = d / f"shard{args.shard}_DONE.json"
    if done.exists():
        log(f"skip {variant}/{cond} (đã xong)")
        return
    sub = EX[EX.cond == cond].sort_values("uid").reset_index(drop=True)
    n = len(sub)
    pools = ["last"] + ([] if variant == "base" else
                        (["text1"] if cond == "T" else []) + (["text2"] if cond != "P" else [])
                        + (["desc"] if cond != "T" else []))
    mm = {p: np.lib.format.open_memmap(d / f"shard{args.shard}_{p}.npy", mode="w+", dtype=np.float16,
                                       shape=(n, len(LAYERS), base.config.hidden_size)) for p in pools}
    lens = np.zeros((n, len(LAYERS), 5), np.float32)
    final = np.zeros((n, 5), np.float32)
    meta = []
    items = []
    for i, r in enumerate(sub.itertuples()):
        ids, sp, n_p = encode(r)
        for p in pools[1:]:
            assert sp[p], f"không có token cho pool {p}: {r.uid} {cond}"
        items.append((i, ids, sp))
        if i == 0:
            log(f"  span check {variant}/{cond} uid={r.uid}: " + " | ".join(
                f"{k}=[{tok.decode([ids[q] for q in v])!r}]" for k, v in sp.items() if v)
                + f" | tail={tok.convert_ids_to_tokens(ids[-4:])}")
        meta.append(dict(row=i, uid=r.uid, n_tok=len(ids), **{f"n_{k}_tok": len(v) for k, v in sp.items()}))
    t0, seen = time.time(), 0
    with torch.inference_mode(), (model.disable_adapter() if variant == "base" else torch.no_grad()):
        for bi, B in enumerate(batches(items)):
            T = max(len(x[1]) for x in B)
            pad = tok.pad_token_id
            ids = torch.full((len(B), T), pad, dtype=torch.long)
            att = torch.zeros((len(B), T), dtype=torch.long)
            for j, (_, s, _) in enumerate(B):
                ids[j, T - len(s):] = torch.tensor(s)
                att[j, T - len(s):] = 1
            out = model(input_ids=ids.to(dev), attention_mask=att.to(dev), output_hidden_states=True, use_cache=False)
            hs = out.hidden_states
            assert len(hs) == NL + 1
            pos_gt, pos_ans = T - 1, T - 2
            if LAST_NORMED is None:
                ref = out.logits[:, pos_gt].float()
                a = HEAD(hs[NL][:, pos_gt].to(HEAD.weight.dtype)).float()
                b = HEAD(NORM(hs[NL][:, pos_gt]).to(HEAD.weight.dtype)).float()
                ea, eb = (a - ref).abs().max().item(), (b - ref).abs().max().item()
                LAST_NORMED = ea < eb
                log(f"LAST_NORMED={LAST_NORMED} (sai số không-norm {ea:.3g}, có-norm {eb:.3g})")
            lp = torch.log_softmax(out.logits[:, [pos_ans, pos_gt]].float(), -1)
            fin = label_scores(lp[:, 0], lp[:, 1]).cpu().numpy()
            rows = [x[0] for x in B]
            final[rows] = fin
            for li, L in enumerate(LAYERS):
                h = hs[L]
                lens[rows, li] = lens_scores(h[:, pos_ans], h[:, pos_gt], L).cpu().numpy()
                mm["last"][rows, li] = h[:, pos_gt].float().cpu().numpy().astype(np.float16)
                for p in pools[1:]:
                    v = torch.stack([h[j, [T - len(x[1]) + q for q in x[2][p]]].float().mean(0) for j, x in enumerate(B)])
                    mm[p][rows, li] = v.cpu().numpy().astype(np.float16)
            seen += len(B)
            if bi % 25 == 0:
                el = time.time() - t0
                log(f"{variant}/{cond} {seen}/{n} | {seen/max(el,1e-6):.2f} câu/s | còn ~{(n-seen)/max(seen/max(el,1e-6),1e-6)/60:.1f} phút"
                    + (f" | GPU {torch.cuda.max_memory_allocated()/2**30:.2f} GiB" if dev == "cuda" else ""))
            del out, hs
    for p in pools:
        mm[p].flush()
        assert np.isfinite(np.asarray(mm[p][:min(n, 64)], np.float32)).all(), f"NaN/inf trong hidden {variant}/{cond}/{p}"
    np.save(d / f"shard{args.shard}_lens.npy", lens)
    np.save(d / f"shard{args.shard}_final.npy", final)
    pd.DataFrame(meta).to_csv(d / f"shard{args.shard}_index.csv", index=False)
    pred = np.array(LABELS)[final.argmax(1)]
    acc = float((np.where(pred == "excited", "happy", pred) == sub.gold.values).mean())
    info = dict(n=n, pools=pools, layers=LAYERS, sec=round(time.time() - t0, 1), acc4=acc,
                pred_dist=pd.Series(pred).value_counts().to_dict(), last_normed=LAST_NORMED,
                score_map={l: [SCORE[l][0], tok.convert_ids_to_tokens([SCORE[l][1]])[0]] for l in LABELS})
    json.dump(info, open(done, "w"), indent=1, ensure_ascii=False)
    log(f"DONE {variant}/{cond}: n={n} acc4={acc:.3f} pred={info['pred_dist']} {info['sec']}s")


def gen_check(k):
    """Sinh chữ thật (greedy) cho k câu TP với adapter; so nhãn sinh ra với nhãn chấm điểm."""
    sub = EX[EX.cond == "TP"].sort_values("uid").head(k)
    fin = np.load(OUT / "adapter" / "TP" / f"shard{args.shard}_final.npy")[:k]
    agree, rows = 0, []
    for j, r in enumerate(sub.itertuples()):
        ids, _, n_p = encode(r)
        x = torch.tensor([ids[:n_p]], device=dev)
        with torch.inference_mode():
            g = model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=10, do_sample=False,
                               pad_token_id=tok.pad_token_id)
        txt = tok.decode(g[0, n_p:], skip_special_tokens=False)
        m = re.search(r"<answer>\s*([A-Za-z]+)\s*</answer>", txt)
        gen = m.group(1).lower() if m else "MALFORMED"
        sc = LABELS[int(fin[j].argmax())]
        agree += gen == sc
        rows.append(dict(uid=r.uid, gold=r.gold, gen=gen, scored=sc, raw=txt))
    pd.DataFrame(rows).to_csv(OUT / f"gen_check_shard{args.shard}.csv", index=False, encoding="utf-8-sig")
    log(f"GEN_CHECK agree {agree}/{k}")
    for r in rows[:5]:
        log("  ", r)
    return agree, k


for v in VARIANTS:
    for c in CONDS:
        run(v, c)
if args.gen_check and "adapter" in VARIANTS and "TP" in CONDS:
    gen_check(min(args.gen_check, len(uids)))
log("ALL DONE shard", args.shard)
