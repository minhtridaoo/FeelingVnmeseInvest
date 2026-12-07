"""L3 (P3-d): mổ layer trên adapter ĐÃ TRAIN trên ViSEC, so với adapter IEMOCAP chưa train (zero-shot), cùng cách chia.

Câu hỏi (RQ3, hướng của Thực): sau khi học tiếng Việt, thông tin giọng nằm ở layer nào, có mạnh hơn zero-shot không?

Thiết kế không rò rỉ: adapter fold k (từ sft_lora.py) chưa thấy fold k (test) và fold k+1 (val).
  dump : adapter k -> biểu diễn token cuối (vị trí ra quyết định nhãn, sau '<answer>') của câu fold k và k+1, điều kiện T/TP/TPs,
         ở các layer --layers. Adapter zero-shot (--zs_adapter) -> mọi câu.
  probe: với mỗi k: PCA + logistic (cân lớp) học trên fold k+1, đoán fold k -> gộp out-of-fold 5 fold -> macro-F1 theo layer.
         Zero-shot dùng đúng cách chia đó (học fold k+1, đoán fold k) để so công bằng.
  Hiệu chính: [probe TP − probe TPs] (thông tin giọng trong biểu diễn), so trained với zero-shot; CI bootstrap theo nhóm.

Chạy (Kaggle; 2 GPU chạy song song 2 nhóm adapter, rồi probe):
  CUDA_VISIBLE_DEVICES=0 python l3_trained_layers.py --stage dump --inputs tr_inputs --runs_dir <.../runs/TP_s42> --variants f0,f1,f2 --out l3
  CUDA_VISIBLE_DEVICES=1 python l3_trained_layers.py --stage dump ... --variants f3,f4,zs --zs_adapter <adapter_fold_5> --out l3
  python l3_trained_layers.py --stage probe --inputs tr_inputs --out l3
Kiểm local: --tiny_model <model nhỏ> --limit 40
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--stage", choices=["dump", "probe"], required=True)
ap.add_argument("--inputs", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--runs_dir", default="", help="thư mục run của sft_lora (có fold{k}/adapter)")
ap.add_argument("--zs_adapter", default="", help="adapter chưa train (adapter_fold_5 IEMOCAP của Thực)")
ap.add_argument("--variants", default="f0,f1,f2,f3,f4,zs")
ap.add_argument("--conds", default="T,TP,TPs")
ap.add_argument("--layers", default="0,4,8,12,16,20,24,28,32")
ap.add_argument("--base", default="unsloth/llama-3-8b-Instruct")
ap.add_argument("--chat_template", default="")
ap.add_argument("--answer_space", action="store_true")
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--pca", type=int, default=128)
ap.add_argument("--n_boot", type=int, default=2000)
ap.add_argument("--tiny_model", default="")
args = ap.parse_args()
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
LAYERS = [int(x) for x in args.layers.split(",")]
CONDS = args.conds.split(",")
LABELS = ["happy", "sad", "neutral", "angry"]
EX = pd.read_parquet(Path(args.inputs) / "examples.parquet")
EX = EX[EX.cond.isin(CONDS)]
if args.limit:
    keep = sorted(EX.uid.unique())[: args.limit]
    EX = EX[EX.uid.isin(keep)]
FOLDS = sorted(EX.fold.unique())


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def clips_for(variant):
    """adapter fold k -> câu fold k (test) và fold k+1 (val); zs -> mọi câu."""
    if variant == "zs":
        return sorted(EX.uid.unique())
    k = int(variant[1:])
    return sorted(EX[EX.fold.isin([k, (k + 1) % 5])].uid.unique())


# =========================================================================================== dump
if args.stage == "dump":
    import torch
    import transformers
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.tiny_model or args.base)
    if args.chat_template:
        tok.chat_template = Path(args.chat_template).read_text(encoding="utf-8")
    tok.pad_token = "<|end_of_text|>" if "<|end_of_text|>" in tok.get_vocab() else tok.eos_token
    A_PREFIX = list(tok("<answer>", add_special_tokens=False)["input_ids"])  # vị trí quyết định = token '>' (cả khi có dấu cách)

    def p_ids(prompt):
        x = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=True)
        return list(x["input_ids"]) if hasattr(x, "keys") else list(x)

    dkey = "dtype" if int(transformers.__version__.split(".")[0]) >= 5 else "torch_dtype"
    if args.tiny_model:
        base = AutoModelForCausalLM.from_pretrained(args.tiny_model, **{dkey: torch.float32})
    else:
        from transformers import BitsAndBytesConfig
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16,
                                 bnb_4bit_use_double_quant=True)
        base = AutoModelForCausalLM.from_pretrained(args.base, quantization_config=bnb, device_map={"": 0}, **{dkey: torch.float16})
    NL = base.config.num_hidden_layers
    assert max(LAYERS) <= NL

    def adapter_path(v):
        if v == "zs":
            return args.zs_adapter
        p = Path(args.runs_dir) / f"fold{int(v[1:])}" / "adapter"
        assert (p / "adapter_config.json").exists(), f"không thấy adapter {p}"
        return str(p)

    def clean(src):  # adapter lưu bằng peft khác phiên bản -> bỏ khoá lạ (như l1_dump_hidden)
        import dataclasses
        import shutil
        from peft import LoraConfig
        src = Path(src)
        cfg = json.load(open(src / "adapter_config.json"))
        known = {f.name for f in dataclasses.fields(LoraConfig)}
        extra = [k for k in cfg if k not in known and k != "peft_type"]
        if not extra:
            return str(src)
        dst = OUT / f"_clean_{src.parent.name}_{src.name}"
        dst.mkdir(exist_ok=True)
        for f in src.iterdir():
            if f.is_file() and f.name != "adapter_config.json":
                shutil.copy(f, dst / f.name)
        json.dump({k: v for k, v in cfg.items() if k not in extra}, open(dst / "adapter_config.json", "w"), indent=1)
        return str(dst)

    model = None
    for v in args.variants.split(","):
        done = OUT / f"{v}_DONE.json"
        if done.exists():
            log("bỏ qua", v)
            continue
        path = clean(adapter_path(v))
        if model is None:
            model = PeftModel.from_pretrained(base, path, adapter_name=v)
        else:
            model.load_adapter(path, adapter_name=v)
        model.set_adapter(v)
        model.eval()
        uids = clips_for(v)
        t0 = time.time()
        meta = {}
        for c in CONDS:
            sub = EX[(EX.cond == c) & EX.uid.isin(set(uids))].sort_values("uid").reset_index(drop=True)
            items = sorted([(i, p_ids(r.prompt) + A_PREFIX) for i, r in enumerate(sub.itertuples())], key=lambda x: len(x[1]))
            H = np.zeros((len(sub), len(LAYERS), base.config.hidden_size), np.float16)
            with torch.inference_mode():
                for i in range(0, len(items), args.batch):
                    B = items[i:i + args.batch]
                    T = max(len(x[1]) for x in B)
                    ids = torch.full((len(B), T), tok.pad_token_id, dtype=torch.long)
                    att = torch.zeros((len(B), T), dtype=torch.long)
                    for j, (_, s) in enumerate(B):
                        ids[j, T - len(s):] = torch.tensor(s)
                        att[j, T - len(s):] = 1
                    with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
                        hs = model(input_ids=ids.to(dev), attention_mask=att.to(dev), output_hidden_states=True).hidden_states
                    for li, L in enumerate(LAYERS):
                        H[[x[0] for x in B], li] = hs[L][:, -1].float().cpu().numpy().astype(np.float16)
            assert np.isfinite(H[: min(32, len(H))].astype(np.float32)).all(), f"NaN trong hidden {v}/{c}"
            np.save(OUT / f"{v}_{c}.npy", H)
            sub[["uid", "gold", "fold", "group", "speaker_id"]].to_csv(OUT / f"{v}_{c}_index.csv", index=False)
            meta[c] = len(sub)
        json.dump(dict(variant=v, adapter=adapter_path(v), n=meta, layers=LAYERS, sec=round(time.time() - t0, 1)), open(done, "w"), indent=1)
        log(f"DONE {v}: {meta} trong {time.time() - t0:.0f}s")
    log("DUMP OK")

# =========================================================================================== probe
else:
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    K = len(LABELS)
    LIDX = {l: i for i, l in enumerate(LABELS)}

    def mf1(g, p):
        cm = np.bincount(g * K + p, minlength=K * K).reshape(K, K)
        tp = np.diag(cm).astype(float)
        den = cm.sum(0) + cm.sum(1)
        return 100 * np.divide(2 * tp, den, out=np.zeros(K), where=den > 0).mean()

    def load(v, c):
        return np.load(OUT / f"{v}_{c}.npy", mmap_mode="r"), pd.read_csv(OUT / f"{v}_{c}_index.csv", dtype={"uid": str})

    def fit_pred(Xtr, ytr, Xte):
        q = max(2, min(args.pca, Xtr.shape[0] - 1, Xtr.shape[1]))
        m = make_pipeline(StandardScaler(), PCA(q, random_state=0), LogisticRegression(max_iter=3000, class_weight="balanced"))
        return m.fit(Xtr, ytr).predict(Xte)

    have = {v for v in ["f0", "f1", "f2", "f3", "f4", "zs"] if (OUT / f"{v}_DONE.json").exists()}
    trained = sorted(v for v in have if v != "zs")
    assert trained, "chưa có adapter đã train nào được dump"
    log("có:", sorted(have))
    OOF = {}  # (variant_kind, cond, layer) -> DataFrame uid, gold, pred
    for c in CONDS:
        for li, L in enumerate(LAYERS):
            rows_t, rows_z = [], []
            for v in trained:
                k = int(v[1:])
                H, idx = load(v, c)
                tr, te = (idx.fold == (k + 1) % 5).values, (idx.fold == k).values
                if tr.sum() < 10 or te.sum() == 0:
                    continue
                pr = fit_pred(np.asarray(H[tr, li], np.float32), idx.gold[tr].values, np.asarray(H[te, li], np.float32))
                rows_t.append(pd.DataFrame({"uid": idx.uid[te].values, "gold": idx.gold[te].values, "pred": pr,
                                            "group": idx.group[te].values, "speaker_id": idx.speaker_id[te].values}))
                if "zs" in have:
                    Hz, iz = load("zs", c)
                    trz, tez = (iz.fold == (k + 1) % 5).values, (iz.fold == k).values
                    prz = fit_pred(np.asarray(Hz[trz, li], np.float32), iz.gold[trz].values, np.asarray(Hz[tez, li], np.float32))
                    rows_z.append(pd.DataFrame({"uid": iz.uid[tez].values, "gold": iz.gold[tez].values, "pred": prz,
                                                "group": iz.group[tez].values, "speaker_id": iz.speaker_id[tez].values}))
            OOF[("trained", c, L)] = pd.concat(rows_t, ignore_index=True)
            if rows_z:
                OOF[("zs", c, L)] = pd.concat(rows_z, ignore_index=True)
        log("probe xong điều kiện", c)

    rng = np.random.default_rng(0)
    tab = []
    for (kind, c, L), d in OOF.items():
        g = d.gold.map(LIDX).values
        p = pd.Series(d.pred).map(LIDX).values
        tab.append(dict(kind=kind, cond=c, layer=L, n=len(d), mf1=mf1(g, p),
                        mf1_no_spk0=mf1(g[d.speaker_id.values != 0], p[d.speaker_id.values != 0])))
    TAB = pd.DataFrame(tab).sort_values(["kind", "cond", "layer"])
    TAB.to_csv(OUT / "l3_probe_table.csv", index=False)

    def boot_diff(a, b, a2=None, b2=None):
        """hiệu macro-F1 (a − b) hoặc hiệu của hiệu ((a − b) − (a2 − b2)) trên cùng tập câu, bootstrap theo group."""
        frames = [x for x in (a, b, a2, b2) if x is not None]
        common = set.intersection(*[set(x.uid) for x in frames])
        frames = [x[x.uid.isin(common)].sort_values("uid").reset_index(drop=True) for x in frames]
        g = frames[0].gold.map(LIDX).values
        ps = [x.pred.map(LIDX).values for x in frames]
        grp = frames[0].group.values
        ug = np.unique(grp)
        pos = {u: np.where(grp == u)[0] for u in ug}

        def stat(ii):
            v = [mf1(g[ii], p_[ii]) for p_ in ps]
            return v[0] - v[1] if len(v) == 2 else (v[0] - v[1]) - (v[2] - v[3])
        d0 = stat(np.arange(len(g)))
        bs = [stat(np.concatenate([pos[u] for u in rng.choice(ug, len(ug), replace=True)])) for _ in range(args.n_boot)]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        return d0, lo, hi, len(common)

    rows = []
    for L in LAYERS:
        if ("trained", "TP", L) in OOF and ("trained", "TPs", L) in OOF:
            d0, lo, hi, n = boot_diff(OOF[("trained", "TP", L)], OOF[("trained", "TPs", L)])
            rows.append(dict(contrast="trained: TP − TPs", layer=L, n=n, diff=d0, lo=lo, hi=hi))
        if ("zs", "TP", L) in OOF and ("zs", "TPs", L) in OOF:
            d0, lo, hi, n = boot_diff(OOF[("zs", "TP", L)], OOF[("zs", "TPs", L)])
            rows.append(dict(contrast="zero-shot: TP − TPs", layer=L, n=n, diff=d0, lo=lo, hi=hi))
            d0, lo, hi, n = boot_diff(OOF[("trained", "TP", L)], OOF[("trained", "TPs", L)], OOF[("zs", "TP", L)], OOF[("zs", "TPs", L)])
            rows.append(dict(contrast="P3-d: (TP−TPs) trained − zero-shot", layer=L, n=n, diff=d0, lo=lo, hi=hi))
            d0, lo, hi, n = boot_diff(OOF[("trained", "TP", L)], OOF[("zs", "TP", L)])
            rows.append(dict(contrast="probe TP: trained − zero-shot", layer=L, n=n, diff=d0, lo=lo, hi=hi))
    CT = pd.DataFrame(rows)
    CT.to_csv(OUT / "l3_contrasts.csv", index=False)
    rep = ["== probe macro-F1 theo layer (out-of-fold; học trên fold k+1, đoán fold k)",
           TAB.pivot_table(index=["kind", "cond"], columns="layer", values="mf1").round(1).to_string(),
           "", "== hiệu (CI 95% bootstrap theo nhóm)", CT.round(2).to_string(index=False)]
    (OUT / "l3_report.txt").write_text("\n".join(rep), encoding="utf-8")
    print("\n".join(rep))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4))
        for (kind, c), d in TAB.groupby(["kind", "cond"]):
            ax.plot(d.layer, d.mf1, marker="o", lw=2, ls="-" if kind == "trained" else "--", label=f"{kind} · {c}")
        ax.set_xlabel("layer"); ax.set_ylabel("probe macro-F1 (%)"); ax.grid(alpha=.3); ax.legend(fontsize=8, ncol=2)
        ax.set_title("L3: thông tin cảm xúc theo layer — adapter đã train so với zero-shot")
        fig.tight_layout(); fig.savefig(OUT / "fig_l3.png", dpi=150)
    except Exception as e:
        print("bỏ qua hình:", e)
    log("PROBE OK")
