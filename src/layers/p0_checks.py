"""P0: bốn phép kiểm rẻ trên hidden state L1 (+ I1 nếu có). Chạy trên GPU Kaggle, không chạy LLM lại.

  P0a  Ghép thẳng: probe [hidden T + 5 đặc trưng giọng z] so với probe TP     -> LLM có tích hợp giọng hơn phép ghép?
  P0b  Hiệu chỉnh nhãn ở đầu ra (độ lệch 4 nhãn / affine), cross-fit 5 fold  -> khoảng hở H4 có phải lệch nhãn?
  P0c  Probe hạng thấp (PCA r = 4, 8, 16, 64) ở L24, L32                    -> bộ đọc nhỏ cỡ nào là đủ?
  P0d  Bỏ hẳn speaker 0 (train + test), lặp H1                               -> hiệu giọng có đứng vững?
  I1   (nếu --hs_i1) khuôn mô tả đặt trước hội thoại: đầu ra + probe so với khuôn gốc

Quy tắc khoá trước: docs/PREREG_P0.md. Report in ĐẠT / KHÔNG ĐẠT theo đó.
Chạy: python p0_checks.py --hs l1_hs --inputs l1_inputs [--hs_i1 i1_hs --inputs_i1 i1_inputs] --out p0_results
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--hs", required=True)
ap.add_argument("--inputs", required=True)
ap.add_argument("--hs_i1", default="")
ap.add_argument("--inputs_i1", default="")
ap.add_argument("--out", required=True)
ap.add_argument("--n_boot", type=int, default=2000)
ap.add_argument("--quick", action="store_true", help="chỉ để kiểm code")
args = ap.parse_args()
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
rng = np.random.default_rng(42)
REP = []


def P(*a):
    s = " ".join(str(x) for x in a)
    REP.append(s)
    print(s, flush=True)


LABELS = ["happy", "sad", "neutral", "angry", "excited"]
CLASSES = ["angry", "happy", "neutral", "sad"]
C2I = {c: i for i, c in enumerate(CLASSES)}
UFEATS = ["u_f0_mean", "u_f0_std", "u_int_mean", "u_int_std", "u_rate"]
LAMS = [1e-3] if args.quick else [1e-4, 1e-3, 1e-2, 1e-1]
ITERS = 30 if args.quick else 100

EX = pd.read_parquet(Path(args.inputs) / "examples.parquet")
PR = pd.read_csv(Path(args.inputs) / "prosody.csv", dtype={"uid": str, "donor_uid": str}, encoding="utf-8-sig").set_index("uid")
meta = EX.drop_duplicates("uid").set_index("uid")


def load(hs, variant, cond, what):
    d = Path(hs) / variant / cond
    shards = sorted(d.glob("shard*_DONE.json"))
    if not shards:
        return None, None
    U, A = [], []
    for s in shards:
        k = s.name.split("_")[0]
        f = d / f"{k}_{what}.npy"
        if not f.exists():
            return None, None
        U += pd.read_csv(d / f"{k}_index.csv", dtype={"uid": str}).uid.tolist()
        A.append(np.load(f, mmap_mode="r"))
    A = np.concatenate(A, 0)
    o = np.argsort(U)
    return np.array(U)[o], A[o]


LAYERS = json.load(open(sorted(Path(args.hs).glob("*/*/shard*_DONE.json"))[0]))["layers"]
U0, _ = load(args.hs, "adapter", "TP", "final")
assert U0 is not None, "thiếu adapter/TP trong --hs"
Y = np.array([C2I[g] for g in meta.loc[U0].gold])
FOLD = meta.loc[U0].fold.values.astype(int)
GRP = meta.loc[U0].group.values
SPK = meta.loc[U0].speaker_id.values
Z = PR.loc[U0, [f + "_z" for f in UFEATS]].values.astype(np.float32)
Z = np.nan_to_num(Z)
P(f"n={len(U0)} | layers {LAYERS} | device {dev}")


# ------------------------------------------------------------------ bootstrap theo nhóm
def group_counts(y, p, groups):
    gi = pd.factorize(groups)[0]
    out = np.zeros((gi.max() + 1, 3, len(CLASSES)))
    for c in range(len(CLASSES)):
        np.add.at(out[:, 0, c], gi, (p == c) & (y == c))
        np.add.at(out[:, 1, c], gi, (p == c) & (y != c))
        np.add.at(out[:, 2, c], gi, (p != c) & (y == c))
    return out


def f1_from(cnt):
    tp, fp, fn = cnt[..., 0, :], cnt[..., 1, :], cnt[..., 2, :]
    return 100 * np.where(2 * tp + fp + fn > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1e-9), 0).mean(-1)


_W = {}


def boot_w(groups):
    key = tuple(pd.factorize(groups)[0])
    if key not in _W:
        G = max(key) + 1
        _W[key] = rng.multinomial(G, np.ones(G) / G, size=args.n_boot).astype(float)
    return _W[key]


def f1_ci(y, p, g, p2=None):
    W = boot_w(g)
    c1 = group_counts(y, p, g)
    b1 = f1_from(np.einsum("bg,gkc->bkc", W, c1))
    if p2 is None:
        return f1_from(c1.sum(0)), *np.percentile(b1, [2.5, 97.5])
    c2 = group_counts(y, p2, g)
    d = b1 - f1_from(np.einsum("bg,gkc->bkc", W, c2))
    return f1_from(c1.sum(0)) - f1_from(c2.sum(0)), *np.percentile(d, [2.5, 97.5])


def macro_f1(y, p):
    return f1_from(group_counts(y, p, np.zeros(len(y))).sum(0))


def verdict(lo, hi):
    return "ĐẠT" if lo > 0 else ("NGƯỢC" if hi < 0 else "KHÔNG ĐẠT (CI chứa 0)")


# ------------------------------------------------------------------ probe logistic (phạt L2 chỉ trên n_pen cột đầu)
def fit_predict(Xtr, ytr, Xte, lam, n_pen=None):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-4
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    n_pen = Xtr.shape[1] if n_pen is None else n_pen
    C = len(CLASSES)
    cw = torch.bincount(ytr, minlength=C).float()
    cw = (cw.sum() / (C * cw.clamp(min=1))).to(Xtr.device)
    W = torch.zeros(Xtr.shape[1], C, device=Xtr.device, requires_grad=True)
    b = torch.zeros(C, device=Xtr.device, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1, max_iter=ITERS, history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(Xtr @ W + b, ytr, weight=cw) + lam * (W[:n_pen] ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        return (Xte @ W + b).argmax(1).cpu().numpy()


def cv_probe(X, y, fold, n_pen=None, reducer=None):
    """reducer(Xtr, Xte) -> (Xtr', Xte') áp trong từng fold (vd PCA chỉ học trên train)."""
    yt = torch.tensor(y, device=X.device)
    oof = np.zeros(len(y), int)
    for f in range(5):
        te, tr = fold == f, fold != f
        vf = (f + 1) % 5
        itr, iva = tr & (fold != vf), fold == vf

        def run(a, bm, lam):
            Xa, Xb = (X[a], X[bm]) if reducer is None else reducer(X[a], X[bm])
            return fit_predict(Xa, yt[a], Xb, lam, n_pen)

        best = LAMS[0]
        if len(LAMS) > 1:
            best = LAMS[int(np.argmax([macro_f1(y[iva], run(itr, iva, l)) for l in LAMS]))]
        oof[te] = run(tr, te, best)
    return oof


def hidden(hs, variant, cond, L, pool="last", uids=None):
    u, A = load(hs, variant, cond, pool)
    assert (u == (U0 if uids is None else uids)).all()
    return torch.tensor(np.asarray(A[:, LAYERS.index(L)], np.float32), device=dev)


t0 = time.time()
ROWS = []
OOF = {}
LP = [L for L in [12, 16, 24, 32] if L in LAYERS] or LAYERS[-4:]
LC = [L for L in [24, 32] if L in LAYERS] or LAYERS[-2:]
LD = [L for L in [4, 16, 32] if L in LAYERS] or LAYERS[-3:]
LT = LP[-1]   # layer cuối dùng cho quyết định (32 khi chạy thật)

# ------------------------------------------------------------------ P0a ghép thẳng
P("\n== P0a GHÉP THẲNG (pool last, adapter). macro-F1 [CI]; hiệu ghép cặp so với TP")
Zt = torch.tensor(Z, device=dev)
for L in LP:
    Th, TPh = hidden(args.hs, "adapter", "T", L), hidden(args.hs, "adapter", "TP", L)
    OOF[("TP", L)] = cv_probe(TPh, Y, FOLD)
    OOF[("T", L)] = cv_probe(Th, Y, FOLD)
    OOF[("T+z", L)] = cv_probe(torch.cat([Th, Zt], 1), Y, FOLD, n_pen=Th.shape[1])
    OOF[("TP+z", L)] = cv_probe(torch.cat([TPh, Zt], 1), Y, FOLD, n_pen=TPh.shape[1])
    for k in ["T", "TP", "T+z", "TP+z"]:
        f, lo, hi = f1_ci(Y, OOF[(k, L)], GRP)
        ROWS.append(dict(check="P0a", what=k, layer=L, f1=f, lo=lo, hi=hi))
    d1 = f1_ci(Y, OOF[("T+z", L)], GRP, OOF[("TP", L)])
    d2 = f1_ci(Y, OOF[("TP+z", L)], GRP, OOF[("TP", L)])
    P(f"L{L}: T {ROWS[-4]['f1']:.1f} | TP {ROWS[-3]['f1']:.1f} | T+z {ROWS[-2]['f1']:.1f} | TP+z {ROWS[-1]['f1']:.1f} || "
      f"(T+z)-TP {d1[0]:+.2f} [{d1[1]:+.2f};{d1[2]:+.2f}] | (TP+z)-TP {d2[0]:+.2f} [{d2[1]:+.2f};{d2[2]:+.2f}]"
      f"  ({(time.time()-t0)/60:.1f}')")
    ROWS.append(dict(check="P0a", what="(T+z)-TP", layer=L, f1=d1[0], lo=d1[1], hi=d1[2]))
    ROWS.append(dict(check="P0a", what="(TP+z)-TP", layer=L, f1=d2[0], lo=d2[1], hi=d2[2]))
    del Th, TPh
zo = cv_probe(Zt, Y, FOLD, n_pen=0)
fz = f1_ci(Y, zo, GRP)
ROWS.append(dict(check="P0a", what="z only", layer=-1, f1=fz[0], lo=fz[1], hi=fz[2]))
P(f"chỉ 5 đặc trưng z: {fz[0]:.1f} [{fz[1]:.1f};{fz[2]:.1f}]")
r32 = [r for r in ROWS if r["check"] == "P0a" and r["what"] == "(T+z)-TP" and r["layer"] == LT][0]
P(f"QUYẾT ĐỊNH P0a @L{LT}: (T+z) - TP = {r32['f1']:+.2f} -> "
  + ("LLM CHƯA tích hợp hơn phép ghép (>= -1): ưu tiên P1 sửa đầu vào" if r32["f1"] >= -1
     else "LLM CÓ tích hợp hơn phép ghép (< -1)"))

# ------------------------------------------------------------------ P0b hiệu chỉnh nhãn ở đầu ra
P("\n== P0b HIỆU CHỈNH NHÃN Ở ĐẦU RA (cross-fit 5 fold, chỉ học trên fold train)")


def to4(s5):
    s5 = torch.tensor(np.asarray(s5, np.float32))
    i = {l: k for k, l in enumerate(LABELS)}
    hap = torch.logaddexp(s5[:, i["happy"]], s5[:, i["excited"]])
    return torch.stack([s5[:, i["angry"]], hap, s5[:, i["neutral"]], s5[:, i["sad"]]], 1)  # thứ tự CLASSES


def calibrate(S4, y, fold, kind):
    yt = torch.tensor(y)
    pred = np.zeros(len(y), int)
    for f in range(5):
        tr, te = fold != f, fold == f
        cw = torch.bincount(yt[tr], minlength=4).float()
        cw = cw.sum() / (4 * cw.clamp(min=1))
        b = torch.zeros(4, requires_grad=True)
        A = torch.eye(4, requires_grad=kind == "affine")
        ps = [b] + ([A] if kind == "affine" else [])
        opt = torch.optim.LBFGS(ps, lr=1, max_iter=200, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = F.cross_entropy(S4[tr] @ A + b, yt[tr], weight=cw) + 1e-3 * ((A - torch.eye(4)) ** 2).sum()
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            pred[te] = (S4[te] @ A + b).argmax(1).numpy()
    return pred


CAL = {}
for variant in ["adapter", "base"]:
    for cond in ["T", "TP", "TPs"]:
        u, fin = load(args.hs, variant, cond, "final")
        if u is None:
            continue
        assert (u == U0).all()
        S4 = to4(fin)
        for kind in ["raw", "bias", "affine"]:
            p = S4.argmax(1).numpy() if kind == "raw" else calibrate(S4, Y, FOLD, kind)
            CAL[(variant, cond, kind)] = p
            f, lo, hi = f1_ci(Y, p, GRP)
            ROWS.append(dict(check="P0b", what=f"{variant}/{cond}/{kind}", layer=-1, f1=f, lo=lo, hi=hi,
                             pred_dist=json.dumps({c: int((p == i).sum()) for c, i in C2I.items()})))
        P(f"{variant}/{cond}: " + " | ".join(f"{k} {r['f1']:.1f} [{r['lo']:.1f};{r['hi']:.1f}]"
                                            for k, r in zip(["raw", "bias", "affine"], ROWS[-3:])))
for variant in ["adapter", "base"]:
    for kind in ["raw", "bias"]:
        if (variant, "TP", kind) in CAL and (variant, "TPs", kind) in CAL:
            d = f1_ci(Y, CAL[(variant, "TP", kind)], GRP, CAL[(variant, "TPs", kind)])
            d2 = f1_ci(Y, CAL[(variant, "TP", kind)], GRP, CAL[(variant, "T", kind)])
            ROWS.append(dict(check="P0b", what=f"{variant}/{kind} TP-TPs", layer=-1, f1=d[0], lo=d[1], hi=d[2]))
            ROWS.append(dict(check="P0b", what=f"{variant}/{kind} TP-T", layer=-1, f1=d2[0], lo=d2[1], hi=d2[2]))
            P(f"  {variant}/{kind}: TP-TPs {d[0]:+.2f} [{d[1]:+.2f};{d[2]:+.2f}] | TP-T {d2[0]:+.2f} [{d2[1]:+.2f};{d2[2]:+.2f}]")
raw = macro_f1(Y, CAL[("adapter", "TP", "raw")])
bias = macro_f1(Y, CAL[("adapter", "TP", "bias")])
pr32 = macro_f1(Y, OOF[("TP", LT)])
gap = pr32 - raw
closed = (bias - raw) / gap if gap > 0 else float("nan")
P(f"QUYẾT ĐỊNH P0b: probe@{LT} {pr32:.1f} | đầu ra {raw:.1f} | sau hiệu chỉnh lệch {bias:.1f} -> lấp {100*closed:.0f}% khoảng hở -> "
  + ("ĐẠT: khoảng hở chủ yếu là lệch nhãn (>= 2/3)" if closed >= 2 / 3 else "KHÔNG ĐẠT: còn khoảng hở thật ngoài lệch nhãn"))
d = f1_ci(Y, OOF[("TP", LT)], GRP, CAL[("adapter", "TP", "bias")])
P(f"  probe@{LT} - đầu ra đã hiệu chỉnh = {d[0]:+.2f} [{d[1]:+.2f};{d[2]:+.2f}]")

# ------------------------------------------------------------------ P0c probe hạng thấp
P("\n== P0c PROBE HẠNG THẤP (PCA học trên fold train), adapter TP pool last")


def pca_reducer(r):
    def red(Xa, Xb):
        mu, sd = Xa.mean(0), Xa.std(0) + 1e-4
        Xa_, Xb_ = (Xa - mu) / sd, (Xb - mu) / sd
        _, _, V = torch.pca_lowrank(Xa_, q=r, center=False, niter=4)
        return Xa_ @ V[:, :r], Xb_ @ V[:, :r]
    return red


for L in LC:
    TPh = hidden(args.hs, "adapter", "TP", L)
    s = []
    for r in ([4, 8] if args.quick else [4, 8, 16, 64]):
        r = min(r, TPh.shape[1])
        o = cv_probe(TPh, Y, FOLD, reducer=pca_reducer(r))
        f, lo, hi = f1_ci(Y, o, GRP)
        ROWS.append(dict(check="P0c", what=f"rank{r}", layer=L, f1=f, lo=lo, hi=hi))
        s.append(f"r{r} {f:.1f}")
    P(f"L{L}: " + " | ".join(s) + f" | đầy đủ {macro_f1(Y, OOF[('TP', L)]):.1f}")
    del TPh

# ------------------------------------------------------------------ P0d bỏ hẳn speaker 0
P("\n== P0d BỎ HẲN SPEAKER 0 (train + test)")
m = SPK != 0
n_ok = 0
for L in LD:
    a = hidden(args.hs, "adapter", "TP", L)[torch.tensor(m, device=dev)]
    b = hidden(args.hs, "adapter", "TPs", L)[torch.tensor(m, device=dev)]
    oa, ob = cv_probe(a, Y[m], FOLD[m]), cv_probe(b, Y[m], FOLD[m])
    d = f1_ci(Y[m], oa, GRP[m], ob)
    ROWS.append(dict(check="P0d", what="TP-TPs no spk0", layer=L, f1=d[0], lo=d[1], hi=d[2]))
    n_ok += d[1] > 0
    P(f"L{L}: TP {macro_f1(Y[m], oa):.1f} | TPs {macro_f1(Y[m], ob):.1f} | TP-TPs {d[0]:+.2f} [{d[1]:+.2f};{d[2]:+.2f}] -> {verdict(d[1], d[2])}")
P(f"QUYẾT ĐỊNH P0d: {n_ok}/{len(LD)} layer có CI > 0 -> " + ("ĐỨNG VỮNG (>= 2/3)" if n_ok >= 2 else "KHÔNG ĐỨNG VỮNG"))

# ------------------------------------------------------------------ I1 khuôn mô tả đặt trước
if args.hs_i1:
    P("\n== I1 KHUÔN MÔ TẢ ĐẶT TRƯỚC HỘI THOẠI (zero-shot, adapter)")
    for cond in ["T", "TP", "TPs"]:
        u, fin = load(args.hs_i1, "adapter", cond, "final")
        if u is None:
            continue
        assert (u == U0).all(), "I1 phải cùng tập câu với L1"
        S4 = to4(fin)
        for kind in ["raw", "bias"]:
            p = S4.argmax(1).numpy() if kind == "raw" else calibrate(S4, Y, FOLD, "bias")
            CAL[("I1", cond, kind)] = p
            f, lo, hi = f1_ci(Y, p, GRP)
            ROWS.append(dict(check="I1", what=f"out/{cond}/{kind}", layer=-1, f1=f, lo=lo, hi=hi))
        P(f"đầu ra I1/{cond}: raw {ROWS[-2]['f1']:.1f} | bias {ROWS[-1]['f1']:.1f}  (gốc: raw "
          f"{macro_f1(Y, CAL[('adapter', cond, 'raw')]):.1f} | bias {macro_f1(Y, CAL[('adapter', cond, 'bias')]):.1f})")
    for kind in ["raw", "bias"]:
        if ("I1", "TP", kind) in CAL:
            d = f1_ci(Y, CAL[("I1", "TP", kind)], GRP, CAL[("I1", "TPs", kind)])
            d2 = f1_ci(Y, CAL[("I1", "TP", kind)], GRP, CAL[("adapter", "TP", kind)])
            ROWS.append(dict(check="I1", what=f"out {kind} TP-TPs", layer=-1, f1=d[0], lo=d[1], hi=d[2]))
            ROWS.append(dict(check="I1", what=f"out {kind} TP(I1)-TP(gốc)", layer=-1, f1=d2[0], lo=d2[1], hi=d2[2]))
            P(f"  {kind}: TP-TPs (I1) {d[0]:+.2f} [{d[1]:+.2f};{d[2]:+.2f}] | TP(I1)-TP(gốc) {d2[0]:+.2f} [{d2[1]:+.2f};{d2[2]:+.2f}]")
    for L in LP:
        a = hidden(args.hs_i1, "adapter", "TP", L)
        b = hidden(args.hs_i1, "adapter", "TPs", L)
        oa, ob = cv_probe(a, Y, FOLD), cv_probe(b, Y, FOLD)
        OOF[("TP_I1", L)] = oa
        d = f1_ci(Y, oa, GRP, ob)
        d2 = f1_ci(Y, oa, GRP, OOF[("TP", L)])
        d3 = f1_ci(Y, oa, GRP, OOF[("T+z", L)])
        ROWS += [dict(check="I1", what="probe TP", layer=L, f1=macro_f1(Y, oa), lo=np.nan, hi=np.nan),
                 dict(check="I1", what="probe TP-TPs", layer=L, f1=d[0], lo=d[1], hi=d[2]),
                 dict(check="I1", what="probe TP(I1)-TP(gốc)", layer=L, f1=d2[0], lo=d2[1], hi=d2[2]),
                 dict(check="I1", what="probe TP(I1)-(T+z)", layer=L, f1=d3[0], lo=d3[1], hi=d3[2])]
        P(f"L{L}: probe TP(I1) {macro_f1(Y, oa):.1f} | TP-TPs {d[0]:+.2f} [{d[1]:+.2f};{d[2]:+.2f}] | "
          f"TP(I1)-TP(gốc) {d2[0]:+.2f} [{d2[1]:+.2f};{d2[2]:+.2f}] | TP(I1)-(T+z) {d3[0]:+.2f} [{d3[1]:+.2f};{d3[2]:+.2f}]")
        del a, b
    r = [x for x in ROWS if x["check"] == "I1" and x["what"] == "probe TP(I1)-TP(gốc)" and x["layer"] == LT][0]
    P(f"QUYẾT ĐỊNH I1 @L{LT}: TP(I1)-TP(gốc) = {r['f1']:+.2f} [{r['lo']:+.2f};{r['hi']:+.2f}] -> {verdict(r['lo'], r['hi'])}")

pd.DataFrame(ROWS).to_csv(OUT / "p0_table.csv", index=False)

# ------------------------------------------------------------------ hình
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "font.size": 10})
SER = [("T", "#257de0", "o", "T: chỉ lời"), ("TP", "#f47230", "s", "TP: lời + giọng (LLM)"),
       ("T+z", "#ee7fac", "v", "T + 5 đặc trưng (ghép thẳng)"), ("TP+z", "#008a17", "P", "TP + 5 đặc trưng"),
       ("TP_I1", "#00b894", "^", "TP khuôn I1 (mô tả trước)")]
fig, ax = plt.subplots(figsize=(8, 4.5))
for k, c, mk, name in SER:
    xs = [L for L in LP if (k, L) in OOF]
    if not xs:
        continue
    ys = [macro_f1(Y, OOF[(k, L)]) for L in xs]
    ax.plot(xs, ys, color=c, marker=mk, ms=8, lw=2, label=name)
    ax.annotate(k, (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points", va="center", color="#333333")
ax.axhline(fz[0], color="#999999", lw=1, ls="--")
ax.annotate("chỉ 5 đặc trưng", (LP[0], fz[0]), xytext=(0, 4), textcoords="offset points", color="#555555", fontsize=9)
ax.set_xticks(LP)
ax.set_xlabel("layer")
ax.set_ylabel("macro-F1 probe 4 lớp (%)")
ax.set_title("P0a: LLM so với ghép thẳng lời + đặc trưng giọng")
ax.legend(frameon=False, fontsize=9, loc="lower right")
fig.tight_layout()
fig.savefig(OUT / "fig_p0a_fusion.png", dpi=150)

P(f"\nXong P0 sau {(time.time()-t0)/60:.1f} phút.")
(OUT / "p0_report.txt").write_text("\n".join(REP), encoding="utf-8")
print("P0 OK")
