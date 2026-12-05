"""P0: bốn phép kiểm rẻ trên hidden state L1 (+ I1 nếu có). Chạy trên GPU Kaggle, không chạy LLM lại.

  P0a  Ghép thẳng: probe [hidden T + 5 đặc trưng giọng z] so với probe TP     -> LLM có tích hợp giọng hơn phép ghép?
  P0b  Hiệu chỉnh nhãn ở đầu ra (độ lệch 4 nhãn / affine), cross-fit 5 fold  -> khoảng hở H4 có phải lệch nhãn?
  P0c  Probe hạng thấp (PCA r = 4, 8, 16, 64) ở L24, L32                    -> bộ đọc nhỏ cỡ nào là đủ?
  P0d  Bỏ hẳn speaker 0 (train + test), lặp H1                               -> hiệu giọng có đứng vững?
  ALT  (nếu --hs_alt) một khuôn đầu vào khác, so với khuôn gốc L1: đầu ra + probe.
       I1 = mô tả đặt trước hội thoại (conds T,TP,TPs); I3 = pitch đã trừ khuôn thanh (conds TP,TPs,P).

Quy tắc khoá trước: docs/layers/PREREG_P0.md (P0, I1), docs/layers/PREREG_I3.md (I3). Report in ĐẠT / KHÔNG ĐẠT theo đó.
Chạy:
  P0 + I1: python p0_checks.py --hs l1_hs --inputs l1_inputs --hs_alt i1_hs --inputs_alt i1_inputs --alt_name I1 --out p0_results
  I3:      python p0_checks.py --hs l1_hs --inputs l1_inputs --hs_alt i3_hs --inputs_alt i3_inputs --alt_name I3 \
             --alt_conds TP,TPs,P --only_alt --out i3_results
  (--hs_i1 / --inputs_i1 vẫn dùng được: bằng --hs_alt / --inputs_alt với --alt_name I1)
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
ap.add_argument("--hs_i1", default="", help="tên cũ của --hs_alt (I1)")
ap.add_argument("--inputs_i1", default="", help="tên cũ của --inputs_alt (I1)")
ap.add_argument("--hs_alt", default="", help="hidden state của khuôn đầu vào cần so (I1, I3, ...)")
ap.add_argument("--inputs_alt", default="", help="thư mục builder của khuôn đó (examples.parquet, prosody.csv)")
ap.add_argument("--alt_name", default="I1")
ap.add_argument("--alt_conds", default="T,TP,TPs", help="I3 không có T (T không có mô tả nên giống L1): TP,TPs,P")
ap.add_argument("--only_alt", action="store_true",
                help="chỉ tính mốc cần cho ALT (P0a + đầu ra adapter), bỏ P0b-base, P0c, P0d; L1 chỉ cần biến thể adapter")
ap.add_argument("--out", required=True)
ap.add_argument("--n_boot", type=int, default=2000)
ap.add_argument("--quick", action="store_true", help="chỉ để kiểm code")
args = ap.parse_args()
args.hs_alt = args.hs_alt or args.hs_i1
args.inputs_alt = args.inputs_alt or args.inputs_i1
ALT = args.alt_name
ALT_CONDS = [c for c in args.alt_conds.split(",") if c]
assert set(ALT_CONDS) <= {"T", "TP", "TPs", "P"} and "TP" in ALT_CONDS, "--alt_conds phải có TP"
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
    # Chỉ lặp trên các fold còn dữ liệu: fold 0 của V1 = đúng speaker 0, nên P0d (bỏ speaker 0) chỉ còn 4 fold.
    fs = sorted(np.unique(fold).tolist())
    for j, f in enumerate(fs):
        te, tr = fold == f, fold != f
        vf = fs[(j + 1) % len(fs)]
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
    for f in sorted(np.unique(fold).tolist()):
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
VARIANTS = ["adapter"] if args.only_alt else ["adapter", "base"]
for variant in VARIANTS:
    for cond in ["T", "TP", "TPs", "P"]:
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
for variant in VARIANTS:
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
if not args.only_alt:
    P("\n== P0c PROBE HẠNG THẤP (PCA học trên fold train), adapter TP pool last")


def pca_reducer(r):
    def red(Xa, Xb):
        mu, sd = Xa.mean(0), Xa.std(0) + 1e-4
        Xa_, Xb_ = (Xa - mu) / sd, (Xb - mu) / sd
        q = min(r, *Xa_.shape)   # chỉ chạm trần khi dữ liệu tí hon (kiểm local)
        _, _, V = torch.pca_lowrank(Xa_, q=q, center=False, niter=4)
        return Xa_ @ V[:, :q], Xb_ @ V[:, :q]
    return red


for L in ([] if args.only_alt else LC):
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
if not args.only_alt:
    P("\n== P0d BỎ HẲN SPEAKER 0 (train + test)")
m = SPK != 0
if not args.only_alt:
    P(f"còn {int(m.sum())} câu, fold {sorted(np.unique(FOLD[m]).tolist())} (fold 0 của V1 chỉ có speaker 0)")
n_ok = 0
for L in ([] if args.only_alt else LD):
    a = hidden(args.hs, "adapter", "TP", L)[torch.tensor(m, device=dev)]
    b = hidden(args.hs, "adapter", "TPs", L)[torch.tensor(m, device=dev)]
    oa, ob = cv_probe(a, Y[m], FOLD[m]), cv_probe(b, Y[m], FOLD[m])
    d = f1_ci(Y[m], oa, GRP[m], ob)
    ROWS.append(dict(check="P0d", what="TP-TPs no spk0", layer=L, f1=d[0], lo=d[1], hi=d[2]))
    n_ok += d[1] > 0
    P(f"L{L}: TP {macro_f1(Y[m], oa):.1f} | TPs {macro_f1(Y[m], ob):.1f} | TP-TPs {d[0]:+.2f} [{d[1]:+.2f};{d[2]:+.2f}] -> {verdict(d[1], d[2])}")
if args.only_alt:
    P("(--only_alt: bỏ qua P0c, P0d)")
else:
    P(f"QUYẾT ĐỊNH P0d: {n_ok}/{len(LD)} layer có CI > 0 -> " + ("ĐỨNG VỮNG (>= 2/3)" if n_ok >= 2 else "KHÔNG ĐỨNG VỮNG"))

# ------------------------------------------------------------------ ALT: khuôn đầu vào khác (I1, I3, ...) so với khuôn gốc L1
if args.hs_alt:
    P(f"\n== {ALT}: khuôn đầu vào khác, so với khuôn gốc L1 (adapter; conds {','.join(ALT_CONDS)})")
    # --- mô tả đã đổi bao nhiêu (I1: không đổi; I3: chỉ phần pitch)
    if args.inputs_alt:
        PA = pd.read_csv(Path(args.inputs_alt) / "prosody.csv", dtype={"uid": str, "donor_uid": str},
                         encoding="utf-8-sig").set_index("uid")
        assert set(U0) <= set(PA.index), f"{ALT}: thiếu câu so với L1"
        same = {f: float((PA.loc[U0, f + "_b"].values == PR.loc[U0, f + "_b"].values).mean()) for f in UFEATS}
        P(f"{ALT}: tỉ lệ câu có cùng mức với L1 theo từng đặc trưng: " + ", ".join(f"{k} {v:.2f}" for k, v in same.items()))
        P(f"{ALT}: tỉ lệ câu có dòng mô tả y hệt L1: {(PA.loc[U0, 'desc'].values == PR.loc[U0, 'desc'].values).mean():.2f}")
        Za = np.nan_to_num(PA.loc[U0, [f + "_z" for f in UFEATS]].values.astype(np.float32))
        if not np.allclose(Za, Z):
            # mốc ngoài LLM với đặc trưng mới: chỉ z, và ghép thẳng T + z mới
            Zat = torch.tensor(Za, device=dev)
            za = cv_probe(Zat, Y, FOLD, n_pen=0)
            f, lo, hi = f1_ci(Y, za, GRP)
            d = f1_ci(Y, za, GRP, zo)
            ROWS += [dict(check=ALT, what="z only (alt)", layer=-1, f1=f, lo=lo, hi=hi),
                     dict(check=ALT, what="z(alt)-z(gốc)", layer=-1, f1=d[0], lo=d[1], hi=d[2])]
            P(f"chỉ 5 đặc trưng z ({ALT}): {f:.1f} [{lo:.1f};{hi:.1f}] | so với z gốc {d[0]:+.2f} [{d[1]:+.2f};{d[2]:+.2f}]")
            for L in LP:
                Th = hidden(args.hs, "adapter", "T", L)
                OOF[("T+z_alt", L)] = o = cv_probe(torch.cat([Th, Zat], 1), Y, FOLD, n_pen=Th.shape[1])
                d = f1_ci(Y, o, GRP, OOF[("T+z", L)])
                ROWS += [dict(check=ALT, what="probe T+z(alt)", layer=L, f1=macro_f1(Y, o), lo=np.nan, hi=np.nan),
                         dict(check=ALT, what="(T+z(alt))-(T+z)", layer=L, f1=d[0], lo=d[1], hi=d[2])]
                P(f"L{L}: ghép thẳng T+z({ALT}) {macro_f1(Y, o):.1f} | so với T+z gốc {d[0]:+.2f} [{d[1]:+.2f};{d[2]:+.2f}]")
                del Th
    # --- đầu ra (zero-shot): adapter học trên khuôn gốc, nên đổi khuôn có thể làm đầu ra tụt -> chỉ mô tả
    for cond in ALT_CONDS:
        u, fin = load(args.hs_alt, "adapter", cond, "final")
        if u is None:
            P(f"thiếu {ALT}/{cond}")
            continue
        assert (u == U0).all(), f"{ALT} phải cùng tập câu với L1"
        S4 = to4(fin)
        for kind in ["raw", "bias"]:
            p = S4.argmax(1).numpy() if kind == "raw" else calibrate(S4, Y, FOLD, "bias")
            CAL[(ALT, cond, kind)] = p
            f, lo, hi = f1_ci(Y, p, GRP)
            ROWS.append(dict(check=ALT, what=f"out/{cond}/{kind}", layer=-1, f1=f, lo=lo, hi=hi,
                             pred_dist=json.dumps({c: int((p == i).sum()) for c, i in C2I.items()})))
        g = [macro_f1(Y, CAL[("adapter", cond, k)]) if ("adapter", cond, k) in CAL else float("nan") for k in ["raw", "bias"]]
        P(f"đầu ra {ALT}/{cond}: raw {ROWS[-2]['f1']:.1f} | bias {ROWS[-1]['f1']:.1f}  (gốc: raw {g[0]:.1f} | bias {g[1]:.1f})")
    for kind in ["raw", "bias"]:
        pairs = [("TP", "TPs", f"out {kind} TP-TPs", ALT), ("TP", "TP", f"out {kind} TP({ALT})-TP(gốc)", "adapter"),
                 ("P", "P", f"out {kind} P({ALT})-P(gốc)", "adapter")]
        for c1, c2, name, src2 in pairs:
            if (ALT, c1, kind) in CAL and (src2, c2, kind) in CAL:
                d = f1_ci(Y, CAL[(ALT, c1, kind)], GRP, CAL[(src2, c2, kind)])
                ROWS.append(dict(check=ALT, what=name, layer=-1, f1=d[0], lo=d[1], hi=d[2]))
                P(f"  {name}: {d[0]:+.2f} [{d[1]:+.2f};{d[2]:+.2f}]")
    # --- probe
    for L in LP:
        H = {c: hidden(args.hs_alt, "adapter", c, L) for c in ALT_CONDS}
        oo = {c: cv_probe(H[c], Y, FOLD) for c in ALT_CONDS}
        del H
        for c in ALT_CONDS:
            OOF[(f"{c}_{ALT}", L)] = oo[c]
            ROWS.append(dict(check=ALT, what=f"probe {c}", layer=L, f1=macro_f1(Y, oo[c]), lo=np.nan, hi=np.nan))
        if "P" in ALT_CONDS and ("P", L) not in OOF:
            OOF[("P", L)] = cv_probe(hidden(args.hs, "adapter", "P", L), Y, FOLD)
        comps = [("TP", "probe TP-TPs", oo.get("TPs")),
                 ("TP", f"probe TP({ALT})-TP(gốc)", OOF[("TP", L)]),
                 ("TP", f"probe TP({ALT})-(T+z)", OOF[("T+z", L)]),
                 ("P", f"probe P({ALT})-P(gốc)", OOF.get(("P", L)))]
        msg = [f"L{L}: probe " + " | ".join(f"{c}({ALT}) {macro_f1(Y, oo[c]):.1f}" for c in ALT_CONDS)]
        for c1, name, other in comps:
            if c1 not in oo or other is None:
                continue
            d = f1_ci(Y, oo[c1], GRP, other)
            ROWS.append(dict(check=ALT, what=name, layer=L, f1=d[0], lo=d[1], hi=d[2]))
            msg.append(f"{name.replace('probe ', '')} {d[0]:+.2f} [{d[1]:+.2f};{d[2]:+.2f}]")
        if ("P", L) in OOF:
            msg.append(f"(P gốc {macro_f1(Y, OOF[('P', L)]):.1f})")
        P(" | ".join(msg) + f"  ({(time.time()-t0)/60:.1f}')")
    for name in [f"probe TP({ALT})-TP(gốc)", f"probe P({ALT})-P(gốc)"]:
        r = [x for x in ROWS if x["check"] == ALT and x["what"] == name and x["layer"] == LT]
        if r:
            r = r[0]
            P(f"QUYẾT ĐỊNH {ALT} @L{LT}: {name.replace('probe ', '')} = {r['f1']:+.2f} "
              f"[{r['lo']:+.2f};{r['hi']:+.2f}] -> {verdict(r['lo'], r['hi'])}")

TAG = ALT.lower() if args.only_alt else "p0"   # tên file kết quả: p0_* (P0 + I1) hoặc i3_* (--only_alt)
pd.DataFrame(ROWS).to_csv(OUT / f"{TAG}_table.csv", index=False)

# ------------------------------------------------------------------ hình
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "font.size": 10})
SER = [("T", "#257de0", "o", "T: chỉ lời"), ("TP", "#f47230", "s", "TP: lời + giọng (LLM)"),
       ("T+z", "#ee7fac", "v", "T + 5 đặc trưng (ghép thẳng)"), ("TP+z", "#008a17", "P", "TP + 5 đặc trưng"),
       (f"TP_{ALT}", "#00b894", "^", f"TP khuôn {ALT}"), ("P", "#7f8c8d", "x", "P: chỉ giọng (gốc)"),
       (f"P_{ALT}", "#8e44ad", "D", f"P khuôn {ALT}"), ("T+z_alt", "#c0392b", "<", f"T + 5 đặc trưng {ALT}")]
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
ax.set_title("P0a: LLM so với ghép thẳng lời + đặc trưng giọng" + (f" (+ {ALT})" if args.hs_alt else ""))
ax.legend(frameon=False, fontsize=9, loc="lower right")
fig.tight_layout()
fig.savefig(OUT / ("fig_p0a_fusion.png" if not args.only_alt else f"fig_{TAG}.png"), dpi=150)

P(f"\nXong {TAG.upper()} sau {(time.time()-t0)/60:.1f} phút.")
(OUT / f"{TAG}_report.txt").write_text("\n".join(REP), encoding="utf-8")
print(f"{TAG.upper()} OK")
