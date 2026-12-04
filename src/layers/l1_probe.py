"""L1-probe: mổ hidden state đã lưu bởi l1_dump_hidden.py. Chạy trên GPU (Kaggle), KHÔNG chạy trên máy cá nhân.

Đầu vào : --hs (thư mục l1_hs, đủ các shard) ; --inputs (l1_inputs: examples.parquet, prosody.csv)
Đầu ra  : --out  probe_f1.csv, contrasts.csv, decode_r2.csv, llm_output.csv, lens_f1.csv, oof_preds.npz,
                 fig_*.png, report.txt
Quy tắc quyết định: xem PREREG_L1.md (khoá trước khi có số). Report in "ĐẠT / KHÔNG ĐẠT" đúng theo đó.

Probe = hồi quy logistic 4 lớp (cân lớp), chuẩn hoá theo fold train, L2 chọn trong {1e-4,1e-3,1e-2,1e-1}
bằng 1 fold train làm validation. CV ngoài = 5 fold của V1 (nhóm theo người nói + audio trùng).
CI 95% = bootstrap theo nhóm (2.000 lần); hiệu số được bootstrap ghép cặp (cùng mẫu nhóm).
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
ap.add_argument("--out", required=True)
ap.add_argument("--n_boot", type=int, default=2000)
ap.add_argument("--quick", action="store_true", help="1 giá trị L2, ít vòng lặp: chỉ để kiểm code")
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
PR = pd.read_csv(Path(args.inputs) / "prosody.csv", dtype={"uid": str, "donor_uid": str}, encoding="utf-8-sig")
HS = Path(args.hs)


# ------------------------------------------------------------------ nạp
def load(variant, cond, what):
    """Ghép các shard, trả (uids, mảng). what in last/text1/text2/desc/lens/final."""
    d = HS / variant / cond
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
    order = np.argsort(U)
    return np.array(U)[order], A[order]


meta = EX.drop_duplicates("uid").set_index("uid")
first_done = sorted(HS.glob("*/*/shard*_DONE.json"))
assert first_done, f"không thấy kết quả dump trong {HS}"
info0 = json.load(open(first_done[0]))
LAYERS = info0["layers"]
P(f"layers {LAYERS}; variants/conds có sẵn: {sorted({(p.parent.parent.name, p.parent.name) for p in first_done})}")


def labels_for(uids):
    m = meta.loc[uids]
    return (np.array([C2I[g] for g in m.gold]), m.fold.values.astype(int), m.group.values, m.speaker_id.values)


# ------------------------------------------------------------------ bootstrap theo nhóm cho macro-F1
def group_counts(y, p, groups):
    """[G, 3, C]: TP, FP, FN theo nhóm."""
    gi = pd.factorize(groups)[0]
    G, C = gi.max() + 1, len(CLASSES)
    out = np.zeros((G, 3, C))
    for c in range(C):
        np.add.at(out[:, 0, c], gi, (p == c) & (y == c))
        np.add.at(out[:, 1, c], gi, (p == c) & (y != c))
        np.add.at(out[:, 2, c], gi, (p != c) & (y == c))
    return out


def f1_from(cnt):  # cnt [..., 3, C]
    tp, fp, fn = cnt[..., 0, :], cnt[..., 1, :], cnt[..., 2, :]
    f1 = np.where(2 * tp + fp + fn > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1e-9), 0)
    return 100 * f1.mean(-1)


_W = {}


def boot_w(groups):
    key = (len(groups), hash(tuple(pd.factorize(groups)[0][:50])))
    if key not in _W:
        G = pd.factorize(groups)[0].max() + 1
        _W[key] = rng.multinomial(G, np.ones(G) / G, size=args.n_boot).astype(float)
    return _W[key]


def f1_ci(y, p, groups, p2=None):
    """macro-F1 điểm + CI; nếu có p2: hiệu (p - p2) + CI ghép cặp."""
    W = boot_w(groups)
    c1 = group_counts(y, p, groups)
    b1 = f1_from(np.einsum("bg,gkc->bkc", W, c1))
    pt1 = f1_from(c1.sum(0))
    if p2 is None:
        return pt1, *np.percentile(b1, [2.5, 97.5])
    c2 = group_counts(y, p2, groups)
    b2 = f1_from(np.einsum("bg,gkc->bkc", W, c2))
    d = b1 - b2
    return pt1 - f1_from(c2.sum(0)), *np.percentile(d, [2.5, 97.5])


def macro_f1(y, p):
    return f1_from(group_counts(y, p, np.zeros(len(y))).sum(0))


# ------------------------------------------------------------------ probe logistic trên GPU
def fit_predict(Xtr, ytr, Xte, lam):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-4
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    C = len(CLASSES)
    cw = torch.bincount(ytr, minlength=C).float()
    cw = (cw.sum() / (C * cw.clamp(min=1))).to(Xtr.device)
    W = torch.zeros(Xtr.shape[1], C, device=Xtr.device, requires_grad=True)
    b = torch.zeros(C, device=Xtr.device, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1, max_iter=ITERS, history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(Xtr @ W + b, ytr, weight=cw) + lam * (W ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        return (Xte @ W + b).argmax(1).cpu().numpy()


def cv_probe(X, y, fold):
    """X: torch [n,d] trên GPU. Trả dự đoán OOF + L2 đã chọn mỗi fold."""
    yt = torch.tensor(y, device=X.device)
    oof, lams = np.zeros(len(y), int), []
    for f in range(5):
        te, tr = fold == f, fold != f
        vf = (f + 1) % 5
        itr, iva = tr & (fold != vf), fold == vf
        best = LAMS[0]
        if len(LAMS) > 1:
            sc = [macro_f1(y[iva], fit_predict(X[itr], yt[itr], X[iva], l)) for l in LAMS]
            best = LAMS[int(np.argmax(sc))]
        lams.append(best)
        oof[te] = fit_predict(X[tr], yt[tr], X[te], best)
    return oof, lams


def ridge_cv(X, Y, fold):
    """Giải mã đặc trưng giọng (z) từ hidden: ridge, chọn lam bằng 1 fold train. Trả R2 OOF mỗi cột."""
    ok = torch.isfinite(Y).all(1)
    X, Y, fold = X[ok], Y[ok], fold[ok.cpu().numpy()]
    pred = torch.zeros_like(Y)
    for f in range(5):
        te, tr = fold == f, fold != f
        vf = (f + 1) % 5
        itr, iva = tr & (fold != vf), fold == vf

        def solve(a, bm, lam):
            mu, sd = X[a].mean(0), X[a].std(0) + 1e-4
            ym = Y[a].mean(0)
            Xa = (X[a] - mu) / sd
            A = Xa.T @ Xa + lam * torch.eye(X.shape[1], device=X.device)
            Wt = torch.linalg.solve(A, Xa.T @ (Y[a] - ym))
            return ((X[bm] - mu) / sd) @ Wt + ym

        lams = [1e2] if args.quick else [1e1, 1e2, 1e3, 1e4]
        err = [((solve(itr, iva, l) - Y[iva]) ** 2).mean().item() for l in lams]
        pred[te] = solve(tr, te, lams[int(np.argmin(err))])
    r2 = 1 - ((pred - Y) ** 2).mean(0) / Y.var(0)
    return r2.cpu().numpy()


# ------------------------------------------------------------------ 1) đầu ra LLM thật (zero-shot trên tiếng Việt)
def to4(s):
    return np.where(s == "excited", "happy", s)


rows_llm, rows_lens, PRED = [], [], {}
for variant in ["adapter", "base"]:
    for cond in ["T", "TP", "TPs", "P"]:
        u, fin = load(variant, cond, "final")
        if u is None:
            continue
        y, fold, grp, spk = labels_for(u)
        pred5 = np.array(LABELS)[np.asarray(fin).argmax(1)]
        p = np.array([C2I[x] for x in to4(pred5)])
        PRED[(variant, cond)] = (u, y, p, grp, spk)
        f, lo, hi = f1_ci(y, p, grp)
        rows_llm.append(dict(variant=variant, cond=cond, n=len(y), macroF1=f, lo=lo, hi=hi,
                             **{f"pred_{k}": int((pred5 == k).sum()) for k in LABELS}))
        _, lens = load(variant, cond, "lens")
        for li, L in enumerate(LAYERS):
            pl = np.array([C2I[x] for x in to4(np.array(LABELS)[np.asarray(lens[:, li]).argmax(1)])])
            rows_lens.append(dict(variant=variant, cond=cond, layer=L, macroF1=macro_f1(y, pl)))
LLM = pd.DataFrame(rows_llm)
LLM.to_csv(OUT / "llm_output.csv", index=False)
pd.DataFrame(rows_lens).to_csv(OUT / "lens_f1.csv", index=False)
P("\n== Đầu ra LLM (đọc điểm nhãn, excited gộp vào happy), macro-F1 4 lớp [CI 95%]\n" + LLM.round(1).to_string(index=False))
llm_contr = []
for variant in ["adapter", "base"]:
    for a, b in [("TP", "TPs"), ("TP", "T"), ("P", "T")]:
        if (variant, a) in PRED and (variant, b) in PRED:
            ua, y, pa, g, _ = PRED[(variant, a)]
            ub, _, pb, _, _ = PRED[(variant, b)]
            assert (ua == ub).all()
            d, lo, hi = f1_ci(y, pa, g, pb)
            llm_contr.append(dict(variant=variant, contrast=f"{a}-{b}", delta=d, lo=lo, hi=hi))
P("\n== Hiệu ở đầu ra LLM\n" + pd.DataFrame(llm_contr).round(2).to_string(index=False))

# ------------------------------------------------------------------ 2) probe theo layer
t0 = time.time()
rows, OOF = [], {}
plan = [("adapter", c, p) for c, ps in [("T", ["last", "text1", "text2"]), ("TP", ["last", "text2", "desc"]),
                                       ("TPs", ["last", "text2", "desc"]), ("P", ["last", "desc"])] for p in ps]
plan += [("base", c, "last") for c in ["T", "TP", "TPs", "P"]]
for variant, cond, pool in plan:
    u, A = load(variant, cond, pool)
    if u is None:
        P(f"(thiếu {variant}/{cond}/{pool})")
        continue
    y, fold, grp, spk = labels_for(u)
    for li, L in enumerate(LAYERS):
        X = torch.tensor(np.asarray(A[:, li], np.float32), device=dev)
        oof, lams = cv_probe(X, y, fold)
        OOF[(variant, cond, pool, L)] = oof
        f, lo, hi = f1_ci(y, oof, grp)
        rows.append(dict(variant=variant, cond=cond, pool=pool, layer=L, macroF1=f, lo=lo, hi=hi,
                         acc=100 * (oof == y).mean(), lam=float(np.median(lams))))
        del X
    P(f"probe {variant}/{cond}/{pool}: " + " ".join(f"L{r['layer']}={r['macroF1']:.1f}" for r in rows[-len(LAYERS):])
      + f"  ({(time.time()-t0)/60:.1f} phút)")
PF = pd.DataFrame(rows)
PF.to_csv(OUT / "probe_f1.csv", index=False)
UREF, YREF, GREF, SREF = None, None, None, None
for (variant, cond, pool, L), o in OOF.items():
    UREF = load(variant, cond, pool)[0]
    YREF, _, GREF, SREF = labels_for(UREF)
    break
np.savez_compressed(OUT / "oof_preds.npz", uids=UREF, y=YREF,
                    **{f"{v}|{c}|{p}|{L}": o for (v, c, p, L), o in OOF.items()})


# ------------------------------------------------------------------ 3) hiệu khoá trước (PREREG_L1.md)
def diff(k1, k2, mask=None):
    m = np.ones(len(YREF), bool) if mask is None else mask
    return f1_ci(YREF[m], OOF[k1][m], GREF[m], OOF[k2][m])


def ddiff(a1, a2, b1, b2):
    """[(a1 - a2) - (b1 - b2)] với bootstrap ghép cặp."""
    W = boot_w(GREF)
    cs = [group_counts(YREF, OOF[k], GREF) for k in (a1, a2, b1, b2)]
    bs = [f1_from(np.einsum("bg,gkc->bkc", W, c)) for c in cs]
    pt = [f1_from(c.sum(0)) for c in cs]
    d = (bs[0] - bs[1]) - (bs[2] - bs[3])
    return (pt[0] - pt[1]) - (pt[2] - pt[3]), *np.percentile(d, [2.5, 97.5])


CR = []
A = "adapter"
no0 = SREF != 0
for L in LAYERS:
    for name, k1, k2 in [("H1 TP-TPs", (A, "TP", "last", L), (A, "TPs", "last", L)),
                         ("H1b TP-T", (A, "TP", "last", L), (A, "T", "last", L)),
                         ("H1-text2 TP-TPs", (A, "TP", "text2", L), (A, "TPs", "text2", L)),
                         ("base TP-TPs", ("base", "TP", "last", L), ("base", "TPs", "last", L))]:
        if k1 in OOF and k2 in OOF:
            d, lo, hi = diff(k1, k2)
            d0, lo0, hi0 = diff(k1, k2, no0)
            CR.append(dict(contrast=name, layer=L, delta=d, lo=lo, hi=hi, delta_no_spk0=d0, lo_no_spk0=lo0, hi_no_spk0=hi0))
CR = pd.DataFrame(CR)
CR.to_csv(OUT / "contrasts.csv", index=False)
P("\n== Hiệu probe (pool=last), điểm macro-F1 [CI 95%]\n" + CR.round(2).to_string(index=False))


def verdict(lo, hi):
    return "ĐẠT" if lo > 0 else ("NGƯỢC" if hi < 0 else "KHÔNG ĐẠT (CI chứa 0)")


P("\n== QUYẾT ĐỊNH THEO PREREG_L1.md")
for L in (4, 16, 32):
    r = CR[(CR.contrast == "H1 TP-TPs") & (CR.layer == L)]
    if len(r):
        r = r.iloc[0]
        P(f"H1 @L{L}: TP-TPs = {r.delta:+.2f} [{r.lo:+.2f}; {r.hi:+.2f}] -> {verdict(r.lo, r.hi)}")
k = lambda c, L: (A, c, "last", L)
if all(x in OOF for x in [k("TP", 16), k("TPs", 16), k("TP", 32), k("TPs", 32)]):
    d, lo, hi = ddiff(k("TP", 16), k("TPs", 16), k("TP", 32), k("TPs", 32))
    P(f"H2 mất ở cuối: (TP-TPs)@16 - (TP-TPs)@32 = {d:+.2f} [{lo:+.2f}; {hi:+.2f}] -> {verdict(lo, hi)}")
if ("adapter", "TP") in PRED and k("TP", 32) in OOF:
    ua, y, pl, g, _ = PRED[("adapter", "TP")]
    assert (ua == UREF).all()
    d, lo, hi = f1_ci(y, OOF[k("TP", 32)], g, pl)
    P(f"H4 khoảng hở đọc ra: probe@32(TP) - đầu ra LLM(TP) = {d:+.2f} [{lo:+.2f}; {hi:+.2f}] -> {verdict(lo, hi)}")

# ------------------------------------------------------------------ 4) giải mã đặc trưng giọng
prz = PR.set_index("uid")
DR = []
for cond, pool in [("TP", "desc"), ("TP", "last"), ("TPs", "desc"), ("TPs", "last"), ("T", "last"), ("P", "desc")]:
    u, Arr = load(A, cond, pool)
    if u is None:
        continue
    _, fold, _, _ = labels_for(u)
    targets = {"own": prz.loc[u, [f + "_z" for f in UFEATS]].values}
    if cond == "TPs":
        targets["shown(donor)"] = prz.loc[u, ["donor_" + f + "_z" for f in UFEATS]].values
    for tname, Yv in targets.items():
        Yt = torch.tensor(Yv.astype(np.float32), device=dev)
        for li, L in enumerate(LAYERS):
            X = torch.tensor(np.asarray(Arr[:, li], np.float32), device=dev)
            r2 = ridge_cv(X, Yt, fold)
            DR.append(dict(cond=cond, pool=pool, target=tname, layer=L, r2_mean=float(np.mean(r2)),
                           **{f"r2_{f}": float(v) for f, v in zip(UFEATS, r2)}))
DR = pd.DataFrame(DR)
DR.to_csv(OUT / "decode_r2.csv", index=False)
if len(DR):
    P("\n== Giải mã đặc trưng giọng (R2 trung bình 5 đặc trưng)\n" +
      DR.pivot_table(index=["cond", "pool", "target"], columns="layer", values="r2_mean").round(2).to_string())
    r = DR[(DR.cond == "TP") & (DR.pool == "desc") & (DR.target == "own") & (DR.layer == 16)]
    if len(r):
        P(f"H3 mô hình đọc được dòng mô tả: R2(TP, desc, L16) = {r.r2_mean.iloc[0]:.2f} -> "
          + ("ĐẠT (> 0.5)" if r.r2_mean.iloc[0] > 0.5 else "KHÔNG ĐẠT (<= 0.5)"))

# ------------------------------------------------------------------ 5) hình
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COL = {"T": "#257de0", "TP": "#f47230", "TPs": "#00b894", "P": "#f2a600"}  # 4 ô đầu bảng màu mặc định, thứ tự cố định
MK = {"T": "o", "TP": "s", "TPs": "^", "P": "D"}
NAME = {"T": "T: chỉ lời", "TP": "TP: lời + giọng thật", "TPs": "TPs: lời + giọng xáo", "P": "P: chỉ giọng"}
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "font.size": 10})
chance = 100 * pd.Series(YREF).value_counts(normalize=True).max() if YREF is not None else None


def curve(ax, sub, c):
    sub = sub.sort_values("layer")
    ax.fill_between(sub.layer, sub.lo, sub.hi, color=COL[c], alpha=0.15, linewidth=0)
    ax.plot(sub.layer, sub.macroF1, color=COL[c], lw=2, marker=MK[c], ms=8, label=NAME[c])
    ax.annotate(c, (sub.layer.iloc[-1], sub.macroF1.iloc[-1]), xytext=(6, 0), textcoords="offset points",
                va="center", color="#333333")


pools = ["last", "text2", "desc"]
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
for ax, pool in zip(axes, pools):
    for c in ["T", "TP", "TPs", "P"]:
        s = PF[(PF.variant == "adapter") & (PF.cond == c) & (PF.pool == pool)]
        if len(s):
            curve(ax, s, c)
    ax.set_title(f"adapter fold_5 — pool = {pool}")
    ax.set_xlabel("layer")
    ax.set_xticks(LAYERS)
axes[0].set_ylabel("macro-F1 probe 4 lớp (%)")
axes[0].legend(loc="lower right", frameon=False)
fig.tight_layout()
fig.savefig(OUT / "fig_probe_adapter.png", dpi=150)

fig, ax = plt.subplots(figsize=(7, 4.2))
for name, c in [("H1 TP-TPs", "TP"), ("H1b TP-T", "T")]:
    s = CR[CR.contrast == name].sort_values("layer")
    if len(s):
        ax.fill_between(s.layer, s.lo, s.hi, color=COL[c], alpha=0.15, linewidth=0)
        ax.plot(s.layer, s.delta, color=COL[c], lw=2, marker=MK[c], ms=8, label=name)
ax.axhline(0, color="#999999", lw=1)
ax.set_xlabel("layer")
ax.set_xticks(LAYERS)
ax.set_ylabel("hiệu macro-F1 (điểm)")
ax.set_title("Phần đóng góp của giọng theo layer (probe, pool = last)")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(OUT / "fig_delta_voice.png", dpi=150)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for ax, v in zip(axes, ["base", "adapter"]):
    for c in ["T", "TP", "TPs", "P"]:
        s = PF[(PF.variant == v) & (PF.cond == c) & (PF.pool == "last")]
        if len(s):
            curve(ax, s, c)
    ax.set_title(f"{v} — pool = last")
    ax.set_xlabel("layer")
    ax.set_xticks(LAYERS)
axes[0].set_ylabel("macro-F1 probe 4 lớp (%)")
axes[0].legend(loc="lower right", frameon=False)
fig.tight_layout()
fig.savefig(OUT / "fig_base_vs_adapter.png", dpi=150)

LN = pd.read_csv(OUT / "lens_f1.csv")
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for ax, v in zip(axes, ["base", "adapter"]):
    for c in ["T", "TP", "TPs", "P"]:
        s = LN[(LN.variant == v) & (LN.cond == c)].sort_values("layer")
        if len(s):
            ax.plot(s.layer, s.macroF1, color=COL[c], lw=2, marker=MK[c], ms=8, label=NAME[c])
    ax.set_title(f"logit lens — {v}")
    ax.set_xlabel("layer")
    ax.set_xticks(LAYERS)
axes[0].set_ylabel("macro-F1 đọc thẳng nhãn (%)")
axes[0].legend(frameon=False)
fig.tight_layout()
fig.savefig(OUT / "fig_logit_lens.png", dpi=150)

if len(DR):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for (cond, pool, tname), s in DR.groupby(["cond", "pool", "target"]):
        if pool != "desc" and cond != "T":
            continue
        s = s.sort_values("layer")
        ax.plot(s.layer, s.r2_mean, lw=2, marker=MK[cond], ms=8, color=COL[cond],
                linestyle="--" if tname != "own" else "-", label=f"{cond}/{pool} → {tname}")
    ax.set_xlabel("layer")
    ax.set_xticks(LAYERS)
    ax.set_ylabel("R² giải mã 5 đặc trưng giọng")
    ax.set_title("Mô hình có giữ nội dung dòng mô tả giọng không?")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig_decode.png", dpi=150)

P(f"\nXong probe sau {(time.time()-t0)/60:.1f} phút. Mức đoán lớp đông nhất: {chance:.1f}% acc.")
(OUT / "report.txt").write_text("\n".join(REP), encoding="utf-8")
print("PROBE OK")
