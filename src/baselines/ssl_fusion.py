"""P4: probe SSL (đóng băng) + ghép muộn có hiệu chỉnh với LLM — chạy CPU ở máy. Quy tắc: docs/layers/PREREG_P4.md.

Cách chia (giữ đúng 5 fold V1): với fold test k, val = k+1, train = 3 fold còn lại.
  1. Probe SSL: StandardScaler + LogisticRegression(C=0.5, class_weight=balanced) học trên TRAIN -> xác suất trên val và test.
     Chọn (mô hình, layer) theo macro-F1 trung bình trên VAL của 5 fold (không nhìn test).
  2. Hiệu chỉnh LLM: LR trên 4 log-xác suất nhãn của LLM, học trên VAL.
  3. Ghép muộn: LR trên [4 log-xác suất LLM, 4 log-xác suất SSL], học trên VAL.
LLM = preds đã có (gộp 2 seed bằng trung bình xác suất, như aggregate.py).

python src/baselines/ssl_fusion.py --root . --emb results/B/ssl_emb --out results/B/ssl_fusion
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=".")
ap.add_argument("--emb", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--n_boot", type=int, default=2000)
ap.add_argument("--llm", default="TP,TPqwen,T,TPvi,TPsp")
args = ap.parse_args()
R = Path(args.root); P2 = R / "results/P2"; OUT = Path(args.out); OUT.mkdir(parents=True, exist_ok=True)
L = ["happy", "sad", "neutral", "angry"]; K = 4; LI = {l: i for i, l in enumerate(L)}
REP = []


def P(*a):
    s = " ".join(str(x) for x in a); REP.append(s); print(s, flush=True)


RUNS = {"T": (["runs_s42/T", "runs_r2/T_s7"], "T"), "TP": (["runs_s42/TP", "runs_r2/TP_s7"], "TP"),
        "TPvi": (["runs_r2/TPvi_s42", "runs_r2/TPvi_s7"], "TP"), "TPsp": (["runs_r3/TPsp_s42", "runs_r3/TPsp_s7"], "TP"),
        "TPqwen": (["runs_r3/TPqwen_s42", "runs_r3/TPqwen_s7"], "TP")}


def llm(name, split):
    dirs, cond = RUNS[name]; prs, meta = [], None
    for d in dirs:
        parts = []
        for fd in sorted((P2 / d).glob("fold*")):
            info = json.load(open(fd / "DONE.json", encoding="utf-8")); assert info["labels"] == L
            x = pd.read_csv(fd / f"preds_{split}_{cond}.csv", dtype={"uid": str}, encoding="utf-8-sig")
            x["tfold"] = info["test_fold"]; parts.append(x)
        x = pd.concat(parts).sort_values(["tfold", "uid"]).reset_index(drop=True)
        lp = x[[f"s_{l}" for l in L]].values.astype(float)
        p = np.exp(lp - lp.max(1, keepdims=True)); prs.append(p / p.sum(1, keepdims=True))
        meta = x if meta is None else meta
        assert (meta.uid.values == x.uid.values).all()
    return meta[["uid", "speaker_id", "group", "gold", "tfold"]], np.log(np.mean(prs, 0) + 1e-12)


folds = pd.read_csv(R / "results/visec_v0_v2/v1_folds.csv", dtype={"uid": str}, encoding="utf-8-sig").set_index("uid")
emb_dir = Path(args.emb)
uids = (emb_dir / "uids.txt").read_text(encoding="utf-8").split("\n")
pos = {u: i for i, u in enumerate(uids)}
fo = folds.loc[uids, "fold"].astype(int).values
y_all = folds.loc[uids, "emotion"].map(LI).values


def clf():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=3000, class_weight="balanced"))


def f1s(g, p):
    cm = np.bincount(g * K + p, minlength=K * K).reshape(K, K)
    tp = np.diag(cm).astype(float); den = cm.sum(0) + cm.sum(1)
    return np.divide(2 * tp, den, out=np.zeros(K), where=den > 0)


mf1 = lambda g, p: 100 * f1s(g, p).mean()

# ---------- 1. probe SSL, chọn (mô hình, layer) trên VAL
cands = []
for npy in sorted(emb_dir.glob("*.npy")):
    tag = npy.stem; E = np.load(npy).astype(np.float32)
    lay = json.loads((emb_dir / f"layers_{tag}.json").read_text(encoding="utf-8"))["layers"]
    for li, l in enumerate(lay):
        X = E[:, li]
        pv, pt = np.zeros((len(uids), K)), np.zeros((len(uids), K))
        vs = []
        for k in range(5):
            v = (k + 1) % 5; tr = (fo != k) & (fo != v)
            c = clf().fit(X[tr], y_all[tr])
            pv_k = c.predict_proba(X[fo == v]); pt[fo == k] = c.predict_proba(X[fo == k])
            vs.append(mf1(y_all[fo == v], pv_k.argmax(1)))
            pv[fo == v] = np.nan  # val của fold k là fold v; lưu riêng theo k
            np.save(OUT / f"_tmp_{tag}_L{l}_val_k{k}.npy", pv_k)
        cands.append(dict(model=tag, layer=l, val_mf1=float(np.mean(vs)), test_mf1=mf1(y_all, pt.argmax(1))))
        np.save(OUT / f"_tmp_{tag}_L{l}_test.npy", pt)
C = pd.DataFrame(cands).round(2); C.to_csv(OUT / "ssl_layers.csv", index=False); P(C.to_string(index=False))
best = C.sort_values("val_mf1", ascending=False).iloc[0]
P(f"CHỌN theo val: {best.model} layer {best.layer} (val {best.val_mf1}); test của lựa chọn này {best.test_mf1}")
key = f"{best.model}_L{int(best.layer)}"
SSL_TEST = np.load(OUT / f"_tmp_{key}_test.npy")
SSL_VAL = {k: np.load(OUT / f"_tmp_{key}_val_k{k}.npy") for k in range(5)}
for f in OUT.glob("_tmp_*.npy"):
    f.unlink()

# ---------- 2–3. hiệu chỉnh + ghép muộn
meta, _ = llm("T", "test")
idx = np.array([pos[u] for u in meta.uid]); G = meta.gold.map(LI).values; te_f = meta.tfold.values
grp = meta.group.values; spk0 = meta.speaker_id.astype(str).values == "0"
ug = np.unique(grp); gidx = {g: np.where(grp == g)[0] for g in ug}; rng = np.random.default_rng(0)
BOOT = [np.concatenate([gidx[g] for g in rng.choice(ug, len(ug))]) for _ in range(args.n_boot)]
ssl_te = np.log(SSL_TEST[idx] + 1e-9)


def diff_ci(pa, pb, m=None):
    m = np.ones(len(G), bool) if m is None else m
    d0 = mf1(G[m], pa[m]) - mf1(G[m], pb[m]); ds = []
    for b in BOOT:
        b = b[m[b]]; ds.append(mf1(G[b], pa[b]) - mf1(G[b], pb[b]))
    return d0, *np.percentile(ds, [2.5, 97.5])


PRED = {"SSL": SSL_TEST[idx].argmax(1)}
for n in args.llm.split(","):
    mt, lpt = llm(n, "test"); mv, lpv = llm(n, "val")
    assert (mt.uid.values == meta.uid.values).all()
    cal, fus = np.zeros(len(G), int), np.zeros(len(G), int)
    for k in range(5):
        mvk, mtk = mv.tfold.values == k, te_f == k
        yv = mv.gold.map(LI).values[mvk]
        uv = mv.uid.values[mvk]; v = (k + 1) % 5
        order = {u: i for i, u in enumerate(np.array(uids)[fo == v])}
        sv = np.log(SSL_VAL[k][[order[u] for u in uv]] + 1e-9)
        c1 = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced")).fit(lpv[mvk], yv)
        c2 = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced")).fit(np.hstack([lpv[mvk], sv]), yv)
        cal[mtk] = c1.predict(lpt[mtk]); fus[mtk] = c2.predict(np.hstack([lpt[mtk], ssl_te[mtk]]))
    PRED[f"{n}_cal"], PRED[f"{n}+SSL"] = cal, fus

rows = []


def rep(code, a, b):
    d, lo, hi = diff_ci(PRED[a], PRED[b]); d0, lo0, hi0 = diff_ci(PRED[a], PRED[b], ~spk0)
    rows.append(dict(code=code, a=a, b=b, mf1_a=mf1(G, PRED[a]), mf1_b=mf1(G, PRED[b]), diff=d, lo=lo, hi=hi,
                     diff_no_spk0=d0, lo_no_spk0=lo0, hi_no_spk0=hi0))


for n in args.llm.split(","):
    rep("H1" if n == "TPqwen" else ("H1b" if n == "TP" else "mô tả"), f"{n}+SSL", f"{n}_cal")
rep("H2", "T+SSL", "TP_cal")
rep("H3", "SSL", "TP_cal")
rep("F-e", "TPsp+SSL", "TPsp_cal")
T = pd.DataFrame(rows).round(2); T.to_csv(OUT / "contrasts.csv", index=False); P(T.to_string(index=False))
sub = (np.array(pd.read_csv(R / "results/DIAG/per_utt.csv", dtype={"uid": str}, encoding="utf-8-sig").set_index("uid").loc[meta.uid, "text_pred_T"]) == "neutral") & (G != LI["neutral"])
pc = []
for n, p in PRED.items():
    f = 100 * f1s(G, p)
    pc.append(dict(run=n, mf1=f.mean(), **{f"f1_{l}": v for l, v in zip(L, f)}, recall_text_neutral=100 * (p[sub] == G[sub]).mean()))
PC = pd.DataFrame(pc).round(2); PC.to_csv(OUT / "per_class.csv", index=False); P(PC.to_string(index=False))
(OUT / "report.txt").write_text("\n".join(REP), encoding="utf-8")
print("FUSION OK")
