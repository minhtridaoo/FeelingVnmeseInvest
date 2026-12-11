"""Chẩn đoán lỗi + bộ lọc rẻ trước PREREG_P4 (09/12/2026). Chỉ dùng preds/điểm đã có, chạy CPU.

python src/analysis/diagnose_p4.py --root . --out results/DIAG
Ngưỡng của bộ lọc: docs/layers/NGUONG_LOC_P4_2026-12-09.md (khoá trước khi chạy).
"""
import argparse, json, re
from pathlib import Path
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=".")
ap.add_argument("--out", default="results/DIAG")
ap.add_argument("--n_boot", type=int, default=2000)
args = ap.parse_args()
R = Path(args.root); OUT = R / args.out; OUT.mkdir(parents=True, exist_ok=True)
P2 = R / "results/P2"
L = ["happy", "sad", "neutral", "angry"]; K = 4
REP = []


def P(*a):
    s = " ".join(str(x) for x in a); REP.append(s); print(s, flush=True)


RUNS = {  # tên: (2 thư mục seed, điều kiện test)
    "T": (["runs_s42/T", "runs_r2/T_s7"], "T"),
    "TP": (["runs_s42/TP", "runs_r2/TP_s7"], "TP"),
    "TP:T": (["runs_s42/TP", "runs_r2/TP_s7"], "T"),
    "TPI3": (["runs_s42/TPI3", "runs_r2/TPI3_s7"], "TP"),
    "TPI2": (["runs_r2/TPI2_s42", "runs_r2/TPI2_s7"], "TP"),
    "TPinit": (["runs_r2/TPinit_s42", "runs_r2/TPinit_s7"], "TP"),
    "TPvi": (["runs_r2/TPvi_s42", "runs_r2/TPvi_s7"], "TP"),
    "TPvi:T": (["runs_r2/TPvi_s42", "runs_r2/TPvi_s7"], "T"),
    "TV": (["runs_r3/TV_s42", "runs_r3/TV_s7"], "TP"),
    "TPV": (["runs_r3/TPV_s42", "runs_r3/TPV_s7"], "TP"),
    "TPsp": (["runs_r3/TPsp_s42", "runs_r3/TPsp_s7"], "TP"),
    "TPsp:T": (["runs_r3/TPsp_s42", "runs_r3/TPsp_s7"], "T"),
    "TPqwen": (["runs_r3/TPqwen_s42", "runs_r3/TPqwen_s7"], "TP"),
    "TPqwen:T": (["runs_r3/TPqwen_s42", "runs_r3/TPqwen_s7"], "T"),
}


def greedy(logp, sm):
    isA = np.array([sm.get(l, ["A"])[0] == "A" for l in L])
    pr = np.exp(logp); pB = np.where(isA, 0.0, pr)
    a_best = np.where(isA, pr, -np.inf).argmax(1)
    return np.where(pB.max(1) > 1.0 - pB.sum(1), pB.argmax(1), a_best)


def load_seed(d, cond, split):
    parts, sm = [], None
    for fd in sorted((P2 / d).glob("fold*")):
        info = json.load(open(fd / "DONE.json", encoding="utf-8"))
        assert info["labels"] == L
        sm = info.get("score_map", {})
        x = pd.read_csv(fd / f"preds_{split}_{cond}.csv", dtype={"uid": str}, encoding="utf-8-sig")
        x["fold"] = info["test_fold"] if split == "test" else info["val_fold"]
        x["tfold"] = info["test_fold"]
        parts.append(x)
    x = pd.concat(parts).sort_values(["tfold", "uid"]).reset_index(drop=True)
    lp = x[[f"s_{l}" for l in L]].values.astype(float)
    lp = lp - np.log(np.exp(lp - lp.max(1, keepdims=True)).sum(1, keepdims=True)) - lp.max(1, keepdims=True)
    return x[["uid", "speaker_id", "group", "gold", "fold", "tfold"]], lp, sm


def load(name, split="test"):
    dirs, cond = RUNS[name]
    seeds = [load_seed(d, cond, split) for d in dirs]
    meta = seeds[0][0]
    for m, _, _ in seeds[1:]:
        assert (m.uid.values == meta.uid.values).all()
    pr = np.mean([np.exp(lp) for _, lp, _ in seeds], 0)
    return dict(meta=meta, lp=np.log(pr), sm=seeds[0][2], seeds=[lp for _, lp, _ in seeds])


def f1s(g, p):
    cm = np.bincount(g * K + p, minlength=K * K).reshape(K, K)
    tp = np.diag(cm).astype(float); den = cm.sum(0) + cm.sum(1)
    return np.divide(2 * tp, den, out=np.zeros(K), where=den > 0), cm


def mf1(g, p):
    return 100 * f1s(g, p)[0].mean()


LI = {l: i for i, l in enumerate(L)}
TE = {n: load(n) for n in RUNS}
meta = TE["T"]["meta"]
for n, d in TE.items():
    assert (d["meta"].uid.values == meta.uid.values).all(), n
G = meta.gold.map(LI).values
grp = meta.group.values
spk0 = meta.speaker_id.astype(str).values == "0"
PRED = {n: greedy(d["lp"], d["sm"]) for n, d in TE.items()}

ug = np.unique(grp); gidx = {g: np.where(grp == g)[0] for g in ug}
rng = np.random.default_rng(0)
BOOT = [np.concatenate([gidx[g] for g in rng.choice(ug, len(ug))]) for _ in range(args.n_boot)]


def diff_ci(pa, pb, mask=None):
    """hiệu macro-F1 (a − b), CI bootstrap theo group; mask = tập con (ví dụ bỏ speaker 0)."""
    m = np.ones(len(G), bool) if mask is None else mask
    d0 = mf1(G[m], pa[m]) - mf1(G[m], pb[m])
    ds = []
    for b in BOOT:
        b = b[m[b]]
        ds.append(mf1(G[b], pa[b]) - mf1(G[b], pb[b]))
    lo, hi = np.percentile(ds, [2.5, 97.5])
    return d0, lo, hi


# ============ 1. F1 theo lớp + ma trận nhầm
P("=== 1. macro-F1 / F1 từng lớp (greedy, gộp 2 seed như aggregate.py) ===")
rows = []
for n in RUNS:
    f, cm = f1s(G, PRED[n])
    single = [mf1(G, greedy(lp, TE[n]["sm"])) for lp in TE[n]["seeds"]]
    rows.append(dict(run=n, mf1=100 * f.mean(), **{f"f1_{l}": 100 * v for l, v in zip(L, f)},
                     **{f"pred%_{l}": 100 * (PRED[n] == i).mean() for i, l in enumerate(L)},
                     mf1_seed42=single[0], mf1_seed7=single[1]))
    pd.DataFrame(cm, index=[f"gold_{l}" for l in L], columns=[f"pred_{l}" for l in L]).to_csv(OUT / f"cm_{n.replace(':', '_')}.csv")
T1 = pd.DataFrame(rows).round(2); T1.to_csv(OUT / "per_class_f1.csv", index=False); P(T1.to_string(index=False))
P(f"phân bố nhãn vàng %: { {l: round(100 * (G == i).mean(), 1) for i, l in enumerate(L)} }")

# ============ 2. sửa / làm hỏng so với T
PR = pd.read_csv(R / "results/DIAG/prosody_9feat.csv", dtype={"uid": str}, encoding="utf-8-sig").set_index("uid").loc[meta.uid]
Z5 = ["u_f0_mean_z", "u_f0_std_z", "u_int_mean_z", "u_int_std_z", "u_rate_z"]
Z9 = Z5 + ["u_f0_range_z", "u_f0_end_z", "u_voiced_z", "u_hnr_z"]
sal = np.sqrt((np.nan_to_num(PR[Z5].values) ** 2).mean(1))  # độ "nổi" của giọng
nsyl = PR.n_syl.values
asr = {}
for line in open(R / "results/visec_v0_v2/asr_orig.jsonl", encoding="utf-8"):
    j = json.loads(line); asr[j["uid"]] = j
flat = {}
for line in open(R / "results/visec_v0_v2/asr_flat.jsonl", encoding="utf-8"):
    j = json.loads(line); flat[j["uid"]] = j


def cer(a, b):
    a, b = a.split(), b.split()
    dp = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, len(b) + 1):
            cur = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
            prev = cur
    return dp[-1] / max(len(a), 1)


norm = lambda s: re.sub(r"[^\w\s]", " ", s.lower()).strip()
halluc = np.array([norm(asr[u]["raw_text"]) != norm(asr[u]["text"]) or bool(asr[u].get("loop")) for u in meta.uid])
inst = np.array([cer(norm(asr[u]["text"]), norm(flat[u]["text"])) if u in flat else np.nan for u in meta.uid])
feat = pd.DataFrame(dict(uid=meta.uid, gold=meta.gold, speaker0=spk0, n_syl=nsyl, prosody_salience=sal,
                         asr_halluc=halluc, asr_flat_wer=inst, text_pred_T=np.array(L)[PRED["T"]]))
for n in RUNS:
    feat[f"ok_{n}"] = PRED[n] == G
feat.to_csv(OUT / "per_utt.csv", index=False, encoding="utf-8-sig")

P("\n=== 2. sửa / làm hỏng so với T (mô hình chỉ lời) ===")
okT = PRED["T"] == G
rows = []
for n in ["TP", "TPvi", "TPV", "TPsp", "TPqwen", "TV"]:
    okX = PRED[n] == G
    fix, brk = ~okT & okX, okT & ~okX
    r = dict(run=n, fix=int(fix.sum()), break_=int(brk.sum()), net=int(fix.sum() - brk.sum()))
    for nm, v in [("n_syl", nsyl), ("salience", sal)]:
        r[f"{nm}_fix"] = np.nanmean(v[fix]); r[f"{nm}_break"] = np.nanmean(v[brk]); r[f"{nm}_all"] = np.nanmean(v)
    for i, l in enumerate(L):
        r[f"fix_{l}"] = int((fix & (G == i)).sum()); r[f"break_{l}"] = int((brk & (G == i)).sum())
    rows.append(r)
T2 = pd.DataFrame(rows).round(3); T2.to_csv(OUT / "fix_break_vs_T.csv", index=False); P(T2.to_string(index=False))

# "lời trung tính, giọng có cảm xúc": T đoán neutral nhưng nhãn vàng khác neutral
sub = (PRED["T"] == LI["neutral"]) & (G != LI["neutral"])
P(f"\nTập 'lời trung tính nhưng có cảm xúc' (T đoán neutral, vàng ≠ neutral): {sub.sum()} câu = {100*sub.mean():.1f}% toàn bộ; "
  f"= {100*sub.sum()/(G!=LI['neutral']).sum():.1f}% số câu có cảm xúc")
rows = []
for n in ["TP", "TPvi", "TPV", "TPsp", "TPqwen", "TV"]:
    rows.append(dict(run=n, recall_on_subset=100 * (PRED[n][sub] == G[sub]).mean(),
                     still_neutral=100 * (PRED[n][sub] == LI["neutral"]).mean()))
T2b = pd.DataFrame(rows).round(1); T2b.to_csv(OUT / "text_neutral_subset.csv", index=False); P(T2b.to_string(index=False))

# ============ 3. theo nhóm: độ dài, ASR, độ nổi của giọng, speaker 0
P("\n=== 3. macro-F1 theo nhóm câu ===")
bins = {
    "n_syl<=5": nsyl <= 5, "n_syl 6-10": (nsyl > 5) & (nsyl <= 10), "n_syl>10": nsyl > 10,
    "ASR ảo giác (raw≠clean)": halluc, "ASR sạch": ~halluc,
    "ASR lệch khi làm phẳng F0 >0,3": inst > 0.3, "ASR ổn định (<=0,3)": inst <= 0.3,
    "giọng nổi (top 1/3)": sal >= np.nanpercentile(sal, 66.7), "giọng phẳng (đáy 1/3)": sal <= np.nanpercentile(sal, 33.3),
    "speaker 0": spk0, "bỏ speaker 0": ~spk0,
}
rows = []
for b, m in bins.items():
    r = dict(nhom=b, n=int(m.sum()))
    for n in ["T", "TP", "TPvi", "TPsp", "TPV"]:
        r[n] = mf1(G[m], PRED[n][m])
    r["TP−T"] = r["TP"] - r["T"]; r["TPsp−T"] = r["TPsp"] - r["T"]
    rows.append(r)
T3 = pd.DataFrame(rows).round(2); T3.to_csv(OUT / "by_group.csv", index=False); P(T3.to_string(index=False))

# ============ 4. ổn định: fold, seed
P("\n=== 4. ổn định theo fold và seed ===")
rows = []
for n in ["T", "TP", "TPvi", "TPsp", "TPV", "TV", "TPqwen"]:
    s = [greedy(lp, TE[n]["sm"]) for lp in TE[n]["seeds"]]
    agree = 100 * (s[0] == s[1]).mean()
    for k in range(5):
        m = meta.tfold.values == k
        rows.append(dict(run=n, fold=k, n=int(m.sum()), mf1_s42=mf1(G[m], s[0][m]), mf1_s7=mf1(G[m], s[1][m]),
                         mf1_ens=mf1(G[m], PRED[n][m]), seed_agree_pct=agree))
T4 = pd.DataFrame(rows).round(2); T4.to_csv(OUT / "by_fold_seed.csv", index=False)
S4 = T4.groupby("run").agg(seed_agree=("seed_agree_pct", "first"),
                           fold_sd_ens=("mf1_ens", "std"),
                           mean_abs_seed_gap=("mf1_s42", lambda s: np.nan)).reset_index()
gap = T4.assign(g=(T4.mf1_s42 - T4.mf1_s7).abs()).groupby("run").g.mean()
S4["mean_abs_seed_gap_per_fold"] = S4.run.map(gap)
pooled_gap = {n: abs(mf1(G, greedy(TE[n]["seeds"][0], TE[n]["sm"])) - mf1(G, greedy(TE[n]["seeds"][1], TE[n]["sm"]))) for n in S4.run}
S4["seed_gap_pooled"] = S4.run.map(pooled_gap)
S4 = S4.drop(columns="mean_abs_seed_gap").round(2); S4.to_csv(OUT / "stability_summary.csv", index=False); P(S4.to_string(index=False))
# ensemble 2 seed so với trung bình mô hình đơn
rows = []
for n in RUNS:
    single = np.mean([mf1(G, greedy(lp, TE[n]["sm"])) for lp in TE[n]["seeds"]])
    rows.append(dict(run=n, ensemble_2seed=mf1(G, PRED[n]), mean_single_seed=single, ens_gain=mf1(G, PRED[n]) - single))
T4b = pd.DataFrame(rows).round(2); T4b.to_csv(OUT / "ensemble_vs_single.csv", index=False); P(T4b.to_string(index=False))

# ============ 5. BỘ LỌC RẺ (ngưỡng: docs/layers/NGUONG_LOC_P4_2026-12-09.md)
P("\n=== 5. Bộ lọc rẻ (học trên val fold k+1, áp lên test fold k) ===")
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

VA = {n: load(n, "val") for n in ["T", "TP", "TPvi", "TPsp"]}
PRv = pd.read_csv(R / "results/DIAG/prosody_9feat.csv", dtype={"uid": str}, encoding="utf-8-sig").set_index("uid")


def zfeat(uids):
    return np.nan_to_num(PRv.loc[uids, Z9].values.astype(float))


def fit_apply(Xva, yva, Xte, folds_te, folds_va_of):
    """mỗi fold test k: học trên các dòng val có tfold == k."""
    pred = np.zeros(len(Xte), int)
    for k in range(5):
        mtr, mte = folds_va_of == k, folds_te == k
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced"))
        clf.fit(Xva[mtr], yva[mtr]); pred[mte] = clf.predict(Xte[mte])
    return pred


res = []


def report(code, name, pa, base_name, pb, thr):
    d, lo, hi = diff_ci(pa, pb); d0, lo0, hi0 = diff_ci(pa, pb, ~spk0)
    ok = (thr is not None) and d >= thr and lo > 0 and d0 > 0
    res.append(dict(code=code, test=name, vs=base_name, mf1=mf1(G, pa), base_mf1=mf1(G, pb), diff=d, lo=lo, hi=hi,
                    diff_no_spk0=d0, lo_no_spk0=lo0, hi_no_spk0=hi0, threshold=thr, PASS=ok if thr is not None else "mô tả"))


te_f = meta.tfold.values
for base in ["T", "TPvi", "TPsp"]:
    v = VA[base]; vm = v["meta"]
    Xva = np.hstack([v["lp"], zfeat(vm.uid)]); yva = vm.gold.map(LI).values
    Xte = np.hstack([TE[base]["lp"], zfeat(meta.uid)])
    p = fit_apply(Xva, yva, Xte, te_f, vm.tfold.values)
    report("F-a", f"ghép muộn {base} + 9 z", p, base, PRED[base], 1.0)
    if base == "T":
        report("F-a", "ghép muộn T + 9 z", p, "TP (LLM trong ngữ cảnh)", PRED["TP"], None)
# F-d: chỉ giọng
v = VA["T"]; vm = v["meta"]
p_pros = fit_apply(zfeat(vm.uid), vm.gold.map(LI).values, zfeat(meta.uid), te_f, vm.tfold.values)
report("F-d", "LR chỉ 9 z (học trên val)", p_pros, "T", PRED["T"], None)
report("F-d", "LR chỉ 9 z (học trên val)", p_pros, "TP", PRED["TP"], None)
# F-b: bias theo lớp dò trên val
grid = np.linspace(-2, 2, 21)
for base in ["TP", "TPvi", "TPsp"]:
    v = VA[base]; vm = v["meta"]; yv = vm.gold.map(LI).values
    pred = np.zeros(len(G), int)
    for k in range(5):
        mv, mt = vm.tfold.values == k, te_f == k
        b = np.zeros(K)
        for _ in range(3):  # dò lần lượt từng lớp
            for c in range(1, K):
                best = (-1, 0)
                for gv in grid:
                    bb = b.copy(); bb[c] = gv
                    sc = mf1(yv[mv], (v["lp"][mv] + bb).argmax(1))
                    if sc > best[0]:
                        best = (sc, gv)
                b[c] = best[1]
        pred[mt] = (TE[base]["lp"][mt] + b).argmax(1)
    report("F-b", f"bias lớp {base} (dò trên val)", pred, base, PRED[base], 1.0)
# F-c: TPvi + TPsp
pr = (np.exp(TE["TPvi"]["lp"]) + np.exp(TE["TPsp"]["lp"])) / 2
p_c = pr.argmax(1)  # TPsp không lệch; argmax trên xác suất trung bình (ghi rõ)
report("F-c", "trung bình TPvi + TPsp (argmax)", p_c, "TPsp", PRED["TPsp"], 1.0)
T5 = pd.DataFrame(res).round(2); T5.to_csv(OUT / "cheap_filter.csv", index=False); P(T5.to_string(index=False))

# ============ 6. ĐỐI CHỨNG (thêm sau khi xem số bộ lọc, chỉ để giải thích): tách "hiệu chỉnh" khỏi "thêm giọng"
P("=== 6. Đối chứng: LR chỉ trên điểm LLM (hiệu chỉnh) so với LR trên điểm LLM + 9 z (ghép muộn) ===")
res = []
CAL, FUS = {}, {}
for base in ["T", "TP", "TPvi", "TPsp"]:
    v = VA[base]; vm = v["meta"]; yva = vm.gold.map(LI).values
    CAL[base] = fit_apply(v["lp"], yva, TE[base]["lp"], te_f, vm.tfold.values)
    FUS[base] = fit_apply(np.hstack([v["lp"], zfeat(vm.uid)]), yva, np.hstack([TE[base]["lp"], zfeat(meta.uid)]), te_f, vm.tfold.values)
    report("C", f"{base} hiệu chỉnh (LR chỉ điểm LLM)", CAL[base], base, PRED[base], None)
    report("C", f"{base} ghép muộn + 9 z", FUS[base], f"{base} hiệu chỉnh", CAL[base], None)
report("C", "TP hiệu chỉnh", CAL["TP"], "T hiệu chỉnh", CAL["T"], None)
report("C", "T ghép muộn + 9 z", FUS["T"], "TP hiệu chỉnh", CAL["TP"], None)
report("C", "T ghép muộn + 9 z", FUS["T"], "TPsp", PRED["TPsp"], None)
report("C", "TPsp ghép muộn + 9 z", FUS["TPsp"], "T ghép muộn + 9 z", FUS["T"], None)
T6 = pd.DataFrame(res).round(2); T6.to_csv(OUT / "controls_calibration_vs_fusion.csv", index=False); P(T6.to_string(index=False))
for n, pp in [("T_cal", CAL["T"]), ("TP_cal", CAL["TP"]), ("T_fus", FUS["T"]), ("TPsp_fus", FUS["TPsp"])]:
    f = f1s(G, pp)[0] * 100
    P(n, "F1 lớp", {l: round(v, 1) for l, v in zip(L, f)}, "macro", round(f.mean(), 2))
    PRED[n] = pp


# ============ 7. Đọc lại mọi cấu hình SAU hiệu chỉnh (thêm sau khi xem số, chỉ để giải thích)
P("=== 7. Mọi cấu hình sau hiệu chỉnh (LR chỉ trên 4 điểm nhãn, học trên val fold k+1) ===")
res = []
CALL = {}
for n in ["T", "TP:T", "TP", "TPI3", "TPI2", "TPinit", "TPvi", "TPvi:T", "TV", "TPV", "TPsp", "TPsp:T", "TPqwen", "TPqwen:T"]:
    v = load(n, "val"); vm = v["meta"]
    CALL[n] = fit_apply(v["lp"], vm.gold.map(LI).values, TE[n]["lp"], te_f, vm.tfold.values)
for n in CALL:
    if n != "TP":
        report("R", f"{n} (hiệu chỉnh)", CALL[n], "TP (hiệu chỉnh)", CALL["TP"], None)
for n in ["TP", "TPvi", "TPsp", "TPqwen", "TPV", "TV"]:
    report("R", f"{n} (hiệu chỉnh)", CALL[n], "T (hiệu chỉnh)", CALL["T"], None)
for n in ["TPvi", "TPsp", "TPqwen"]:
    report("R", f"{n} (hiệu chỉnh)", CALL[n], f"{n}:T (hiệu chỉnh)", CALL[n + ":T"], None)
T7 = pd.DataFrame(res).round(2); T7.to_csv(OUT / "recalibrated_all.csv", index=False); P(T7.to_string(index=False))
rows = []
for n, pp in CALL.items():
    f = f1s(G, pp)[0] * 100
    rows.append(dict(run=n, mf1_cal=f.mean(), mf1_greedy=mf1(G, PRED[n]), **{f"f1_{l}": v for l, v in zip(L, f)}))
T7b = pd.DataFrame(rows).round(2); T7b.to_csv(OUT / "recalibrated_table.csv", index=False); P(T7b.to_string(index=False))

# hình: macro-F1 greedy và sau hiệu chỉnh
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(10, 4))
nm = ["T", "TP", "TPI3", "TPI2", "TPinit", "TPvi", "TV", "TPV", "TPsp", "TPqwen"]
xg = [mf1(G, PRED[n]) for n in nm]; xc = [mf1(G, CALL[n]) for n in nm]
xx = np.arange(len(nm))
ax.bar(xx - 0.2, xg, 0.4, label="greedy (số chính cũ)", color="#9aa5b1"); ax.bar(xx + 0.2, xc, 0.4, label="sau hiệu chỉnh trên val", color="#1d5fa8")
for i in range(len(nm)):
    ax.text(xx[i] - 0.2, xg[i] + 0.4, f"{xg[i]:.1f}", ha="center", fontsize=8); ax.text(xx[i] + 0.2, xc[i] + 0.4, f"{xc[i]:.1f}", ha="center", fontsize=8)
ax.set_xticks(xx); ax.set_xticklabels(nm); ax.set_ylim(30, 50); ax.set_ylabel("macro-F1 (%)"); ax.legend(fontsize=9)
ax.set_title("Sau khi gỡ lệch giải mã, mọi cấu hình có giọng hội tụ về khoảng 45–47")
fig.tight_layout(); fig.savefig(OUT / "fig_greedy_vs_calibrated.png", dpi=130)

# ============ hình
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, axs = plt.subplots(1, 4, figsize=(16, 3.8))
for ax, n in zip(axs, ["T", "TP", "TPvi", "TPsp"]):
    cm = pd.read_csv(OUT / f"cm_{n}.csv", index_col=0).values
    cmn = cm / cm.sum(1, keepdims=True)
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=0.8)
    for i in range(K):
        for j in range(K):
            ax.text(j, i, f"{100*cmn[i,j]:.0f}", ha="center", va="center", fontsize=10, color="white" if cmn[i, j] > .5 else "black")
    ax.set_xticks(range(K)); ax.set_xticklabels(L, fontsize=9); ax.set_yticks(range(K)); ax.set_yticklabels(L, fontsize=9)
    ax.set_title(f"{n} (macro-F1 {mf1(G, PRED[n]):.1f})", fontsize=11); ax.set_xlabel("dự đoán")
axs[0].set_ylabel("nhãn thật")
fig.suptitle("Ma trận nhầm (% theo hàng), greedy, gộp 2 seed", fontsize=12); fig.tight_layout()
fig.savefig(OUT / "fig_confusion.png", dpi=130)
fig, ax = plt.subplots(figsize=(8, 3.8))
x = np.arange(K); w = 0.16
for i, n in enumerate(["T", "TP", "TPvi", "TPsp", "TPV"]):
    f = f1s(G, PRED[n])[0] * 100
    ax.bar(x + (i - 2) * w, f, w, label=n)
ax.set_xticks(x); ax.set_xticklabels(L); ax.set_ylabel("F1 (%)"); ax.legend(ncol=5, fontsize=9); ax.set_title("F1 từng lớp")
fig.tight_layout(); fig.savefig(OUT / "fig_per_class.png", dpi=130)
(OUT / "report.txt").write_text("\n".join(REP), encoding="utf-8")
print("DONE")
