"""V1b - H-V1 (G1): dãy thanh lấy từ chữ giải thích bao nhiêu F0, và cao độ do thanh có "mang" cảm xúc không?

Đầu vào : v0_meta.csv, v0_f0.npz (từ v0_audit_visec.py), asr_orig.jsonl (từ v1a_asr_phowhisper.py, cond=orig)
Đầu ra  : v1_report.txt, v1_syllables.parquet, v1_folds.csv

Các bước (thước khoá trước, xem v1_protocol trong report):
 1. Gán thanh cho mỗi âm tiết từ dấu chữ Quốc ngữ (6 thanh: ngang/huyền/sắc/hỏi/ngã/nặng).
 2. F0 khung (10 ms) -> semitone so với trung vị người nói; lấy 5 điểm (10,30,50,70,90%) trong mỗi âm tiết
    theo mốc thời gian của PhoWhisper (word timestamps).
 3. Khuôn thanh = trung bình F0 theo (thanh x điểm x vùng), ước lượng CHỈ trên fold train (tránh rò rỉ).
    f_tone = khuôn thanh của dãy thanh; r = F0 - f_tone (phần dư).
    R2_tone = 1 - Var(r)/Var(F0) trên fold test.
 4. Ba bộ đặc trưng câu, cùng một hàm thống kê (mean, sd, range, slope, q10, q90, mean |delta|):
       (a) F0 thô   (b) f_tone (chỉ do chữ quyết định)   (c) phần dư r
    + (L) đối chứng chữ: thành phần thanh của câu (tỉ lệ 6 thanh) và số âm tiết.
 5. Logistic 4 lớp, StratifiedGroupKFold 5 fold; nhóm = thành phần liên thông của (người nói, md5 trùng)
    để câu trùng audio không lọt qua fold. Bỏ 3 nhóm trùng audio mà nhãn mâu thuẫn.
    Độ đo: macro-F1, UA. CI: bootstrap theo nhóm (2.000 lần) của macro-F1 và của chênh lệch ghép cặp.
 6. Đối chứng "thanh giả": xáo thanh giữa các âm tiết trong cùng câu (giữ thành phần thanh, phá thứ tự)
    và xáo thanh toàn cục -> f_tone giả. Nếu (b) thật >> (b) giả, phần mang cảm xúc là do dãy thanh thật.

Quy tắc quyết định (khoá trước khi xem kết quả):
  G1 "có thật"    : CI 95% macro-F1 của (b) nằm hoàn toàn trên mức may rủi (dummy stratified, cũng bootstrap)
                    VÀ (b) thật > (b) xáo-toàn-cục với CI chênh lệch không chứa 0.
  "đếm trùng chữ" : thêm (b) vào (L) không tăng macro-F1 (CI chênh lệch chứa 0) -> thông tin của (b) chỉ là thông tin chữ.
  chuẩn hoá thanh có lợi : (c) >= (a) (CI chênh lệch (c)-(a) có cận dưới > -1 điểm).
Chạy: python -X utf8 -E -P v1b_tone_f0_analysis.py <outputs_dir> [asr_jsonl]
"""
import json
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

OUT = Path(sys.argv[1])
ASR = Path(sys.argv[2]) if len(sys.argv) > 2 else OUT / "asr_orig.jsonl"
rng = np.random.default_rng(42)
L = []
P = lambda *a: (L.append(" ".join(str(x) for x in a)), print(*a))

# ---------------------------------------------------------------- 1. thanh từ chữ
TONE_MARKS = {"̀": "huyen", "́": "sac", "̉": "hoi", "̃": "nga", "̣": "nang"}
TONES = ["ngang", "huyen", "sac", "hoi", "nga", "nang"]


def syllable_tone(s):
    s = unicodedata.normalize("NFD", s.lower())
    for ch in s:
        if ch in TONE_MARKS:
            return TONE_MARKS[ch]
    return "ngang"


def is_viet_syllable(s):
    s = "".join(ch for ch in s if ch.isalpha()).lower()
    return len(s) > 0 and s != "unk"  # "unk" = token ảo giác của PhoWhisper (114/44.601 âm tiết ở orig)


meta = pd.read_csv(OUT / "v0_meta.csv", encoding="utf-8-sig", dtype={"uid": str})
f0z = np.load(OUT / "v0_f0.npz")
asr = {}
for line in ASR.read_text(encoding="utf-8").splitlines():
    d = json.loads(line)
    if d.get("ok"):
        asr[d["uid"]] = d
P(f"ASR rows ok: {len(asr)} / meta {len(meta)}")

# ---------------------------------------------------------------- nhóm chống rò rỉ
# hợp (người nói) và (md5 trùng) thành thành phần liên thông
parent = {}


def find(x):
    parent.setdefault(x, x)
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def union(a, b):
    parent[find(a)] = find(b)


for _, r in meta.iterrows():
    union(f"s{r.speaker_id}", f"m{r.md5}")
meta["group"] = [find(f"s{s}") for s in meta.speaker_id]
conf = meta.groupby("md5").emotion.nunique()
bad_md5 = set(conf[conf > 1].index)
meta = meta[~meta.md5.isin(bad_md5)].copy()
# câu trùng audio cùng nhãn: giữ 1 bản để không đếm 2 lần
meta = meta.drop_duplicates("md5", keep="first").copy()
P(f"after dropping conflicting/duplicate audio: {len(meta)} clips, {meta.group.nunique()} leakage-safe groups")

# ---------------------------------------------------------------- 2. F0 theo âm tiết
# semitone so với trung vị F0 của người nói (tính trên mọi khung hữu thanh của người nói, không dùng nhãn)
spk_med = {}
for spk, g in meta.groupby("speaker_id"):
    v = np.concatenate([f0z[u][f0z[u] > 0] for u in g.uid])
    spk_med[spk] = np.median(v) if len(v) else np.nan

PTS = [0.1, 0.3, 0.5, 0.7, 0.9]
syl_rows = []
for _, r in meta.iterrows():
    d = asr.get(r.uid)
    if d is None:
        continue
    f0 = f0z[r.uid]
    st = np.where(f0 > 0, 12 * np.log2(np.maximum(f0, 1e-6) / spk_med[r.speaker_id]), np.nan)
    for k, w in enumerate(d["words"]):
        if not is_viet_syllable(w["w"]) or w["s"] is None or w["e"] is None:
            continue
        # một "từ" của Whisper có thể dính dấu câu; tách theo khoảng trắng nếu dính nhiều âm tiết
        parts = [p for p in w["w"].split() if is_viet_syllable(p)]
        s0, e0 = float(w["s"]), float(w["e"])
        if e0 <= s0:
            continue
        span = (e0 - s0) / len(parts)
        for j, p in enumerate(parts):
            s, e = s0 + j * span, s0 + (j + 1) * span
            vals = []
            for q in PTS:
                t = s + q * (e - s)
                i = int(round(t / 0.01))
                win = st[max(0, i - 1): i + 2]
                vals.append(np.nanmean(win) if np.isfinite(win).any() else np.nan)
            syl_rows.append(dict(uid=r.uid, k=len(syl_rows), pos=k, syl=p, tone=syllable_tone(p),
                                 accent=r.accent, s=s, e=e, **{f"p{i}": v for i, v in enumerate(vals)}))
syl = pd.DataFrame(syl_rows)
syl["voiced_pts"] = syl[[f"p{i}" for i in range(5)]].notna().sum(axis=1)
P(f"syllables: {len(syl)} in {syl.uid.nunique()} clips; mean {len(syl)/max(1,syl.uid.nunique()):.1f}/clip; "
  f"voiced points mean {syl.voiced_pts.mean():.2f}/5")
P("tone distribution:", syl.tone.value_counts(normalize=True).round(3).to_dict())
syl.to_parquet(OUT / "v1_syllables.parquet")

clips = meta[meta.uid.isin(syl.uid.unique())].reset_index(drop=True)
P(f"clips with >=1 syllable: {len(clips)}")
y = clips.emotion.values
groups = clips.group.values
classes = sorted(set(y))

# ---------------------------------------------------------------- folds
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
fold_of = np.empty(len(clips), int)
for f, (_, te) in enumerate(sgkf.split(clips, y, groups)):
    fold_of[te] = f
clips["fold"] = fold_of
clips[["uid", "speaker_id", "group", "emotion", "accent", "fold"]].to_csv(OUT / "v1_folds.csv", index=False, encoding="utf-8-sig")
P("fold sizes:", np.bincount(fold_of).tolist(),
  "| largest group share:", round(pd.Series(groups).value_counts().iloc[0] / len(groups), 3))

pcols = [f"p{i}" for i in range(5)]
syl = syl.merge(clips[["uid", "fold"]], on="uid")


def tone_template(train_syl, key_tone):
    long = train_syl.melt(id_vars=["accent", key_tone], value_vars=pcols, var_name="pt", value_name="v").dropna()
    return long.groupby(["accent", key_tone, "pt"]).v.mean()


def apply_template(df_syl, tmpl, key_tone):
    out = np.full((len(df_syl), 5), np.nan)
    idx = pd.MultiIndex.from_arrays([df_syl.accent.values, df_syl[key_tone].values])
    for i, c in enumerate(pcols):
        s = tmpl.xs(c, level="pt")
        out[:, i] = s.reindex(idx).values
    return out


# thanh giả: (i) xáo thứ tự trong câu, (ii) xáo toàn cục
syl["tone_shuf_within"] = syl.groupby("uid").tone.transform(lambda s: rng.permutation(s.values))
syl["tone_shuf_global"] = rng.permutation(syl.tone.values)

R2 = {}
for key in ["tone", "tone_shuf_within", "tone_shuf_global"]:
    ft = np.full((len(syl), 5), np.nan)
    for f in range(5):
        tr, te = syl.fold != f, syl.fold == f
        ft[te.values] = apply_template(syl[te], tone_template(syl[tr], key), key)
    syl[[f"ft_{key}_{i}" for i in range(5)]] = ft
    F = syl[pcols].values
    m = np.isfinite(F) & np.isfinite(ft)
    # R2 so với trung bình theo câu (mức câu bị trừ đi: câu hỏi là đường nét TRONG câu)
    Fc = F - np.nanmean(np.where(m, F, np.nan), axis=1, keepdims=True)
    Tc = ft - np.nanmean(np.where(m, ft, np.nan), axis=1, keepdims=True)
    # dùng phần lệch so với trung bình câu ở mức câu
    dfm = pd.DataFrame({"uid": np.repeat(syl.uid.values, 5), "F": F.ravel(), "T": ft.ravel(), "m": m.ravel()})
    dfm = dfm[dfm.m]
    dfm["Fc"] = dfm.F - dfm.groupby("uid").F.transform("mean")
    dfm["Tc"] = dfm["T"] - dfm.groupby("uid")["T"].transform("mean")
    beta = (dfm.Fc * dfm.Tc).sum() / (dfm.Tc ** 2).sum()
    R2[key] = 1 - ((dfm.Fc - dfm.Tc) ** 2).sum() / (dfm.Fc ** 2).sum()
    R2[key + "_fit"] = 1 - ((dfm.Fc - beta * dfm.Tc) ** 2).sum() / (dfm.Fc ** 2).sum()
P("\n== R2 of within-clip F0 explained by tone template (out-of-fold; template estimated on train folds)")
for k, v in R2.items():
    P(f"   {k:28s} {v:.3f}")
by_acc = {}
for acc, g in syl.groupby("accent"):
    F = g[pcols].values; T = g[[f"ft_tone_{i}" for i in range(5)]].values
    d = pd.DataFrame({"uid": np.repeat(g.uid.values, 5), "F": F.ravel(), "T": T.ravel()}).dropna()
    d["Fc"] = d.F - d.groupby("uid").F.transform("mean"); d["Tc"] = d["T"] - d.groupby("uid")["T"].transform("mean")
    by_acc[acc] = (1 - ((d.Fc - d.Tc) ** 2).sum() / (d.Fc ** 2).sum(), len(g))
P("   by accent (R2, n_syll):", {k: (round(v[0], 3), v[1]) for k, v in by_acc.items()})


# ---------------------------------------------------------------- 4. đặc trưng câu
def stats(M):
    """M: (n_syl, 5) điểm F0 của một câu theo thứ tự thời gian -> 7 thống kê (giống mô tả giọng kiểu SpeechCue)."""
    v = M.ravel()
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return [np.nan] * 7
    t = np.arange(len(v))
    slope = np.polyfit(t, v, 1)[0]
    return [v.mean(), v.std(), v.max() - v.min(), slope, np.quantile(v, .1), np.quantile(v, .9), np.mean(np.abs(np.diff(v)))]


def clip_feats(prefix_cols):
    g = syl.groupby("uid")
    rows = {u: stats(d[prefix_cols].values) for u, d in g}
    X = np.array([rows[u] for u in clips.uid])
    return X


FEATS = {}
FEATS["a_raw"] = clip_feats(pcols)
ftc = [f"ft_tone_{i}" for i in range(5)]
FEATS["b_tone"] = clip_feats(ftc)
FEATS["b_shuf_within"] = clip_feats([f"ft_tone_shuf_within_{i}" for i in range(5)])
FEATS["b_shuf_global"] = clip_feats([f"ft_tone_shuf_global_{i}" for i in range(5)])
for i in range(5):
    syl[f"r{i}"] = syl[f"p{i}"] - syl[f"ft_tone_{i}"]
FEATS["c_resid"] = clip_feats([f"r{i}" for i in range(5)])
comp = syl.groupby("uid").tone.value_counts(normalize=True).unstack(fill_value=0).reindex(columns=TONES, fill_value=0)
nsyl = syl.groupby("uid").size()
FEATS["L_tonecomp"] = np.column_stack([comp.reindex(clips.uid).values, np.log1p(nsyl.reindex(clips.uid).values)])
FEATS["L+b"] = np.column_stack([FEATS["L_tonecomp"], FEATS["b_tone"]])
FEATS["L+a"] = np.column_stack([FEATS["L_tonecomp"], FEATS["a_raw"]])
FEATS["L+c"] = np.column_stack([FEATS["L_tonecomp"], FEATS["c_resid"]])
FEATS["a+c"] = np.column_stack([FEATS["a_raw"], FEATS["c_resid"]])


def oof_predict(X, model="lr"):
    X = np.where(np.isfinite(X), X, np.nan)
    col_med = np.nanmedian(X, axis=0)
    X = np.where(np.isnan(X), col_med, X)
    pred = np.empty(len(y), dtype=object)
    for f in range(5):
        tr, te = fold_of != f, fold_of == f
        if model == "dummy":
            clf = DummyClassifier(strategy="stratified", random_state=f)
        else:
            clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0))
        clf.fit(X[tr], y[tr])
        pred[te] = clf.predict(X[te])
    return pred


preds = {k: oof_predict(X) for k, X in FEATS.items()}
preds["dummy"] = oof_predict(FEATS["a_raw"], "dummy")
preds["majority"] = np.array([pd.Series(y).mode()[0]] * len(y), dtype=object)

ug = pd.Series(groups).astype("category").cat.codes.values
G = ug.max() + 1
idx_by_g = [np.where(ug == g)[0] for g in range(G)]


def mf1(yt, yp):
    return 100 * f1_score(yt, yp, average="macro", labels=classes, zero_division=0)


def boot(p1, p2=None, B=2000):
    vals = []
    for _ in range(B):
        gs = rng.integers(0, G, G)
        ii = np.concatenate([idx_by_g[g] for g in gs])
        a = mf1(y[ii], p1[ii])
        vals.append(a - mf1(y[ii], p2[ii]) if p2 is not None else a)
    return np.percentile(vals, [2.5, 97.5])


P("\n== OOF macro-F1 / UA (5-fold StratifiedGroupKFold; CI 95% cluster bootstrap by leakage-safe group)")
P("   NOTE: groups are very unequal (largest group share printed above) -> CI wide; read with care")
res = {}
for k, p in preds.items():
    lo, hi = boot(p)
    ua = 100 * recall_score(y, p, average="macro", labels=classes, zero_division=0)
    res[k] = mf1(y, p)
    P(f"   {k:16s} macroF1 {res[k]:5.1f} [{lo:5.1f}, {hi:5.1f}]  UA {ua:5.1f}")

P("\n== Paired differences (macro-F1 points, CI 95% cluster bootstrap)")
pairs = [("b_tone", "dummy"), ("b_tone", "b_shuf_global"), ("b_tone", "b_shuf_within"),
         ("L+b", "L_tonecomp"), ("c_resid", "a_raw"), ("L+a", "L_tonecomp"), ("L+c", "L_tonecomp"),
         ("a+c", "a_raw"), ("L_tonecomp", "dummy")]
for a, b in pairs:
    lo, hi = boot(preds[a], preds[b])
    P(f"   {a:12s} - {b:14s} {res[a]-res[b]:+5.1f} [{lo:+5.1f}, {hi:+5.1f}]")

P("\n== Per-accent macro-F1 (a_raw / b_tone / c_resid)")
for acc in sorted(set(clips.accent)):
    m = clips.accent.values == acc
    P(f"   {acc:12s} n={m.sum():5d}  " + "  ".join(f"{k} {mf1(y[m], preds[k][m]):5.1f}" for k in ["a_raw", "b_tone", "c_resid", "dummy"]))

P("\n== Robustness: excluding the dominant speaker group")
big = pd.Series(groups).value_counts().index[0]
m = groups != big
P(f"   n={m.sum()}  " + "  ".join(f"{k} {mf1(y[m], preds[k][m]):5.1f}" for k in ["a_raw", "b_tone", "b_shuf_global", "c_resid", "L_tonecomp", "dummy"]))

(OUT / "v1_report.txt").write_text("\n".join(L), encoding="utf-8")
