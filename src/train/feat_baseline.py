"""P2B-e: mốc ngoài LLM — logistic cross-fit (5 fold V1) trên đặc trưng giọng z, so 9 đặc trưng (I2) với 5 đặc trưng (SpeechCue).

Đầu vào : --prosody prosody.csv của builder (có cột *_z, emotion, fold, group, speaker_id); nhiều file -> chạy từng file
Đầu ra  : in macro-F1 từng bộ đặc trưng + hiệu ghép cặp (bootstrap 2.000 lần theo group, CI 95%), cả bản bỏ speaker 0.
Nhẹ (vài giây): chạy local được.
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ap = argparse.ArgumentParser()
ap.add_argument("--prosody", nargs="+", required=True)
ap.add_argument("--n_boot", type=int, default=2000)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

U5 = ["u_f0_mean", "u_f0_std", "u_int_mean", "u_int_std", "u_rate"]
X4 = ["u_f0_range", "u_f0_end", "u_voiced", "u_hnr"]
LABELS = ["happy", "sad", "neutral", "angry"]
K = len(LABELS)


def mf1(g, p):
    cm = np.bincount(g * K + p, minlength=K * K).reshape(K, K)
    tp = np.diag(cm).astype(float)
    den = cm.sum(0) + cm.sum(1)
    return 100 * np.divide(2 * tp, den, out=np.zeros(K), where=den > 0).mean()


def oof(df, feats):
    X = np.nan_to_num(df[[f + "_z" for f in feats]].values.astype(float))
    y = df.emotion.values
    pr = np.empty(len(df), dtype=object)
    for f in sorted(df.fold.unique()):
        tr, te = df.fold.values != f, df.fold.values == f
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")).fit(X[tr], y[tr])
        pr[te] = m.predict(X[te])
    return np.array([LABELS.index(x) for x in pr])


rng = np.random.default_rng(args.seed)
for path in args.prosody:
    df = pd.read_csv(path, encoding="utf-8-sig")
    miss = [f + "_z" for f in U5 + X4 if f + "_z" not in df.columns]
    if miss:
        print(f"{path}: thiếu {miss} (prosody dựng bằng builder cũ?) -> bỏ qua")
        continue
    g = np.array([LABELS.index(x) for x in df.emotion])
    p5, p9 = oof(df, U5), oof(df, U5 + X4)
    print(f"\n{path}: n={len(df)} | NaN đặc trưng mới: {df[X4].isna().mean().round(3).to_dict()}")
    for sub, idx in [("all", np.arange(len(df))), ("no_spk0", np.where(df.speaker_id.values != 0)[0])]:
        groups = df.group.values[idx]
        ug = np.unique(groups)
        pos = {u: idx[groups == u] for u in ug}
        d0 = mf1(g[idx], p9[idx]) - mf1(g[idx], p5[idx])
        bs = np.empty(args.n_boot)
        for b in range(args.n_boot):
            ii = np.concatenate([pos[u] for u in rng.choice(ug, len(ug), replace=True)])
            bs[b] = mf1(g[ii], p9[ii]) - mf1(g[ii], p5[ii])
        lo, hi = np.percentile(bs, [2.5, 97.5])
        print(f"  [{sub}] logistic 5 đặc trưng {mf1(g[idx], p5[idx]):.2f} | 9 đặc trưng {mf1(g[idx], p9[idx]):.2f} | "
              f"P2B-e 9 − 5 = {d0:+.2f} [{lo:+.2f}; {hi:+.2f}] -> {'CÓ thông tin mới' if lo > 0 else 'không thấy thông tin mới'}")
