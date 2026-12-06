"""V1c: thanh điệu giải thích bao nhiêu phần hình dạng F0 trong âm tiết? (kiểm chất lượng căn chỉnh âm tiết)

Đầu vào: results/visec_v0_v2/v1_syllables.parquet (5 điểm F0 mỗi âm tiết, semitone so với trung vị người nói,
         mốc thời gian theo từ của PhoWhisper), results/visec_v0_v2/v1_folds.csv
Đầu ra:  in R² cross-fit 5 fold (trung bình nhóm học trên 4 fold còn lại) của độ dốc / trung bình / độ lệch F0
         theo thanh, thanh x vùng, cảm xúc.

05/12/2026: R²(thanh) của độ dốc = 0,007, trung bình độ dốc của thanh sắc = 0,02 -> căn chỉnh bằng mốc PhoWhisper
không khớp âm tiết thật. Cần MFA trước mọi đặc trưng mức âm tiết (I3, VowelPrompt tiếng Việt).
Chạy: python src/visec/v1c_syllable_tone_slope.py [--syllables v1_syllables.parquet syllables_ctc.parquet]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser()
ap.add_argument("--syllables", nargs="+", default=[str(ROOT / "results/visec_v0_v2/v1_syllables.parquet")],
                help="1 hoặc nhiều bảng âm tiết (vd mốc PhoWhisper và CTC); nhiều bảng thì chỉ so trên các câu chung")
ap.add_argument("--folds", default=str(ROOT / "results/visec_v0_v2/v1_folds.csv"))
args = ap.parse_args()
f = pd.read_csv(args.folds, dtype={"uid": str}, encoding="utf-8-sig")
TABLES = {pth: pd.read_parquet(pth) for pth in args.syllables}
common = set.intersection(*[set(t.uid) for t in TABLES.values()])
x = np.array([.1, .3, .5, .7, .9])


def slope(r):
    m = np.isfinite(r)
    return np.polyfit(x[m], r[m], 1)[0] if m.sum() >= 3 else np.nan


def cv_r2(s, y, key):
    key = [key] if isinstance(key, str) else key
    pred = np.full(len(s), np.nan)
    for k in range(5):
        tr, te = s.fold != k, s.fold == k
        g = s[tr].groupby(key)[y].mean()
        idx = pd.MultiIndex.from_frame(s.loc[te, key]) if len(key) > 1 else s.loc[te, key[0]]
        pred[te.values] = g.reindex(idx).values
    yy, m = s[y].values, np.isfinite(pred)
    return 1 - np.mean((yy[m] - pred[m]) ** 2) / np.var(yy[m])


for pth, s in TABLES.items():
    s = s[s.uid.isin(common)].drop(columns=[c for c in ("emotion", "fold") if c in s.columns])
    s = s.merge(f[["uid", "emotion", "fold"]], on="uid")
    P = s[["p0", "p1", "p2", "p3", "p4"]].values
    s["slope"] = [slope(r) for r in P]
    with np.errstate(all="ignore"):
        s["mean"] = np.nanmean(P, 1)
    s = s.dropna(subset=["slope"]).reset_index(drop=True)
    print(f"\n===== {Path(pth).name}: âm tiết có >= 3 điểm hữu thanh: {len(s)} | câu: {s.uid.nunique()} (chung {len(common)})")
    for y in ["slope", "mean"]:
        print(f"{y:5s}: R2(thanh) {cv_r2(s, y, 'tone'):.3f} | R2(thanh x vùng) {cv_r2(s, y, ['tone', 'accent']):.3f} | "
              f"R2(cảm xúc) {cv_r2(s, y, 'emotion'):.3f}")
    print("độ dốc theo thanh:\n" + s.groupby("tone").slope.agg(["mean", "std", "count"]).round(2).to_string())
