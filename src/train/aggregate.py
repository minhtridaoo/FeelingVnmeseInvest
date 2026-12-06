"""P2/S6: gộp kết quả 5 fold của sft_lora.py -> bảng chính + hiệu ghép cặp (bootstrap theo nhóm), theo PREREG_P2.

Đầu vào : --runs  thư mục chứa các run (mỗi run = <tên>/fold{0..4}/preds_test_{cond}.csv), vd runs/T_s42 runs/TP_s42
          Gộp nhiều seed: "runs/TP_s42+runs/TP_s7" -> run tên TP_s42+s7, dự đoán = argmax trung bình softmax điểm nhãn
          --contrast "A - B" (lặp được), mỗi vế là <run>:<cond>, vd "TP_s42:TP - T_s42:T"
Đầu ra  : --out  main_table.csv, contrasts.csv, report.txt

Độ đo: macro-F1 (chính, như P0/I3) và WF1 (để đặt cạnh IEMOCAP của Thực). Hai cách gộp:
  pooled   = gộp dự đoán out-of-fold của 5 fold rồi tính một lần (dùng cho CI)
  fold_avg = trung bình ± độ lệch chuẩn qua 5 fold (cách Thực báo trên IEMOCAP)
Hiệu ghép cặp: trên cùng tập câu, bootstrap 2.000 lần theo cột group (cụm audio trùng/nhóm của V1), CI 95% percentile.
Bản "bỏ speaker 0": tính lại mọi thứ trên các câu speaker_id != 0 (fold 0 = speaker 0 -> còn fold 1-4).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ap = argparse.ArgumentParser()
ap.add_argument("--runs", nargs="+", required=True)
ap.add_argument("--contrast", action="append", default=[])
ap.add_argument("--out", required=True)
ap.add_argument("--n_boot", type=int, default=2000)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--pred_col", default="pred", help="pred = chấm điểm nhãn; pred_greedy = như sinh chữ greedy (chính theo PREREG_P2 khi gen_check < 90%%)")
ap.add_argument("--allow_partial", action="store_true", help="cho phép run thiếu fold (chỉ để xem tạm, không dùng cho quyết định)")
args = ap.parse_args()
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
REP = []


def P(*a):
    s = " ".join(str(x) for x in a)
    REP.append(s)
    print(s, flush=True)


def greedy_from_scores(logp, labs, score_map):
    """Nhãn mà sinh chữ greedy ra, từ điểm log 4 nhãn: nhãn kiểu B (token riêng, vd 'sad' = '>s') thắng nếu p(B) > p('>')
    ~ 1 - tổng p(B); không thì argmax trong nhãn kiểu A. Kiểm 06/12: khớp sinh chữ thật 239/240."""
    isA = np.array([score_map.get(l, ["A"])[0] == "A" for l in labs])
    pr = np.exp(logp)
    pB = np.where(isA, 0.0, pr)
    a_best = np.where(isA, pr, -np.inf).argmax(1)
    return np.array(labs)[np.where(pB.max(1) > 1.0 - pB.sum(1), pB.argmax(1), a_best)]


def load(run_dir):
    run_dir = Path(run_dir)
    assert run_dir.is_dir() and list(run_dir.glob("fold*/DONE.json")), f"không thấy fold nào đã xong trong {run_dir}"
    preds, infos = {}, []
    for fd in sorted(run_dir.glob("fold*")):
        if not (fd / "DONE.json").exists():
            continue
        info = json.load(open(fd / "DONE.json", encoding="utf-8"))
        infos.append(info)
        for f in fd.glob("preds_test_*.csv"):
            c = f.stem.replace("preds_test_", "")
            d = pd.read_csv(f, dtype={"uid": str}, encoding="utf-8-sig")
            if args.pred_col == "pred_greedy":
                d["pred"] = greedy_from_scores(d[[f"s_{l}" for l in info["labels"]]].values, info["labels"], info.get("score_map", {}))
            elif args.pred_col != "pred":
                d["pred"] = d[args.pred_col]
            d["fold"] = info["test_fold"]
            preds.setdefault(c, []).append(d)
    return {c: pd.concat(v, ignore_index=True) for c, v in preds.items()}, infos


def load_avg(spec):
    """'dirA+dirB' -> trung bình softmax điểm nhãn của các seed (PREREG_P2: không chọn seed theo kết quả)."""
    parts = spec.split("+")
    if len(parts) == 1:
        return Path(spec).name, *load(spec)
    loaded = [load(x) for x in parts]
    labs = loaded[0][1][0]["labels"]
    cols = [f"s_{l}" for l in labs]
    out = {}
    for c in loaded[0][0]:
        ds = [L[0][c].sort_values("uid").reset_index(drop=True) for L in loaded]
        assert all((d.uid.values == ds[0].uid.values).all() for d in ds), f"{spec}/{c}: các seed khác tập câu"
        pr = sum(np.exp(d[cols].values - d[cols].values.max(1, keepdims=True)) /
                 np.exp(d[cols].values - d[cols].values.max(1, keepdims=True)).sum(1, keepdims=True) for d in ds) / len(ds)
        d = ds[0].copy()
        d[cols] = np.log(pr)
        d["pred"] = np.array(labs)[pr.argmax(1)]
        if args.pred_col == "pred_greedy":  # greedy trên xác suất trung bình của các seed
            d["pred"] = greedy_from_scores(np.log(pr), labs, loaded[0][1][0].get("score_map", {}))
        out[c] = d
    infos = loaded[0][1] + [dict(i, _extra=True) for L in loaded[1:] for i in L[1]]  # _extra: fold của seed sau
    name = Path(parts[0]).name + "+" + "+".join(Path(x).name.split("_")[-1] for x in parts[1:])
    return name, out, infos


RUNS, LABELS = {}, None
for r in args.runs:
    name, preds, infos = load_avg(r)
    folds = sorted(i["test_fold"] for i in infos if not i.get("_extra"))
    n_seed = len(r.split("+"))
    if n_seed > 1 and len(infos) != 5 * n_seed and not args.allow_partial:
        raise SystemExit(f"run {name}: cần đủ 5 fold cho mỗi seed ({len(infos)}/{5 * n_seed})")
    smoke = any(i.get("smoke") for i in infos)
    P(f"run {name}: folds {folds}, conds {sorted(preds)}, n_train/fold {[i['n_train'] for i in infos]}, "
      f"phút/fold {[i['total_min'] for i in infos]}, seed {sorted({i['seed'] for i in infos})}" + (" | SMOKE (không dùng cho quyết định)" if smoke else ""))
    if len(folds) < 5 and not args.allow_partial:
        raise SystemExit(f"run {name} mới có {len(folds)}/5 fold; thêm --allow_partial để xem tạm")
    RUNS[name] = preds
    LABELS = LABELS or infos[0]["labels"]


def _f1s(g, p):
    """F1 từng lớp + số câu vàng mỗi lớp, tính bằng ma trận nhầm lẫn (nhanh hơn sklearn ~50x; cùng kết quả,
    zero_division=0). Nhận mảng nhãn chữ hoặc mảng chỉ số lớp."""
    K = len(LABELS)
    if g.dtype.kind not in "iu":
        g, p = LIDX(g), LIDX(p)
    cm = np.bincount(g * K + p, minlength=K * K).reshape(K, K)
    tp = np.diag(cm).astype(float)
    den = cm.sum(0) + cm.sum(1)
    f1 = np.divide(2 * tp, den, out=np.zeros(K), where=den > 0)
    return f1, cm.sum(1)


def LIDX(a):
    m = {l: i for i, l in enumerate(LABELS)}
    return np.array([m[x] for x in np.asarray(a)], dtype=np.int64)


def mf1(g, p):
    return 100 * _f1s(np.asarray(g), np.asarray(p))[0].mean()


def wf1(g, p):
    f1, sup = _f1s(np.asarray(g), np.asarray(p))
    return 100 * float((f1 * sup).sum() / max(sup.sum(), 1))


rows = []
for name, preds in RUNS.items():
    for c, d in sorted(preds.items()):
        for sub_name, sub in [("all", d), ("no_spk0", d[d.speaker_id != 0])]:
            fa = sub.groupby("fold").apply(lambda x: pd.Series({"mf1": mf1(x.gold, x.pred), "wf1": wf1(x.gold, x.pred)}),
                                           include_groups=False)
            rows.append(dict(run=name, cond=c, subset=sub_name, n=len(sub), n_folds=sub.fold.nunique(),
                             mf1_pooled=mf1(sub.gold, sub.pred), wf1_pooled=wf1(sub.gold, sub.pred),
                             acc_pooled=100 * float((sub.gold == sub.pred).mean()),
                             mf1_fold_mean=fa.mf1.mean(), mf1_fold_sd=fa.mf1.std(ddof=1) if len(fa) > 1 else np.nan,
                             wf1_fold_mean=fa.wf1.mean(), wf1_fold_sd=fa.wf1.std(ddof=1) if len(fa) > 1 else np.nan,
                             pred_dist=json.dumps(sub.pred.value_counts().to_dict())))
MT = pd.DataFrame(rows)
MT.to_csv(OUT / "main_table.csv", index=False)
P("\n=== BẢNG CHÍNH (test, out-of-fold) ===")
P(MT.drop(columns=["pred_dist"]).round(2).to_string(index=False))


def side(s):
    run, cond = s.strip().split(":")
    assert run in RUNS and cond in RUNS[run], f"không có {s}"
    return RUNS[run][cond]


rng = np.random.default_rng(args.seed)
crows = []
for spec in args.contrast:
    a_s, b_s = [x.strip() for x in spec.split(" - ")]
    A, B = side(a_s), side(b_s)
    m = A.merge(B[["uid", "pred"]], on="uid", suffixes=("_a", "_b"))
    assert len(m) == len(A) == len(B), f"{spec}: hai vế không cùng tập câu ({len(A)} / {len(B)} / chung {len(m)})"
    for sub_name, sub in [("all", m), ("no_spk0", m[m.speaker_id != 0])]:
        g = LIDX(sub.gold.values)
        pa, pb = LIDX(sub.pred_a.values), LIDX(sub.pred_b.values)
        groups = sub.group.values
        ug = np.unique(groups)
        idx_of = {u: np.where(groups == u)[0] for u in ug}
        for met_name, met in [("mf1", mf1), ("wf1", wf1)]:
            d0 = met(g, pa) - met(g, pb)
            bs = np.empty(args.n_boot)
            for b in range(args.n_boot):
                ii = np.concatenate([idx_of[u] for u in rng.choice(ug, len(ug), replace=True)])
                bs[b] = met(g[ii], pa[ii]) - met(g[ii], pb[ii])
            lo, hi = np.percentile(bs, [2.5, 97.5])
            crows.append(dict(contrast=spec, subset=sub_name, metric=met_name, n=len(sub), n_groups=len(ug),
                              diff=d0, ci_lo=lo, ci_hi=hi, ci_excludes_0=bool(lo > 0 or hi < 0)))
CT = pd.DataFrame(crows)
if len(CT):
    CT.to_csv(OUT / "contrasts.csv", index=False)
    P("\n=== HIỆU GHÉP CẶP (bootstrap theo nhóm, CI 95%) ===")
    P(CT.round(2).to_string(index=False))
(OUT / "report.txt").write_text("\n".join(REP), encoding="utf-8")
print("AGG OK")
