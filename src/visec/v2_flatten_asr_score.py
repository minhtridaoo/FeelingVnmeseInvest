"""V2 - H-V2 (G2): làm phẳng F0 có phá LỜI tiếng Việt không, và phá theo kiểu THANH ĐIỆU không?

Đầu vào : v0_meta.csv, asr_orig.jsonl, asr_flat.jsonl (PhoWhisper-medium, Kaggle 04/12)
Đầu ra  : v2_report.txt, v2_pairs.csv (1 dòng / câu), v2_subs.csv (1 dòng / phép thay âm tiết)

Đo (lấy lời của âm thanh GỐC làm tham chiếu; không có lời chuẩn do người ghi):
  - SylER = edit distance theo âm tiết / số âm tiết tham chiếu.
  - Phân loại mỗi phép thay (substitution) khi căn hai chuỗi âm tiết:
        tone-only  : cùng "khung" (bỏ dấu thanh, giữ â/ă/ơ/ư/ê/ô/đ) nhưng khác thanh   -> lỗi do mất thông tin thanh
        segmental  : khác khung                                                      -> lỗi âm đoạn
  - Ma trận thanh (thanh gốc -> thanh sau làm phẳng) trên các phép thay tone-only.
  - Đối chứng tần suất: tỉ lệ tone-only kỳ vọng nếu phép thay chọn ngẫu nhiên một âm tiết khác trong từ vựng
    (xáo cặp thay thế) -> nếu tỉ lệ thật >> kỳ vọng thì làm phẳng F0 gây nhầm THANH có hệ thống.
  CI 95%: bootstrap theo nhóm người nói (2.000 lần).

HẠN CHẾ BIẾT TRƯỚC: thiếu điều kiện "PSOLA giữ nguyên F0" (tái tổng hợp không đổi cao độ), nên SylER gộp cả
hiệu ứng mất F0 lẫn méo do tái tổng hợp. Tỉ lệ tone-only mới là chỉ số đặc hiệu cho G2. Thiếu đối chứng tiếng Anh.
Chạy: python -X utf8 -E -P v2_flatten_asr_score.py <outputs_dir>
"""
import json
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(sys.argv[1])
rng = np.random.default_rng(42)
L = []
P = lambda *a: (L.append(" ".join(str(x) for x in a)), print(*a))

TONE_MARKS = {"̀": "huyen", "́": "sac", "̉": "hoi", "̃": "nga", "̣": "nang"}
TONES = ["ngang", "huyen", "sac", "hoi", "nga", "nang"]


def sylls(text):
    toks = re.findall(r"\w+", unicodedata.normalize("NFC", text.lower()))
    return [t for t in toks if not t.isdigit() and t != "unk"]


def tone_of(s):
    for ch in unicodedata.normalize("NFD", s):
        if ch in TONE_MARKS:
            return TONE_MARKS[ch]
    return "ngang"


def frame(s):
    """Bỏ dấu thanh, giữ dấu nguyên âm (â ă ơ ư ê ô) và đ."""
    return unicodedata.normalize("NFC", "".join(ch for ch in unicodedata.normalize("NFD", s) if ch not in TONE_MARKS))


def align(ref, hyp):
    n, m = len(ref), len(hyp)
    D = np.zeros((n + 1, m + 1), int)
    D[:, 0] = np.arange(n + 1)
    D[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]))
    i, j, subs, ins, dele = n, m, [], 0, 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and D[i, j] == D[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            if ref[i - 1] != hyp[j - 1]:
                subs.append((ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and D[i, j] == D[i - 1, j] + 1:
            dele += 1
            i -= 1
        else:
            ins += 1
            j -= 1
    return D[n, m], subs, ins, dele


meta = pd.read_csv(OUT / "v0_meta.csv", encoding="utf-8-sig", dtype={"uid": str})
A = {json.loads(l)["uid"]: json.loads(l) for l in open(OUT / "asr_orig.jsonl", encoding="utf-8")}
B = {json.loads(l)["uid"]: json.loads(l) for l in open(OUT / "asr_flat.jsonl", encoding="utf-8")}
rows, subrows = [], []
for _, r in meta.iterrows():
    a, b = A.get(r.uid), B.get(r.uid)
    if a is None or b is None:
        continue
    ref, hyp = sylls(a["text"]), sylls(b["text"])
    if not ref:
        continue
    d, subs, ins, dele = align(ref, hyp)
    n_tone = sum(frame(x) == frame(y) for x, y in subs)
    rows.append(dict(uid=r.uid, speaker_id=r.speaker_id, emotion=r.emotion, accent=r.accent, n_ref=len(ref),
                     edits=d, subs=len(subs), tone_only=n_tone, seg=len(subs) - n_tone, ins=ins, dele=dele,
                     ref_tone_counts=json.dumps({t: sum(tone_of(s) == t for s in ref) for t in TONES})))
    for x, y in subs:
        subrows.append(dict(uid=r.uid, accent=r.accent, emotion=r.emotion, ref=x, hyp=y, tone_ref=tone_of(x),
                            tone_hyp=tone_of(y), tone_only=frame(x) == frame(y)))
df = pd.DataFrame(rows)
sub = pd.DataFrame(subrows)
df.to_csv(OUT / "v2_pairs.csv", index=False, encoding="utf-8-sig")
sub.to_csv(OUT / "v2_subs.csv", index=False, encoding="utf-8-sig")

grp = df.speaker_id.values
ug = pd.Series(grp).astype("category").cat.codes.values
G = ug.max() + 1
idx = [np.where(ug == g)[0] for g in range(G)]


def boot(fn, B=2000):
    v = []
    for _ in range(B):
        ii = np.concatenate([idx[g] for g in rng.integers(0, G, G)])
        v.append(fn(df.iloc[ii]))
    return np.percentile(v, [2.5, 97.5])


syler = lambda d: 100 * d.edits.sum() / d.n_ref.sum()
tshare = lambda d: 100 * d.tone_only.sum() / max(1, d.subs.sum())
P(f"clips {len(df)}; ref syllables {df.n_ref.sum()}; identical transcript {100*(df.edits==0).mean():.1f}%")
lo, hi = boot(syler)
P(f"SylER(flat vs orig) {syler(df):.1f}% [{lo:.1f}, {hi:.1f}]  (sub {df.subs.sum()}, ins {df.ins.sum()}, del {df.dele.sum()})")
lo, hi = boot(tshare)
P(f"tone-only share of substitutions {tshare(df):.1f}% [{lo:.1f}, {hi:.1f}]  ({df.tone_only.sum()} / {df.subs.sum()})")
P(f"tone-only substitutions per 100 ref syllables {100*df.tone_only.sum()/df.n_ref.sum():.2f}")

# đối chứng: xáo cặp thay thế (giữ phân bố âm tiết ref và hyp, phá ghép cặp)
null = []
for _ in range(200):
    h = rng.permutation(sub.hyp.values)
    null.append(100 * np.mean([frame(x) == frame(y) and x != y for x, y in zip(sub.ref.values, h)]))
P(f"null (shuffled substitution pairs) tone-only share: mean {np.mean(null):.2f}%, 97.5th pct {np.percentile(null, 97.5):.2f}%")

P("\n== Tone confusion on tone-only substitutions (rows = tone in orig transcript, cols = tone after F0 flattening)")
to = sub[sub.tone_only]
P(pd.crosstab(to.tone_ref, to.tone_hyp).reindex(index=TONES, columns=TONES, fill_value=0).to_string())
P("\n== Per original tone: tone-only substitutions per 100 syllables of that tone (exposure from orig transcripts)")
expo = {t: 0 for t in TONES}
for s in df.ref_tone_counts:
    for t, c in json.loads(s).items():
        expo[t] += c
rate = {t: 100 * (to.tone_ref == t).sum() / max(1, expo[t]) for t in TONES}
P("   " + "  ".join(f"{t} {rate[t]:.2f} (n={expo[t]})" for t in TONES))
P("   -> share flipped to 'ngang' among tone-only subs: %.1f%%" % (100 * (to.tone_hyp == "ngang").mean() if len(to) else float("nan")))

P("\n== By accent / emotion (SylER %, tone-only share %)")
for col in ["accent", "emotion"]:
    for k, g in df.groupby(col):
        P(f"   {col}={k:10s} n={len(g):5d}  SylER {syler(g):5.1f}  tone-only {tshare(g):5.1f}")
big = df.speaker_id.value_counts().index[0]
g = df[df.speaker_id != big]
P(f"\n== Excluding dominant speaker ({big}): n={len(g)} SylER {syler(g):.1f} tone-only {tshare(g):.1f}")
(OUT / "v2_report.txt").write_text("\n".join(L), encoding="utf-8")
