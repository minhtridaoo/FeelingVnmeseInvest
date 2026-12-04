"""V0 - Kiểm dữ liệu ViSEC + trích F0 cho V1.

Đầu vào : <data_dir>/visec_hf_mirror.parquet  (HF mirror Vinh727/HusTep_ViSEC, 5.280 dòng)
Đầu ra  : <out_dir>/v0_meta.csv        (1 dòng / câu: id, speaker, accent, gender, emotion, dur, sr, rms, voiced_frac, f0 stats)
          <out_dir>/v0_f0.npz          (đường F0 10 ms / câu, Hz, 0 = không hữu thanh)
          <out_dir>/v0_report.txt      (bảng đếm, kiểm trùng, cảnh báo)

Chạy: PYTHONIOENCODING=utf-8 python -E -P v0_audit_visec.py <data_dir> <out_dir>
Chỉ CPU, nhẹ (parselmouth). Không huấn luyện gì.
"""
import hashlib
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import parselmouth
import soundfile as sf

data_dir, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
out_dir.mkdir(parents=True, exist_ok=True)

df = pd.read_parquet(data_dir / "visec_hf_mirror.parquet")
lines = []
P = lambda *a: lines.append(" ".join(str(x) for x in a))

P("rows", len(df), "cols", list(df.columns))

rows, f0s = [], {}
for i, r in df.iterrows():
    audio = r["path"]
    b = audio["bytes"]
    y, sr = sf.read(io.BytesIO(b), dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    h = hashlib.md5(y.tobytes()).hexdigest()
    snd = parselmouth.Sound(y.astype(np.float64), sampling_frequency=sr)
    # floor/ceiling rộng để chứa cả giọng nam/nữ; chuẩn hoá theo người nói làm ở V1
    pitch = snd.to_pitch_ac(time_step=0.01, pitch_floor=60, pitch_ceiling=600)
    f0 = pitch.selected_array["frequency"].astype(np.float32)
    v = f0[f0 > 0]
    uid = Path(audio["path"]).stem  # cột index KHÔNG duy nhất (4.755 giá trị / 5.280 dòng); tên file wav thì duy nhất
    f0s[uid] = f0
    rows.append(dict(
        uid=uid, index=int(r["index"]), speaker_id=int(r["speaker_id"]), accent=r["accent"],
        gender=r["gender"], emotion=r["emotion"], emotion_id=int(r["emotion_id"]),
        duration_meta=float(r["duration"]), dur=len(y) / sr, sr=sr,
        src_path=audio.get("path"), md5=h,
        rms=float(np.sqrt(np.mean(y ** 2))), peak=float(np.max(np.abs(y))),
        voiced_frac=float((f0 > 0).mean()) if len(f0) else 0.0,
        f0_med=float(np.median(v)) if len(v) else np.nan,
        f0_sd_st=float(np.std(12 * np.log2(v / np.median(v)))) if len(v) > 2 else np.nan,
    ))
    if i % 500 == 0:
        print(i, flush=True)

m = pd.DataFrame(rows)
assert m.uid.is_unique, "uid phải duy nhất"
P("== index column unique values:", int(m["index"].nunique()), "/", len(m), "(KHÔNG dùng index làm khoá)")
m.to_csv(out_dir / "v0_meta.csv", index=False, encoding="utf-8-sig")
np.savez_compressed(out_dir / "v0_f0.npz", **f0s)

P("\n== Sample rate", m.sr.value_counts().to_dict())
P("== Duration (s): mean %.2f median %.2f min %.2f max %.2f total %.2f h" % (
    m.dur.mean(), m.dur.median(), m.dur.min(), m.dur.max(), m.dur.sum() / 3600))
P("== |dur - duration_meta| > 0.05 s:", int((abs(m.dur - m.duration_meta) > 0.05).sum()))
P("== Speakers:", m.speaker_id.nunique())
P("\n== emotion counts\n" + m.emotion.value_counts().to_string())
P("\n== accent x emotion\n" + pd.crosstab(m.accent, m.emotion, margins=True).to_string())
P("\n== gender x emotion\n" + pd.crosstab(m.gender, m.emotion, margins=True).to_string())
P("\n== speakers per accent\n" + m.groupby("accent").speaker_id.nunique().to_string())
spk = m.groupby("speaker_id").agg(n=("uid", "size"), n_emo=("emotion", "nunique"),
                                  accent=("accent", lambda s: s.nunique()), gender=("gender", lambda s: s.nunique()))
P("\n== utterances per speaker: " + spk.n.describe().round(1).to_dict().__repr__())
P("== speakers with >1 accent label:", int((spk.accent > 1).sum()), "| >1 gender label:", int((spk.gender > 1).sum()))
P("== distribution of #emotions per speaker:", spk.n_emo.value_counts().sort_index().to_dict())
dup = m[m.duplicated("md5", keep=False)]
P("\n== exact-duplicate audio (same samples):", len(dup), "rows in", dup.md5.nunique(), "groups")
if len(dup):
    g = dup.groupby("md5").agg(n=("uid", "size"), emos=("emotion", lambda s: "|".join(sorted(set(s)))),
                               spk=("speaker_id", lambda s: "|".join(map(str, sorted(set(s))))))
    P("   groups with conflicting emotion labels:", int((g.emos.str.contains(r"\|")).sum()))
    P("   groups spanning >1 speaker id:", int((g.spk.str.contains(r"\|")).sum()))
P("\n== voiced fraction: median %.2f; clips with <10%% voiced frames: %d" % (
    m.voiced_frac.median(), int((m.voiced_frac < 0.10).sum())))
P("== clips shorter than 1.0 s:", int((m.dur < 1.0).sum()), "| near-silent (rms<1e-3):", int((m.rms < 1e-3).sum()))
P("== clipped (peak>=0.999):", int((m.peak >= 0.999).sum()))
P("\n== F0 SD (semitones, within clip) by emotion\n" + m.groupby("emotion").f0_sd_st.describe().round(2).to_string())
P("\n== F0 SD by accent\n" + m.groupby("accent").f0_sd_st.describe().round(2).to_string())
P("\n== src_path sample:", m.src_path.head(3).tolist())

(out_dir / "v0_report.txt").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
