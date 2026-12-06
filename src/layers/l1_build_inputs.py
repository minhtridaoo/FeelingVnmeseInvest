"""L1-build: dựng prompt SpeechCueLLM (R2 của Thực) cho ViSEC, 4 điều kiện cặp tối thiểu.

Đầu vào
  --parquet  visec_hf_mirror.parquet  (HF Vinh727/HusTep_ViSEC, 5.280 dòng, có audio bytes)
  --asr      asr_orig.jsonl           (PhoWhisper-medium, lần chạy Kaggle 4, 04/12/2026)
  --folds    v1_folds.csv             (5 fold StratifiedGroupKFold của V1: đã bỏ audio trùng/nhãn mâu thuẫn)
Đầu ra (--out)
  examples.parquet   1 dòng / (câu, điều kiện): prompt, vị trí ký tự của lời (lần 1 trong hội thoại, lần 2 trong câu hỏi
                     -- nằm SAU dòng mô tả), dòng mô tả giọng, nhãn, nhóm, fold
  prosody.csv        đặc trưng câu kiểu Praat (thô, z theo người nói, mức 0-4), người cho mô tả (donor)
  build_report.txt   bảng đếm + cảnh báo

Bốn điều kiện (cùng khuôn prompt speechcue đã train, chỉ đổi một thứ mỗi lần):
  T    lời + "No speech description is available for this utterance."   (= R2_control_masktest của Thực)
  TP   lời + mô tả giọng của chính câu đó
  TPs  lời + mô tả giọng của câu KHÁC cảm xúc (ưu tiên cùng người nói)    (tách nội dung giọng khỏi việc có thêm 1 dòng)
  P    lời bị thay bằng "..." + mô tả giọng thật                            (= R2_vonly của Thực)

Đặc trưng giọng: chép đúng pass1/pass2 + chuẩn hoá + 5 mức của notebook VAD_LLM_IEMOCAP_v3 (cell 8, 9).
Khác biệt bắt buộc (ghi trong report):
  - Tốc độ nói = số âm tiết ASR / khoảng hữu thanh (khung F0 đầu -> cuối). IEMOCAP dùng số nguyên âm MFA / khoảng từ MFA.
    Tiếng Việt mỗi âm tiết có đúng 1 hạt nhân nguyên âm nên số âm tiết ~ số nguyên âm. Mốc thời gian từ PhoWhisper
    không tin được (nhiều câu kết thúc ở 0,98 s) nên không dùng làm khoảng nói.
  - Ngưỡng 5 mức tính trên toàn bộ ViSEC (không dùng nhãn), vì ở đây chỉ suy luận, không train.

Chạy (Kaggle, CPU nhiều nhân; khoảng 3-8 phút):
  python l1_build_inputs.py --parquet visec_hf_mirror.parquet --asr asr_orig.jsonl --folds v1_folds.csv --out l1_inputs
Kiểm local: thêm --limit 30 (chỉ vài giây).
"""
import argparse
import io
import json
import re
import unicodedata
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--parquet", required=True)
ap.add_argument("--asr", required=True)
ap.add_argument("--folds", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--nproc", type=int, default=4)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--format", choices=["orig", "desc_first"], default="orig",
                help="orig = khuôn train của Thực; desc_first = dòng mô tả đặt TRƯỚC hội thoại (P1-I1)")
ap.add_argument("--pitch", choices=["raw", "tone_residual"], default="raw",
                help="raw = F0 của cả câu (như Thực); tone_residual = F0 sau khi trừ khuôn thanh điệu (P1-I3)")
ap.add_argument("--labels", choices=["iemocap5", "visec4"], default="iemocap5",
                help="danh sách nhãn trong câu hỏi: iemocap5 = 5 nhãn adapter IEMOCAP đã học (zero-shot, L1/P0/I3); "
                     "visec4 = 4 nhãn ViSEC (train trên ViSEC, P2/S6)")
ap.add_argument("--lang", choices=["en", "vi"], default="en",
                help="en = khuôn tiếng Anh của Thực; vi = hướng dẫn + mô tả giọng bằng tiếng Việt (P2B TP-vi). "
                     "Nhãn trả lời giữ token tiếng Anh để chỉ đổi ngôn ngữ prompt")
ap.add_argument("--desc", choices=["base", "rich"], default="base",
                help="base = 5 đặc trưng SpeechCue; rich = thêm khoảng cao độ, hướng cao độ cuối câu, độ trong giọng (HNR), "
                     "mức ngắt nghỉ (P2B I2)")
ap.add_argument("--syl_align", default="",
                help="I3: bảng âm tiết đã căn chỉnh (syllables_ctc.parquet của v1d_ctc_align.py: uid, syl, s, e) thay cho mốc "
                     "từ PhoWhisper (PREREG_ALIGN). Bỏ trống = mốc PhoWhisper như I3 gốc")
args = ap.parse_args()
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
REP = []


def P(*a):
    s = " ".join(str(x) for x in a)
    REP.append(s)
    print(s, flush=True)


# ------------------------------------------------------------------ chép nguyên văn từ notebook v3 của Thực (cell 3)
LABELS = ["happy", "sad", "neutral", "angry", "excited"] if args.labels == "iemocap5" else ["happy", "sad", "neutral", "angry"]
UFEATS = ["u_f0_mean", "u_f0_std", "u_int_mean", "u_int_std", "u_rate"]
# I2 (06/12/2026): 4 đặc trưng mới, cùng cách chuẩn hoá theo người nói + 5 mức. Luôn tính (rẻ) để log mốc logistic 5 vs 9
XFEATS = ["u_f0_range", "u_f0_end", "u_voiced", "u_hnr"]
LEVEL = ["very low", "low", "moderate", "high", "very high"]
K_BINS = 5
MIN_SPK_UTTS = 10  # cell 9: người nói < 10 câu -> thống kê toàn cục


def quantile_edges(x, k):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    return np.quantile(x, np.linspace(0, 1, k + 1)[1:-1])


def to_bin(x, edges):
    x = np.asarray(x, float)
    b = np.searchsorted(edges, np.nan_to_num(x, nan=0.0), side="right")
    return np.where(np.isnan(x), -1, b).astype(int)


def speechcue_sentence(b):
    parts = []
    if b["u_f0_mean"] >= 0:
        p = f"{LEVEL[b['u_f0_mean']]} pitch"
        if b["u_f0_std"] >= 0:
            p += f" with {LEVEL[b['u_f0_std']]} variation"
        parts.append(p)
    if b["u_int_mean"] >= 0:
        v = f"{LEVEL[b['u_int_mean']]} volume"
        if b["u_int_std"] >= 0:
            v += f" with {LEVEL[b['u_int_std']]} variation"
        parts.append(v)
    if b["u_rate"] >= 0:
        parts.append(f"{LEVEL[b['u_rate']]} speaking rate")
    if not parts:
        return None
    return "The speaker speaks with " + ", ".join(parts) + "."


LEVEL_VI = ["rất thấp", "thấp", "trung bình", "cao", "rất cao"]
RATE_VI = ["rất chậm", "chậm", "vừa phải", "nhanh", "rất nhanh"]
RANGE_EN = ["very narrow", "narrow", "moderate", "wide", "very wide"]
RANGE_VI = ["rất hẹp", "hẹp", "vừa", "rộng", "rất rộng"]
END_EN = ["falls sharply", "falls slightly", "stays level", "rises slightly", "rises sharply"]
END_VI = ["hạ mạnh", "hạ nhẹ", "giữ ngang", "lên nhẹ", "lên mạnh"]
HNR_EN = ["very breathy", "breathy", "moderately clear", "clear", "very clear"]
HNR_VI = ["rất hơi (khàn)", "hơi khàn", "khá trong", "trong", "rất trong"]
PAUSE_EN = ["very many", "many", "some", "few", "very few"]      # theo mức tỉ lệ hữu thanh: thấp = nhiều ngắt
PAUSE_VI = ["rất nhiều", "nhiều", "một số", "ít", "rất ít"]


def speechcue_sentence_vi(b):
    parts = []
    if b["u_f0_mean"] >= 0:
        p = f"cao độ {LEVEL_VI[b['u_f0_mean']]}"
        if b["u_f0_std"] >= 0:
            p += f" với độ biến thiên {LEVEL_VI[b['u_f0_std']]}"
        parts.append(p)
    if b["u_int_mean"] >= 0:
        v = f"âm lượng {LEVEL_VI[b['u_int_mean']]}"
        if b["u_int_std"] >= 0:
            v += f" với độ biến thiên {LEVEL_VI[b['u_int_std']]}"
        parts.append(v)
    if b["u_rate"] >= 0:
        parts.append(f"tốc độ nói {RATE_VI[b['u_rate']]}")
    if not parts:
        return None
    return "Người nói nói với " + ", ".join(parts) + "."


def rich_sentence(b, lang):
    """I2: câu thứ hai của mô tả, từ 4 đặc trưng mới (bỏ phần nào thiếu)."""
    en = lang == "en"
    parts = []
    if b["u_f0_range"] >= 0:
        parts.append((f"the pitch range is {RANGE_EN[b['u_f0_range']]}") if en else f"khoảng cao độ {RANGE_VI[b['u_f0_range']]}")
    if b["u_f0_end"] >= 0:
        parts.append((f"the pitch {END_EN[b['u_f0_end']]} at the end") if en else f"cao độ {END_VI[b['u_f0_end']]} ở cuối câu")
    if b["u_hnr"] >= 0:
        parts.append((f"the voice is {HNR_EN[b['u_hnr']]}") if en else f"giọng {HNR_VI[b['u_hnr']]}")
    if b["u_voiced"] >= 0:
        parts.append((f"there are {PAUSE_EN[b['u_voiced']]} pauses") if en else f"có {PAUSE_VI[b['u_voiced']]} chỗ ngắt")
    if not parts:
        return None
    s_ = ", ".join(parts[:-1]) + (", and " if en else ", và ") + parts[-1] if len(parts) > 1 else parts[0]
    return s_[0].upper() + s_[1:] + "."


def describe(b):
    base = speechcue_sentence(b) if args.lang == "en" else speechcue_sentence_vi(b)
    if args.desc == "rich":
        extra = rich_sentence(b, args.lang)
        if base and extra:
            return base + " " + extra
        return base or extra
    return base


NO_UTT_LINE = ("No speech description is available for this utterance." if args.lang == "en"
               else "Không có mô tả giọng nói cho câu này.")
Q_PREFIX = "Please select the emotional label of " if args.lang == "en" else "Hãy chọn nhãn cảm xúc của "


def build_prompt(ctx_lines, target_line, desc_lines):
    """build_prompt(mode='speechcue') của v3, bỏ các nhánh không dùng. Trả thêm vị trí ký tự để gộp token.
    --format desc_first: dòng mô tả lên trước hội thoại (tiêu đề không chứa lời) để token lời 'thấy' được giọng."""
    conv = "\n".join(list(ctx_lines) + [target_line])
    if args.lang == "vi":
        return build_prompt_vi(conv, target_line, desc_lines)
    s = "Now you are an expert in sentiment and emotional analysis.\n"
    if args.format == "desc_first":
        s += "Speech Descriptions of Speaker_0:\n"
        d0 = len(s)
        s += "\n".join(desc_lines)
        d1 = len(s)
        s += "\n"
        s += ("The following conversation noted between '### ###' involves several speakers.\n"
              f"### {conv} ###\n")
    else:
        s += ("The following conversation noted between '### ###' involves several speakers.\n"
              f"### {conv} ###\n")
        s += f"Speech Descriptions of {target_line}:\n"
        d0 = len(s)
        s += "\n".join(desc_lines)
        d1 = len(s)
        s += "\n"
    basis = "the context and the acoustic features"
    s += (f"Please select the emotional label of {target_line} based on {basis}.\n"
          f"Please output ONLY ONE label from <{', '.join(LABELS)}>.\n"
          "Output the emotion label prediction in <answer> </answer> tags.")
    return s, (d0, d1)


def build_prompt_vi(conv, target_line, desc_lines):
    """P2B TP-vi: cùng cấu trúc khuôn speechcue (mô tả sau hội thoại), câu chữ tiếng Việt; nhãn giữ tiếng Anh."""
    s = "Bây giờ bạn là chuyên gia phân tích cảm xúc.\n"
    s += ("Đoạn hội thoại dưới đây nằm giữa '### ###' và có thể có nhiều người nói.\n"
          f"### {conv} ###\n")
    s += f"Mô tả giọng nói của {target_line}:\n"
    d0 = len(s)
    s += "\n".join(desc_lines)
    d1 = len(s)
    s += "\n"
    s += (f"{Q_PREFIX}{target_line} dựa trên ngữ cảnh và các đặc trưng âm học.\n"
          f"Chỉ trả lời ĐÚNG MỘT nhãn trong <{', '.join(LABELS)}>.\n"
          "Đặt nhãn dự đoán trong thẻ <answer> </answer>.")
    return s, (d0, d1)


# ------------------------------------------------------------------ lời ASR
def is_viet_syllable(s):
    s = "".join(ch for ch in s if ch.isalpha()).lower()
    return len(s) > 0 and s != "unk"


def clean_vi_text(t):
    t = unicodedata.normalize("NFC", str(t))
    t = re.sub(r"\bunk\b\.?", " ", t)          # token ảo giác của PhoWhisper
    t = re.sub(r"\.{2,}", ".", t)              # "quá......" -> "quá."
    t = t.replace('"', "'")                     # dấu " là ký tự phân cách trong khuôn prompt
    t = re.sub(r"\s+", " ", t).strip()
    t = re.sub(r"^[\s\.,]+", "", t)
    return t


folds = pd.read_csv(args.folds, dtype={"uid": str}, encoding="utf-8-sig")
P(f"folds: {len(folds)} clips, {folds.group.nunique()} groups, emotions {folds.emotion.value_counts().to_dict()}")
asr = {}
for line in Path(args.asr).read_text(encoding="utf-8").splitlines():
    d = json.loads(line)
    if d.get("ok"):
        asr[d["uid"]] = d
P(f"asr ok rows: {len(asr)}")

keep = folds[folds.uid.isin(asr.keys())].copy()
if args.limit:
    keep = keep.groupby("emotion", group_keys=False).head(max(1, args.limit // 4)).head(args.limit)
keep["text"] = [clean_vi_text(asr[u]["text"]) for u in keep.uid]
keep["n_syl"] = [sum(is_viet_syllable(p) for w in asr[u]["words"] for p in str(w["w"]).split()) for u in keep.uid]
empty = keep.text.str.replace(r"[^\w]", "", regex=True).str.len() == 0
P(f"clips used: {len(keep)}; empty text after cleaning: {int(empty.sum())} (bị loại)")
keep = keep[~empty].reset_index(drop=True)
P("text length (chars) median:", float(keep.text.str.len().median()), "| n_syl median:", float(keep.n_syl.median()))

# ------------------------------------------------------------------ audio -> đặc trưng Praat (cell 8 của v3)
import soundfile as sf

want = set(keep.uid)
df = pd.read_parquet(args.parquet, columns=["path", "speaker_id"])
audio = {}
for a in df["path"]:
    uid = Path(a["path"]).stem
    if uid in want:
        y, sr = sf.read(io.BytesIO(a["bytes"]), dtype="float32", always_2d=False)
        if y.ndim > 1:
            y = y.mean(axis=1)
        audio[uid] = (y, sr)
del df
miss = want - set(audio)
assert not miss, f"thiếu audio cho {len(miss)} uid, ví dụ {sorted(miss)[:5]}"


def st(f):
    return 12 * np.log2(f / 100.0)


def pass1(args_):
    uid, y, sr = args_
    import parselmouth
    try:
        p = parselmouth.Sound(y.astype(np.float64), sampling_frequency=sr).to_pitch_ac(
            time_step=0.01, pitch_floor=50, pitch_ceiling=700)
        f = p.selected_array["frequency"]
        return uid, f[f > 0], None
    except Exception as e:
        return uid, None, repr(e)


def pass2(args_):
    uid, y, sr, floor, ceil, n_syl = args_
    import parselmouth
    try:
        snd = parselmouth.Sound(y.astype(np.float64), sampling_frequency=sr)
        p = snd.to_pitch_ac(time_step=0.01, pitch_floor=floor, pitch_ceiling=ceil)
        pt, pf = p.xs(), p.selected_array["frequency"]
        it = snd.to_intensity(minimum_pitch=floor, time_step=0.01)
        itx, itv = it.xs(), it.values[0]
        v = pf > 0
        if v.sum() >= 2:
            s0, e0 = float(pt[v][0]), float(pt[v][-1])
        else:
            s0, e0 = 0.0, float(snd.duration)
        m = (pt >= s0) & (pt <= e0) & v
        fs = st(pf[m])
        mi = (itx >= s0) & (itx <= e0)
        iv = itv[mi]
        # I2: khoảng cao độ (p90 - p10, semitone); độ dốc cao độ ở 30% khung hữu thanh cuối (semitone/s);
        # tỉ lệ khung hữu thanh trong khoảng nói (thấp = nhiều ngắt / vô thanh); HNR trung bình (dB, chỉ khung hữu thanh)
        f_rng = float(np.percentile(fs, 90) - np.percentile(fs, 10)) if len(fs) >= 5 else np.nan
        tv = pt[m]
        k_end = max(3, int(round(0.3 * len(fs))))
        f_end = float(np.polyfit(tv[-k_end:], fs[-k_end:], 1)[0]) if len(fs) >= 6 and np.ptp(tv[-k_end:]) > 0 else np.nan
        in_span = (pt >= s0) & (pt <= e0)
        f_voi = float(v[in_span].mean()) if in_span.sum() >= 2 else np.nan
        try:
            hv = snd.to_harmonicity_cc(time_step=0.01, minimum_pitch=floor).values[0]
            hv = hv[hv > -199]
            f_hnr = float(hv.mean()) if len(hv) else np.nan
        except Exception:
            f_hnr = np.nan
        return dict(uid=uid, u_f0_range=f_rng, u_f0_end=f_end, u_voiced=f_voi, u_hnr=f_hnr,
                    u_f0_mean=fs.mean() if len(fs) else np.nan,
                    u_f0_std=fs.std() if len(fs) >= 2 else np.nan,
                    u_int_mean=iv.mean() if len(iv) else np.nan,
                    u_int_std=iv.std() if len(iv) >= 2 else np.nan,
                    u_rate=(n_syl / (e0 - s0)) if (e0 > s0 and n_syl > 0) else np.nan,
                    span=e0 - s0, voiced=int(v.sum()), floor=floor, ceil=ceil,
                    **({"trk_t": pt.astype(np.float32), "trk_f": pf.astype(np.float32)} if args.pitch == "tone_residual" else {})), None
    except Exception as e:
        return None, f"{uid}: {e!r}"


spk_of = dict(zip(keep.uid, keep.speaker_id))
nsyl_of = dict(zip(keep.uid, keep.n_syl))
def pmap(fn, items, chunksize):
    """Linux (Kaggle) dùng fork -> Pool. --nproc 1 chạy tuần tự (Windows không fork được script không có __main__)."""
    if args.nproc <= 1:
        return [fn(x) for x in items]
    with Pool(args.nproc) as pool:
        return pool.map(fn, items, chunksize=chunksize)


r1 = pmap(pass1, [(u, *audio[u]) for u in keep.uid], 32)
f0_by_spk = defaultdict(list)
for u, f, err in r1:
    if err:
        P("pass1 error", u, err)
        continue
    f0_by_spk[spk_of[u]].append(f)
bounds = {}
n_default = 0
for s in keep.speaker_id.unique():
    arr = f0_by_spk.get(s, [])
    f = np.concatenate(arr) if arr else np.array([])
    if len(f) >= 200:
        q15, q85 = np.quantile(f, [0.15, 0.85])
        bounds[s] = (float(max(40, 0.75 * q15)), float(min(800, 1.5 * q85)))
    else:
        bounds[s] = (50.0, 700.0)
        n_default += 1
P(f"speakers: {len(bounds)}; dùng ngưỡng mặc định 50-700 Hz (<200 khung hữu thanh): {n_default}")
r2 = pmap(pass2, [(u, *audio[u], *bounds[spk_of[u]], nsyl_of[u]) for u in keep.uid], 16)
rows, errs = [], []
for d, err in r2:
    (errs.append(err) if err else rows.append(d))
for e in errs[:10]:
    P("pass2 error", e)
UF = pd.DataFrame(rows)
P(f"pass2 ok {len(UF)} / {len(keep)}; NaN per feature: {UF[UFEATS + XFEATS].isna().sum().to_dict()}")
UF = keep[["uid", "speaker_id", "group", "emotion", "accent", "fold", "text", "n_syl"]].merge(UF, on="uid", how="left")

# ------------------------------------------------------------------ I3: pitch sau khi trừ khuôn thanh điệu (theo V1b)
TONE_MARKS = {"̀": "huyen", "́": "sac", "̉": "hoi", "̃": "nga", "̣": "nang"}
PTS = [0.1, 0.3, 0.5, 0.7, 0.9]


def syllable_tone(s):
    for ch in unicodedata.normalize("NFD", s.lower()):
        if ch in TONE_MARKS:
            return TONE_MARKS[ch]
    return "ngang"


if args.pitch == "tone_residual":
    if args.syl_align:
        _SA = pd.read_parquet(args.syl_align, columns=["uid", "syl", "s", "e"])
        _SA = {u: list(zip(g.syl, g.s.astype(float), g.e.astype(float))) for u, g in _SA.groupby("uid")}
        P(f"I3: mốc âm tiết từ {args.syl_align} ({len(_SA)} câu)")

    def syl_spans(uid):
        """[(âm tiết, đầu, cuối)]: từ bảng căn chỉnh (--syl_align) hoặc mốc từ PhoWhisper chia đều theo số âm tiết."""
        if args.syl_align:
            return [(w, a, b) for w, a, b in _SA.get(uid, []) if b > a and is_viet_syllable(w)]
        out = []
        for w in asr[uid]["words"]:
            if w.get("s") is None or w.get("e") is None:
                continue
            parts = [p_ for p_ in str(w["w"]).split() if is_viet_syllable(p_)]
            s0, e0 = float(w["s"]), float(w["e"])
            if not parts or e0 <= s0:
                continue
            span = (e0 - s0) / len(parts)
            out += [(p_, s0 + j * span, s0 + (j + 1) * span) for j, p_ in enumerate(parts)]
        return out

    # 1) semitone so với trung vị F0 của người nói (mọi khung hữu thanh, không dùng nhãn)
    spk_med = {}
    for s, g in UF.groupby("speaker_id"):
        v = np.concatenate([f[f > 0] for f in g["trk_f"] if isinstance(f, np.ndarray)] or [np.array([])])
        spk_med[s] = float(np.median(v)) if len(v) else np.nan
    # 2) 5 điểm F0 trong mỗi âm tiết, theo mốc thời gian PhoWhisper (chia đều nếu 1 "từ" dính nhiều âm tiết)
    syl = []
    for r in UF.itertuples():
        if not isinstance(r.trk_f, np.ndarray) or not np.isfinite(spk_med.get(r.speaker_id, np.nan)):
            continue
        stv = np.where(r.trk_f > 0, 12 * np.log2(np.maximum(r.trk_f, 1e-6) / spk_med[r.speaker_id]), np.nan)
        for p, a, b in syl_spans(r.uid):
            vals = []
            for q in PTS:
                i = int(np.searchsorted(r.trk_t, a + q * (b - a)))
                win = stv[max(0, i - 1): i + 2]
                vals.append(np.nanmean(win) if np.isfinite(win).any() else np.nan)
            syl.append((r.uid, r.fold, r.accent, syllable_tone(p), *vals))
    SY = pd.DataFrame(syl, columns=["uid", "fold", "accent", "tone"] + [f"p{i}" for i in range(5)])
    pc = [f"p{i}" for i in range(5)]
    # 3) khuôn thanh = trung bình theo (vùng, thanh, điểm), học trên 4 fold còn lại (cross-fit, như V1b); thiếu thì (thanh, điểm)
    tmpl = np.full((len(SY), 5), np.nan)
    for f in range(5):
        tr, te = SY.fold != f, SY.fold == f
        g1 = SY[tr].groupby(["accent", "tone"])[pc].agg(["mean", "count"])
        g2 = SY[tr].groupby("tone")[pc].mean()
        for k in np.where(te)[0]:
            ac, tn = SY.accent.iat[k], SY.tone.iat[k]
            for i, c in enumerate(pc):
                if (ac, tn) in g1.index and g1.loc[(ac, tn), (c, "count")] >= 20:
                    tmpl[k, i] = g1.loc[(ac, tn), (c, "mean")]
                elif tn in g2.index:
                    tmpl[k, i] = g2.loc[tn, c]
    raw_pts = SY[pc].values
    res = raw_pts - tmpl
    ok = np.isfinite(raw_pts) & np.isfinite(tmpl)
    r2 = 1 - np.var(res[ok]) / np.var(raw_pts[ok])
    P(f"I3: {len(SY)} âm tiết / {SY.uid.nunique()} câu; R² của khuôn thanh trên mọi điểm F0 (cross-fit) = {r2:.3f}"
      " (V1 báo 0,108 trên biến thiên trong câu; ở đây gộp cả độ cao chung nên có thể khác)")
    SY["res"] = list(res)
    agg = {}
    for u, g in SY.groupby("uid"):
        v = np.concatenate(g["res"].tolist())
        v = v[np.isfinite(v)]
        agg[u] = (v.mean() if len(v) else np.nan, v.std() if len(v) >= 2 else np.nan)
    UF["u_f0_mean_raw"], UF["u_f0_std_raw"] = UF.u_f0_mean, UF.u_f0_std
    UF["u_f0_mean"] = UF.uid.map(lambda u: agg.get(u, (np.nan, np.nan))[0])
    UF["u_f0_std"] = UF.uid.map(lambda u: agg.get(u, (np.nan, np.nan))[1])
    P(f"I3: câu không có điểm pitch hợp lệ (mô tả sẽ bỏ phần pitch): {int(UF.u_f0_mean.isna().sum())}")
    P("I3: tương quan với pitch thô — mean %.2f, std %.2f" % (UF[["u_f0_mean", "u_f0_mean_raw"]].corr().iat[0, 1],
                                                             UF[["u_f0_std", "u_f0_std_raw"]].corr().iat[0, 1]))
UF = UF.drop(columns=[c for c in ("trk_t", "trk_f") if c in UF.columns])

# ------------------------------------------------------------------ chuẩn hoá theo người nói + 5 mức (cell 9 của v3)
s_n = UF.groupby("speaker_id").uid.transform("size")
for f in UFEATS + XFEATS:
    mu, sd = UF.groupby("speaker_id")[f].transform("mean"), UF.groupby("speaker_id")[f].transform("std")
    gm, gs = UF[f].mean(), UF[f].std()
    small = (s_n < MIN_SPK_UTTS) | sd.isna() | (sd == 0)
    UF[f + "_z"] = np.where(small, (UF[f] - gm) / gs, (UF[f] - mu) / sd)
edges = {f: quantile_edges(UF[f + "_z"], K_BINS).tolist() for f in UFEATS + XFEATS}
for f in UFEATS + XFEATS:
    UF[f + "_b"] = to_bin(UF[f + "_z"], np.array(edges[f]))
UF["desc"] = [describe({f: int(r[f + "_b"]) for f in UFEATS + XFEATS}) for _, r in UF.iterrows()]
P(f"mô tả: lang={args.lang}, desc={args.desc}")
P(f"speakers with >= {MIN_SPK_UTTS} clips (z theo người nói): {int((UF.groupby('speaker_id').size() >= MIN_SPK_UTTS).sum())}; "
  f"clips z toàn cục: {int((s_n < MIN_SPK_UTTS).sum())}")
P("no description (all features NaN):", int(UF.desc.isna().sum()))
P("bin counts:", {f: np.bincount(UF[f + '_b'][UF[f + '_b'] >= 0], minlength=5).tolist() for f in UFEATS + XFEATS})
P("mean z by emotion (kiểm chiều: angry/happy phải cao hơn sad về volume/pitch):\n" +
  UF.groupby("emotion")[[f + "_z" for f in UFEATS + XFEATS]].mean().round(2).to_string())
# mốc ngoài LLM: logistic trên 5 đặc trưng (z và 5 mức), cùng 5 fold V1 -> L1 khuôn gốc cho 37,6 / 37,2
try:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    for name, cols, enc in [("z", [f + "_z" for f in UFEATS], StandardScaler()),
                            ("5 mức", [f + "_b" for f in UFEATS], OneHotEncoder(handle_unknown="ignore")),
                            ("z, 9 đặc trưng I2", [f + "_z" for f in UFEATS + XFEATS], StandardScaler()),
                            ("5 mức, 9 đặc trưng I2", [f + "_b" for f in UFEATS + XFEATS], OneHotEncoder(handle_unknown="ignore"))]:
        X = np.nan_to_num(UF[cols].values.astype(float))
        pr = np.empty(len(UF), dtype=object)
        for f in range(5):
            tr, te = UF.fold.values != f, UF.fold.values == f
            if tr.sum() and te.sum():
                m = make_pipeline(enc, LogisticRegression(max_iter=2000, class_weight="balanced")).fit(X[tr], UF.emotion.values[tr])
                pr[te] = m.predict(X[te])
        okm = pr != None  # noqa: E711
        P(f"mốc logistic ngoài LLM ({name}, pitch={args.pitch}): macro-F1 "
          f"{100 * f1_score(UF.emotion.values[okm], pr[okm].astype(str), average='macro'):.1f}")
except Exception as e:
    P("bỏ qua mốc logistic:", repr(e))

# ------------------------------------------------------------------ người cho mô tả (donor) cho TPs
rng = np.random.default_rng(args.seed)
has_desc = UF.desc.notna()
pool_df = UF[has_desc]
by_spk = {k: g for k, g in pool_df.groupby("speaker_id")}
by_ag = {k: g for k, g in pool_df.groupby("accent")}
donor, level = [], []
for _, r in UF.iterrows():
    c = by_spk.get(r.speaker_id)
    c = c[(c.emotion != r.emotion)] if c is not None else None
    lv = "same_speaker"
    if c is None or len(c) == 0:
        c = by_ag.get(r.accent)
        c = c[(c.emotion != r.emotion) & (c.speaker_id != r.speaker_id)]
        lv = "same_accent"
    if len(c) == 0:
        c = pool_df[pool_df.emotion != r.emotion]
        lv = "any"
    donor.append(c.uid.iloc[int(rng.integers(len(c)))])
    level.append(lv)
UF["donor_uid"], UF["donor_level"] = donor, level
dmap = dict(zip(UF.uid, UF.desc))
UF["donor_desc"] = UF.donor_uid.map(dmap)
UF["donor_same_desc"] = UF.donor_desc == UF.desc
P("donor level:", UF.donor_level.value_counts().to_dict(), "| donor desc == own desc:", int(UF.donor_same_desc.sum()))
for f in UFEATS:
    UF["donor_" + f + "_z"] = UF.donor_uid.map(dict(zip(UF.uid, UF[f + "_z"])))

# ------------------------------------------------------------------ prompt cho 4 điều kiện
ex = []
for _, r in UF.iterrows():
    own = r.desc if isinstance(r.desc, str) else NO_UTT_LINE
    variants = {"T": (r.text, NO_UTT_LINE), "TP": (r.text, own), "TPs": (r.text, r.donor_desc), "P": ("...", own)}
    for cond, (txt, dline) in variants.items():
        tl = f'Speaker_0:"{txt}"'
        prompt, (d0, d1) = build_prompt([], tl, [dline])
        t0 = prompt.index("### " + tl) + len('### Speaker_0:"')
        t1 = t0 + len(txt)
        q0 = prompt.index(Q_PREFIX + tl) + len(Q_PREFIX + 'Speaker_0:"')
        q1 = q0 + len(txt)
        assert prompt[t0:t1] == txt and prompt[q0:q1] == txt and prompt[d0:d1] == dline and d1 < q0
        ex.append(dict(uid=r.uid, cond=cond, fmt=args.format, labels=args.labels, pitch=args.pitch, lang=args.lang, desc_kind=args.desc, prompt=prompt, text_c0=t0, text_c1=t1, text2_c0=q0, text2_c1=q1,
                       desc_c0=d0, desc_c1=d1,
                       has_text=cond != "P", has_desc=(cond != "T") and dline != NO_UTT_LINE,
                       gold=r.emotion, speaker_id=int(r.speaker_id), group=r.group, fold=int(r.fold), accent=r.accent))
EX = pd.DataFrame(ex)
EX.to_parquet(OUT / "examples.parquet", index=False)
UF.to_csv(OUT / "prosody.csv", index=False, encoding="utf-8-sig")
json.dump({"edges": edges, "bounds": {str(k): v for k, v in bounds.items()}, "n_clips": len(UF)},
          open(OUT / "norm.json", "w"), indent=1)
P(f"examples: {len(EX)} rows = {EX.uid.nunique()} clips x {EX.cond.nunique()} conds")
P("sample TP prompt:\n" + EX[EX.cond == "TP"].prompt.iloc[0])
(OUT / "build_report.txt").write_text("\n".join(REP), encoding="utf-8")
print("BUILD OK")
