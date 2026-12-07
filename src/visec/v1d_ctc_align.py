"""V1d: căn chỉnh âm tiết bằng CTC forced alignment (wav2vec2 tiếng Việt) thay cho mốc từ của PhoWhisper (PREREG_ALIGN).

Vì sao: V1c (05/12) cho R²(thanh) của độ dốc F0 âm tiết = 0,007 với mốc PhoWhisper -> mốc không khớp âm tiết thật.
MFA cần conda/Kaldi (khó trên Kaggle); CTC chỉ cần transformers + numpy, Viterbi tự viết (không phụ thuộc torchaudio).

Cách làm (mỗi câu):
  1. lời = lời PhoWhisper đã làm sạch như builder; âm tiết = các phần có chữ (bỏ 'unk'); ký tự không có trong vocab bị bỏ
  2. emission = log_softmax(wav2vec2(audio 16 kHz)); chuỗi nhãn = ký tự các âm tiết nối bằng '|'
  3. Viterbi CTC chuẩn (chèn blank, cho phép nhảy qua blank giữa 2 ký tự khác nhau) -> khung của từng ký tự
  4. âm tiết = [khung đầu ký tự đầu, khung cuối ký tự cuối + 1] x 20 ms
  5. 5 điểm F0 (10/30/50/70/90%) trong âm tiết, semitone so với trung vị F0 của người nói (như V1/I3)
Đầu ra (--out): syllables_ctc.parquet (cùng cột với v1_syllables.parquet: uid,k,pos,syl,tone,accent,s,e,p0..p4,voiced_pts
                + score), align_report.txt
Đánh giá: python src/visec/v1c_syllable_tone_slope.py --syllables <cũ> <mới>  (cùng tập câu)

Chạy (Kaggle, GPU nếu có; CPU cũng được):
  python v1d_ctc_align.py --parquet visec_hf_mirror.parquet --asr asr_orig.jsonl --folds v1_folds.csv --out align_ctc
Kiểm local: --limit 5
"""
import argparse
import io
import json
import re
import time
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--parquet", required=True)
ap.add_argument("--asr", required=True)
ap.add_argument("--folds", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--model", default="nguyenvulebinh/wav2vec2-base-vietnamese-250h")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--min_char_cov", type=float, default=0.95, help="DỪNG nếu tỉ lệ ký tự có trong vocab thấp hơn")
args = ap.parse_args()
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
REP = []


def P(*a):
    s = " ".join(str(x) for x in a)
    REP.append(s)
    print(s, flush=True)


TONE_MARKS = {"̀": "huyen", "́": "sac", "̉": "hoi", "̃": "nga", "̣": "nang"}
PTS = [0.1, 0.3, 0.5, 0.7, 0.9]
FRAME = 0.02  # wav2vec2: 320 mẫu ở 16 kHz


def syllable_tone(s):
    for ch in unicodedata.normalize("NFD", s.lower()):
        if ch in TONE_MARKS:
            return TONE_MARKS[ch]
    return "ngang"


def is_viet_syllable(s):
    s = "".join(ch for ch in s if ch.isalpha()).lower()
    return len(s) > 0 and s != "unk"


def clean_vi_text(t):  # như l1_build_inputs.py
    t = unicodedata.normalize("NFC", str(t))
    t = re.sub(r"\bunk\b\.?", " ", t)
    t = re.sub(r"\.{2,}", ".", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def ctc_viterbi(lp, labels, blank):
    """lp [T, V] log-prob; labels: list id (không blank). Trả mảng [T] chỉ số trạng thái (lẻ = ký tự thứ (s-1)//2), điểm."""
    T, N = lp.shape[0], len(labels)
    ext = np.full(2 * N + 1, blank, dtype=np.int64)
    ext[1::2] = labels
    S = len(ext)
    can_skip = np.zeros(S, bool)
    can_skip[3::2] = ext[3::2] != ext[1:-2:2]   # nhảy qua blank chỉ khi 2 ký tự khác nhau
    dp = np.full((T, S), -np.inf)
    bp = np.zeros((T, S), dtype=np.int8)
    dp[0, 0] = lp[0, ext[0]]
    if S > 1:
        dp[0, 1] = lp[0, ext[1]]
    for t in range(1, T):
        prev = dp[t - 1]
        c0 = prev
        c1 = np.concatenate([[-np.inf], prev[:-1]])
        c2 = np.where(can_skip, np.concatenate([[-np.inf, -np.inf], prev[:-2]]), -np.inf)
        stack = np.stack([c0, c1, c2])
        bp[t] = stack.argmax(0)
        dp[t] = stack.max(0) + lp[t, ext]
    end = S - 1 if S == 1 or dp[-1, S - 1] >= dp[-1, S - 2] else S - 2
    score = dp[-1, end]
    if not np.isfinite(score):
        return None, score
    path = np.zeros(T, dtype=np.int64)
    s = end
    for t in range(T - 1, -1, -1):
        path[t] = s
        s -= int(bp[t, s])
    return path, float(score)


# ------------------------------------------------------------------ dữ liệu
folds = pd.read_csv(args.folds, dtype={"uid": str}, encoding="utf-8-sig")
asr = {}
for line in Path(args.asr).read_text(encoding="utf-8").splitlines():
    d = json.loads(line)
    if d.get("ok"):
        asr[d["uid"]] = d
keep = folds[folds.uid.isin(asr.keys())].copy()
if args.limit:
    keep = keep.groupby("emotion", group_keys=False).head(max(1, args.limit // 4)).head(args.limit)
P(f"câu: {len(keep)}")

import soundfile as sf
from scipy.signal import resample_poly

want = set(keep.uid)
audio = {}
for a in pd.read_parquet(args.parquet, columns=["path"])["path"]:
    uid = Path(a["path"]).stem
    if uid in want:
        y, sr = sf.read(io.BytesIO(a["bytes"]), dtype="float32", always_2d=False)
        audio[uid] = (y.mean(axis=1) if y.ndim > 1 else y, sr)
assert not (want - set(audio)), "thiếu audio"

# ------------------------------------------------------------------ mô hình
import torch
# Wav2Vec2Processor (không dùng AutoProcessor): model large-vi-vlsp2020 kèm language_model nên AutoProcessor chọn
# Wav2Vec2ProcessorWithLM -> cần pyctcdecode (lỗi Kaggle 07/12). Căn chỉnh chỉ cần log-prob từng khung, không cần LM.
from transformers import AutoModelForCTC, Wav2Vec2Processor

dev = "cuda" if torch.cuda.is_available() else "cpu"
proc = Wav2Vec2Processor.from_pretrained(args.model)


def load_ctc(name):
    """Model large-vi-vlsp2020 có thêm khối `feature_transform` (3 x Linear-BN-LeakyReLU) giữa encoder và lm_head, cần
    model_handling.py của tác giả. Lớp chuẩn bỏ qua khối đó -> lời ra vô nghĩa (lỗi Kaggle 07/12: log-prob/khung -4,36).
    Ở đây dựng lại đúng khối đó (không chạy code tải về); model không có khối này thì dùng AutoModelForCTC như cũ."""
    from collections import OrderedDict
    from torch import nn
    from transformers import Wav2Vec2Model, Wav2Vec2PreTrainedModel
    from transformers.modeling_outputs import CausalLMOutput

    class Wav2Vec2ForCTCFT(Wav2Vec2PreTrainedModel):
        def __init__(self, config):
            super().__init__(config)
            self.wav2vec2 = Wav2Vec2Model(config)
            self.dropout = nn.Dropout(config.final_dropout)
            h = config.hidden_size
            layers = []
            for i in (1, 2, 3):
                layers += [(f"linear{i}", nn.Linear(h, h)), (f"bn{i}", nn.BatchNorm1d(h)),
                           (f"activation{i}", nn.LeakyReLU()), (f"drop{i}", nn.Dropout(config.final_dropout))]
            self.feature_transform = nn.Sequential(OrderedDict(layers))
            self.lm_head = nn.Linear(h, config.vocab_size)
            self.post_init()

        def forward(self, input_values, attention_mask=None, **kw):
            hs = self.dropout(self.wav2vec2(input_values, attention_mask=attention_mask)[0])
            B, T, F_ = hs.size()
            hs = self.feature_transform(hs.reshape(B * T, F_)).reshape(B, T, F_)
            return CausalLMOutput(logits=self.lm_head(self.dropout(hs)))

    m, info = Wav2Vec2ForCTCFT.from_pretrained(name, output_loading_info=True)
    if not any(k.startswith("feature_transform") for k in info["missing_keys"]):
        assert not info["missing_keys"], f"thiếu khoá khi nạp {name}: {info['missing_keys'][:5]}"
        return m, "wav2vec2 + feature_transform"
    return AutoModelForCTC.from_pretrained(name), "AutoModelForCTC"


model, head_kind = load_ctc(args.model)
model = model.to(dev).eval()
vocab = proc.tokenizer.get_vocab()
blank = proc.tokenizer.pad_token_id
delim = getattr(proc.tokenizer, "word_delimiter_token", "|")
assert delim in vocab, f"vocab không có ký tự phân cách từ {delim!r}"
P(f"model {args.model} ({head_kind}) | vocab {len(vocab)} | blank={blank} ({proc.tokenizer.pad_token!r}) | delim={delim!r} | device {dev}")

# ------------------------------------------------------------------ căn chỉnh
rows, fails, n_char, n_char_ok = [], [], 0, 0
tracks = {}
import parselmouth

t0 = time.time()
for i, r in enumerate(keep.itertuples()):
    y, sr = audio[r.uid]
    y16 = resample_poly(y, 16000, sr).astype(np.float32) if sr != 16000 else y
    # F0 (dùng chung ngưỡng 50-700 Hz cho mọi câu; chỉ cần hình dạng trong âm tiết + trung vị người nói)
    p = parselmouth.Sound(y.astype(np.float64), sampling_frequency=sr).to_pitch_ac(time_step=0.01, pitch_floor=50, pitch_ceiling=700)
    tracks[r.uid] = (p.xs().astype(np.float32), p.selected_array["frequency"].astype(np.float32))
    text = clean_vi_text(asr[r.uid]["text"]).lower()
    syls = [w for w in text.split() if is_viet_syllable(w)]
    lab, owner = [], []
    for k, w in enumerate(syls):
        cs = [c for c in w if c.isalpha()]
        n_char += len(cs)
        ids = [vocab[c] for c in cs if c in vocab]
        n_char_ok += len(ids)
        if lab and ids:
            lab.append(vocab[delim])
            owner.append(-1)
        lab += ids
        owner += [k] * len(ids)
    if not lab:
        fails.append((r.uid, "không có ký tự"))
        continue
    with torch.inference_mode():
        x = proc(y16, sampling_rate=16000, return_tensors="pt").input_values.to(dev)
        lp = torch.log_softmax(model(x).logits[0].float(), -1).cpu().numpy()
    path, score = ctc_viterbi(lp, lab, blank)
    if path is None:
        fails.append((r.uid, f"không căn được (T={lp.shape[0]}, nhãn={len(lab)})"))
        continue
    span = {}
    for t, s in enumerate(path):
        if s % 2 == 1:
            k = owner[(s - 1) // 2]
            if k >= 0:
                a, b = span.get(k, (t, t))
                span[k] = (min(a, t), max(b, t))
    for k, w in enumerate(syls):
        if k in span:
            a, b = span[k]
            rows.append(dict(uid=r.uid, k=k, pos=k / max(1, len(syls) - 1), syl=w, tone=syllable_tone(w), accent=r.accent,
                             s=a * FRAME, e=(b + 1) * FRAME, score=score / len(path)))
    if i % 250 == 0:
        P(f"{i}/{len(keep)} | {time.time() - t0:.0f}s | âm tiết {len(rows)} | lỗi {len(fails)}")

SY = pd.DataFrame(rows)
cov = n_char_ok / max(1, n_char)
P(f"ký tự có trong vocab: {100 * cov:.2f}% | câu lỗi: {len(fails)} / {len(keep)} | âm tiết: {len(SY)}")
for f_ in fails[:10]:
    P("  lỗi:", f_)
assert cov >= args.min_char_cov, f"DỪNG: vocab chỉ phủ {cov:.3f} ký tự -> sai model?"
sc = SY.score.mean() if len(SY) else -np.inf
P(f"điểm căn chỉnh trung bình (log-prob/khung): {sc:.3f}")
# 07/12: model nạp thiếu khối (feature_transform) cho -4,36; nạp đúng cho -0,2. Chặn trước khi tốn cả lượt chạy
assert sc > -1.5, f"DỪNG: điểm căn chỉnh {sc:.2f} quá thấp -> model nạp sai hoặc không hợp với audio (thử nhận dạng lời để kiểm)"

# ------------------------------------------------------------------ 5 điểm F0 mỗi âm tiết (semitone so với trung vị người nói)
spk = dict(zip(keep.uid, keep.speaker_id))
med = {}
for s_id in keep.speaker_id.unique():
    v = np.concatenate([tracks[u][1][tracks[u][1] > 0] for u in keep.uid[keep.speaker_id == s_id] if u in tracks] or [np.array([])])
    med[s_id] = float(np.median(v)) if len(v) else np.nan
pts = np.full((len(SY), 5), np.nan)
for j, r in enumerate(SY.itertuples()):
    tt, ff = tracks[r.uid]
    m0 = med[spk[r.uid]]
    st = np.where(ff > 0, 12 * np.log2(np.maximum(ff, 1e-6) / m0), np.nan)
    for q_i, q in enumerate(PTS):
        i_ = int(np.searchsorted(tt, r.s + q * (r.e - r.s)))
        win = st[max(0, i_ - 1): i_ + 2]
        pts[j, q_i] = np.nanmean(win) if np.isfinite(win).any() else np.nan
for q_i in range(5):
    SY[f"p{q_i}"] = pts[:, q_i]
SY["voiced_pts"] = np.isfinite(pts).sum(1)
SY.to_parquet(OUT / "syllables_ctc.parquet", index=False)
dur = SY.e - SY.s
P(f"độ dài âm tiết (s): trung vị {dur.median():.3f}, p10 {dur.quantile(.1):.3f}, p90 {dur.quantile(.9):.3f}")
P(f"âm tiết có >= 3 điểm hữu thanh: {(SY.voiced_pts >= 3).mean():.3f}")
(OUT / "align_report.txt").write_text("\n".join(REP), encoding="utf-8")
print("ALIGN OK")
