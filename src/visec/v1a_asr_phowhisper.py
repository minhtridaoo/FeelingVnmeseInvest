"""V1a / V2 - Ghi lời ViSEC bằng PhoWhisper, có mốc thời gian theo từ (= âm tiết tiếng Việt).

Hai điều kiện âm thanh:
  orig : âm thanh gốc
  flat : làm phẳng F0 toàn phần (Praat PSOLA, F0 = trung vị của câu) -> V2 / G2-(i)

Chạy:
  python v1a_asr_phowhisper.py --parquet visec_hf_mirror.parquet --out asr_orig.jsonl \
         --model vinai/PhoWhisper-medium --cond orig [--shard 0 --nshard 2] [--limit 20]

- Local chỉ chạy --limit nhỏ để kiểm code (CPU). Chạy đủ 5.280 câu trên Kaggle T4 (notebook kèm theo).
- Mỗi dòng JSONL: {uid, cond, text, words:[{w,s,e}], ok, err}
- Có thể chạy lại: các uid đã có trong --out sẽ được bỏ qua.
"""
import argparse
import gc
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

ap = argparse.ArgumentParser()
ap.add_argument("--parquet", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--model", default="vinai/PhoWhisper-medium")
ap.add_argument("--cond", choices=["orig", "flat"], default="orig")
ap.add_argument("--shard", type=int, default=0)
ap.add_argument("--nshard", type=int, default=1)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--batch", type=int, default=8, help="trần số câu / batch (trên GPU sẽ tự giảm theo phép đo bộ nhớ)")
ap.add_argument("--max_sec", type=float, default=40.0, help="tổng giây âm thanh tối đa / batch (mốc theo từ tốn bộ nhớ)")
ap.add_argument("--save_flat_dir", default="", help="lưu wav đã làm phẳng (để nghe thử)")
ap.add_argument("--fake_oom", action="store_true", help="giả lập lỗi ở mọi batch >1 câu (kiểm nhánh chia đôi)")
args = ap.parse_args()

import torch
from transformers import GenerationConfig, pipeline

device = 0 if torch.cuda.is_available() else -1
dtype = torch.float16 if device == 0 else torch.float32


def flatten_f0(y, sr):
    """Thay đường F0 bằng hằng số (trung vị F0 của câu), giữ phổ/thời lượng (PSOLA của Praat)."""
    import parselmouth
    from parselmouth.praat import call
    snd = parselmouth.Sound(y.astype(np.float64), sampling_frequency=sr)
    pitch = snd.to_pitch_ac(time_step=0.01, pitch_floor=60, pitch_ceiling=600)
    f0 = pitch.selected_array["frequency"]
    v = f0[f0 > 0]
    if len(v) < 3:
        return y, float("nan")
    med = float(np.median(v))
    manip = call(snd, "To Manipulation", 0.01, 60, 600)
    pt = call(manip, "Extract pitch tier")
    call(pt, "Formula", f"{med}")
    call([pt, manip], "Replace pitch tier")
    out = call(manip, "Get resynthesis (overlap-add)")
    z = out.values[0].astype(np.float32)
    n = min(len(z), len(y))
    zz = np.zeros_like(y)
    zz[:n] = z[:n]
    return zz, med


df = pd.read_parquet(args.parquet)
df = df.iloc[args.shard::args.nshard]
if args.limit:
    df = df.head(args.limit)

out = Path(args.out)
done = set()
if out.exists():
    for line in out.read_text(encoding="utf-8").splitlines():
        try:
            done.add(json.loads(line)["uid"])
        except Exception:
            pass

asr = pipeline("automatic-speech-recognition", model=args.model, device=device, dtype=dtype)
gen_cfg = asr.model.generation_config  # KHÔNG đặt tên "gc": trùng module gc (lỗi lần chạy Kaggle 3)
if getattr(gen_cfg, "alignment_heads", None) is None:
    # PhoWhisper fine-tune từ Whisper: mượn alignment heads của bản OpenAI cùng cỡ (cần cho mốc theo từ)
    size = args.model.split("-")[-1]
    ref = GenerationConfig.from_pretrained(f"openai/whisper-{size}")
    gen_cfg.alignment_heads = ref.alignment_heads
    print("alignment_heads borrowed from openai/whisper-" + size, file=sys.stderr)

if args.save_flat_dir:
    Path(args.save_flat_dir).mkdir(parents=True, exist_ok=True)

todo = [r for _, r in df.iterrows() if Path(r["path"]["path"]).stem not in done]
todo.sort(key=lambda r: float(r["duration"]))  # gom câu cùng độ dài -> ít padding, max_new_tokens sát hơn


def clean_words(chunks, dur):
    """Bỏ từ ảo giác: mốc thời gian vượt cuối câu / độ dài 0 ở cuối; cắt vòng lặp (>=4 từ giống nhau liên tiếp)."""
    words, loop = [], False
    for c in chunks:
        s, e = c["timestamp"]
        w = c["text"].strip()
        if s is None or e is None or not w:
            continue
        if s >= dur - 0.02 or (e - s) <= 0.0:
            continue
        words.append({"w": w, "s": float(s), "e": float(min(e, dur))})
    out = []
    for w in words:
        if len(out) >= 3 and all(o["w"] == w["w"] for o in out[-3:]):
            loop = True
            continue
        out.append(w)
    return out, loop
print(f"{len(todo)} clips to do ({len(done)} already done)", file=sys.stderr)

# Ghi chú lỗi lần chạy Kaggle 04/12: (1) batch 24 + mốc theo từ -> CUDA OOM ở mọi batch;
# (2) pipeline đã pop khoá "raw" khỏi dict đầu vào nên fallback từng câu lỗi ValueError -> 0/5.280 câu.
# Sửa: dict MỚI cho mỗi lần gọi; OOM thì xoá cache rồi chia đôi batch (đệ quy); câu lỗi KHÔNG ghi vào --out
# (ghi sang <out>.errors.jsonl) để lần chạy lại tự làm tiếp; dừng sớm nếu 3 batch đầu hỏng hết.


def asr_call(arrs, sr, durs):
    gk = {"language": "vi", "task": "transcribe", "max_new_tokens": int(min(220, 14 * max(durs) + 16))}
    if args.fake_oom and len(arrs) > 1:  # chỉ để kiểm nhánh chia đôi khi chạy thử local
        raise RuntimeError("fake OOM for testing")
    feeds = [{"raw": a.copy(), "sampling_rate": sr} for a in arrs]  # dict mới mỗi lần: pipeline sửa dict tại chỗ
    out = asr(feeds, batch_size=len(feeds), return_timestamps="word", generate_kwargs=gk)
    return out if isinstance(out, list) else [out]


def free_gpu():
    gc.collect()  # chạy cả trên CPU để chạy thử local đi qua đúng đoạn code này
    if device == 0:
        torch.cuda.empty_cache()


def robust(arrs, sr, durs):
    """Trả về list (kết quả | None, lỗi | None). OOM/lỗi batch -> chia đôi tới khi còn 1 câu.

    Lần chạy Kaggle 2 (04/12): sau OOM đầu tiên, bộ nhớ KHÔNG được trả (đệ quy nằm trong khối except nên
    traceback còn giữ tensor -> 13,35 GiB bị chiếm) -> mọi câu đơn lẻ cũng OOM. Nay: thoát khối except trước,
    gc.collect() + empty_cache() rồi mới chia đôi.
    """
    err = None
    try:
        return [(r, None) for r in asr_call(arrs, sr, durs)]
    except Exception as e:
        err, ename = repr(e)[:300], type(e).__name__
    free_gpu()  # ngoài khối except: exception + traceback đã được giải phóng
    if len(arrs) == 1:
        return [(None, err)]
    print(f"  batch of {len(arrs)} failed ({ename}); splitting", file=sys.stderr)
    h = len(arrs) // 2
    return robust(arrs[:h], sr, durs[:h]) + robust(arrs[h:], sr, durs[h:])


def load_audio(r):
    y, sr = sf.read(io.BytesIO(r["path"]["bytes"]), dtype="float32", always_2d=False)
    return (y.mean(axis=1) if y.ndim > 1 else y), sr


# Đo bộ nhớ đỉnh của 1 câu (câu DÀI nhất) rồi tự chọn batch.
# Mốc theo từ bật output_attentions -> encoder trả attention của 24 lớp: 24 x 16 x 1500 x 1500 x 2 byte = 1,61 GiB / câu
# (đúng con số "Tried to allocate 1.61 GiB" trong log Kaggle), nên batch phải nhỏ.
if todo:  # chạy cả trên CPU (không có số đo bộ nhớ) để chạy thử local đi qua đúng đoạn code này
    probe = max(todo, key=lambda r: float(r["duration"]))
    y, sr = load_audio(probe)
    free_gpu()
    if device == 0:
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
    res = robust([y], sr, [float(probe["duration"])])
    if res[0][1] is not None:
        sys.exit("Câu dò bộ nhớ (1 câu) cũng lỗi -> dừng: " + res[0][1])
    if device == 0:
        peak = torch.cuda.max_memory_allocated() - base
        free_b, total_b = torch.cuda.mem_get_info()
        auto = max(1, min(args.batch, int(0.7 * free_b / max(peak, 1))))
        print(f"memory probe: peak/clip {peak/2**30:.2f} GiB, free {free_b/2**30:.2f}/{total_b/2**30:.2f} GiB "
              f"-> batch {auto} (cap --batch {args.batch})", file=sys.stderr)
        args.batch = auto
    else:
        print(f"memory probe: CPU, probe clip ok, batch {args.batch}", file=sys.stderr)
    del res
    free_gpu()


batches, cur, cur_sec = [], [], 0.0
for r in todo:
    d = float(r["duration"])
    if cur and (len(cur) >= args.batch or cur_sec + d > args.max_sec):
        batches.append(cur); cur, cur_sec = [], 0.0
    cur.append(r); cur_sec += d
if cur:
    batches.append(cur)

n_ok = n_err = n_done = 0
err_path = Path(str(out) + ".errors.jsonl")
with out.open("a", encoding="utf-8") as fo, err_path.open("a", encoding="utf-8") as fe:
    for bi, batch in enumerate(batches):
        arrs, metas, sr0 = [], [], None
        for r in batch:
            uid = Path(r["path"]["path"]).stem  # cột index không duy nhất
            y, sr = load_audio(r)
            assert sr0 in (None, sr), "sample rate khác nhau trong một batch"
            sr0 = sr
            med = None
            if args.cond == "flat":
                y, med = flatten_f0(y, sr)
                if args.save_flat_dir:
                    sf.write(os.path.join(args.save_flat_dir, f"{uid}.wav"), y, sr)
            arrs.append(y)
            metas.append((uid, med, float(r["duration"])))
        results = robust(arrs, sr0, [m[2] for m in metas])
        for (uid, med, dur), (rr, err) in zip(metas, results):
            if err is not None:
                n_err += 1
                fe.write(json.dumps({"uid": uid, "cond": args.cond, "err": err}, ensure_ascii=False) + "\n")
                continue
            n_ok += 1
            words, loop = clean_words(rr.get("chunks", []), dur)
            fo.write(json.dumps({"uid": uid, "cond": args.cond, "text": " ".join(w["w"] for w in words),
                                 "raw_text": rr.get("text", "").strip()[:500], "words": words, "loop": loop,
                                 "flat_f0": med, "ok": True, "err": None}, ensure_ascii=False) + "\n")
        fo.flush(); fe.flush()
        n_done += len(batch)
        print(f"{n_done}/{len(todo)} ok={n_ok} err={n_err}", file=sys.stderr, flush=True)
        if bi == 2 and n_ok == 0:
            sys.exit("3 batch đầu hỏng hết -> dừng. Xem " + str(err_path))

print(f"DONE ok={n_ok} err={n_err}", file=sys.stderr)
sys.exit(0 if n_err == 0 else 3)
