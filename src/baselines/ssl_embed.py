"""P4 / F-e: trích embedding SSL ĐÓNG BĂNG cho 4.999 câu ViSEC (chạy trên Kaggle GPU; CPU cũng chạy được, chậm).

Mỗi mô hình: trung bình theo thời gian của hidden state ở một số layer -> float16 [N, n_layer, D].
Không train gì ở đây; bộ phân loại + ghép muộn chạy ở máy bằng src/baselines/ssl_fusion.py.

python ssl_embed.py --parquet visec_hf_mirror.parquet --folds v1_folds.csv --out ssl_emb \
    --models facebook/wav2vec2-xls-r-300m,nguyenvulebinh/wav2vec2-base-vietnamese-250h [--limit 8]
Đầu ra: <out>/<tên_model>.npy, <out>/uids.txt, <out>/layers_<tên_model>.json, <out>/embed_report.txt
Quy tắc đọc: docs/layers/PREREG_P4.md.
"""
import argparse, io, json, time
from pathlib import Path
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--parquet", required=True)
ap.add_argument("--folds", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--models", default="facebook/wav2vec2-xls-r-300m,nguyenvulebinh/wav2vec2-base-vietnamese-250h")
ap.add_argument("--layer_step", type=int, default=0, help="0 = tự chọn: lấy mọi layer nếu <= 13, không thì cách 3 layer")
ap.add_argument("--max_sec", type=float, default=12.0)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--tiny_model", default="", help="kiểm local: thư mục một Wav2Vec2Model tí hon")
args = ap.parse_args()
OUT = Path(args.out); OUT.mkdir(parents=True, exist_ok=True)
REP = []


def P(*a):
    s = " ".join(str(x) for x in a); REP.append(s); print(s, flush=True)


folds = pd.read_csv(args.folds, dtype={"uid": str}, encoding="utf-8-sig")
uids = list(folds.uid)
if args.limit:
    uids = uids[: args.limit]
want = set(uids)

import soundfile as sf
from scipy.signal import resample_poly

audio = {}
for a in pd.read_parquet(args.parquet, columns=["path"])["path"]:
    uid = Path(a["path"]).stem
    if uid in want:
        y, sr = sf.read(io.BytesIO(a["bytes"]), dtype="float32", always_2d=False)
        y = y.mean(axis=1) if y.ndim > 1 else y
        if sr != 16000:
            y = resample_poly(y, 16000, sr).astype("float32")
        audio[uid] = y[: int(args.max_sec * 16000)]
assert not (want - set(audio)), f"DỪNG: thiếu audio {len(want - set(audio))} câu"
(OUT / "uids.txt").write_text("\n".join(uids), encoding="utf-8")
P(f"câu: {len(uids)}; thời lượng trung bình {np.mean([len(audio[u]) for u in uids]) / 16000:.2f} s")

import torch
from transformers import AutoFeatureExtractor, AutoModel

dev = "cuda" if torch.cuda.is_available() else "cpu"
models = [args.tiny_model] if args.tiny_model else [m for m in args.models.split(",") if m]
for name in models:
    t0 = time.time()
    tag = Path(name).name if args.tiny_model else name.replace("/", "__")
    try:
        fe = AutoFeatureExtractor.from_pretrained(name)
    except Exception:  # model chỉ có processor CTC
        from transformers import Wav2Vec2FeatureExtractor
        fe = Wav2Vec2FeatureExtractor(feature_size=1, sampling_rate=16000, padding_value=0.0, do_normalize=True, return_attention_mask=False)
    model = AutoModel.from_pretrained(name).to(dev).eval()
    if dev == "cuda":
        model = model.half()
    n_hid = model.config.num_hidden_layers + 1
    step = args.layer_step or (1 if n_hid <= 13 else 3)
    layers = sorted(set(list(range(0, n_hid, step)) + [n_hid - 1]))
    P(f"[{tag}] {n_hid} hidden state, lấy layer {layers}, dim {model.config.hidden_size}, thiết bị {dev}")
    E = np.zeros((len(uids), len(layers), model.config.hidden_size), np.float16)
    with torch.inference_mode():
        for i, u in enumerate(uids):
            x = fe(audio[u], sampling_rate=16000, return_tensors="pt").input_values.to(dev)
            if dev == "cuda":
                x = x.half()
            hs = model(x, output_hidden_states=True).hidden_states
            E[i] = torch.stack([hs[l][0].float().mean(0) for l in layers]).cpu().numpy().astype(np.float16)
            if i % 1000 == 0:
                P(f"  {i}/{len(uids)} ({time.time() - t0:.0f} s)")
    assert np.isfinite(E.astype(np.float32)).all(), f"DỪNG: {tag} có NaN/inf (fp16 tràn?)"
    np.save(OUT / f"{tag}.npy", E)
    (OUT / f"layers_{tag}.json").write_text(json.dumps(dict(model=name, layers=layers, n_hidden=n_hid)), encoding="utf-8")
    P(f"[{tag}] xong {time.time() - t0:.0f} s; độ lệch chuẩn trung bình {E.astype(np.float32).std(0).mean():.4f}")
    del model
    if dev == "cuda":
        torch.cuda.empty_cache()
(OUT / "embed_report.txt").write_text("\n".join(REP), encoding="utf-8")
P("EMBED OK")
