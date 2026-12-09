# PIPELINE — từ dữ liệu đến bài (cập nhật 09/12/2026)

Mỗi bước: đầu vào → script/notebook → đầu ra → trạng thái. Bước nặng chạy trên Kaggle T4 x2. PIPELINE cũ (có lịch sử từng bước 04–07/12): `docs/history/PIPELINE_cu_den_2026-12-08.md`. Giải thích dễ hiểu hơn: `docs/TONG_HOP_DE_TAI_3.md`.

```
S0 Dữ liệu ─► S1 ASR ─► S2 Thanh điệu × F0 (G1, G2) ──────────────────────────────────────────────┐
         └──► S3 Đặc trưng giọng (5 / 9 đặc trưng, z theo người nói, 5 mức) ─► S4 Dựng prompt ─┐     │
              S5 Mổ layer zero-shot (L1, P0, I1, I3) ◄──────────────────────────────────────┤     │
              S6 Train LoRA trên ViSEC (P2, đợt 2, lượt 3) ─► S7 Gộp + CI (aggregate) ─► S8 L3  │     │
              [mới] B1–B4 mốc ngoài LLM, P4 TPspvi + seed 3 ─────────────────────────────────┴──► S9 Viết bài
```

## 1. Pipeline hiện có

| Bước | Đầu vào | Script / notebook | Đầu ra | Trạng thái |
|---|---|---|---|---|
| **S0** Kiểm ViSEC (V0) | HF `Vinh727/HusTep_ViSEC` (parquet, kiểm sha256) | `src/visec/v0_audit_visec.py` | `results/visec_v0_v2/v0_report.txt`, `v0_meta.csv` | ✅ |
| **S1** ASR (V1a) | audio | `notebooks/v1a_visec_phowhisper_kaggle.ipynb` (`src/visec/v1a_asr_phowhisper.py`, PhoWhisper-medium) | `asr_orig.jsonl`, `asr_flat.jsonl` (5.280/5.280) | ✅ |
| **S2a** G1 (V1b) + chia fold | v0_meta, F0, asr | `src/visec/v1b_tone_f0_analysis.py` | `v1_report.txt`, **`results/visec_v0_v2/v1_folds.csv`** (4.999 câu, 5 fold, dùng cho mọi bước sau) | ✅ G1 không đạt |
| **S2b** G2 làm phẳng F0 → ASR (V2) | asr_orig, asr_flat | `src/visec/v2_flatten_asr_score.py` | `v2_report.txt`, `v2_pairs.csv`, `v2_subs.csv` | ✅ ủng hộ mạnh |
| S2c Căn chỉnh âm tiết (ALIGN) | audio + ASR | `src/visec/v1d_ctc_align.py`, `v1c_syllable_tone_slope.py`, `notebooks/align_ctc*_kaggle.ipynb` | R²(thanh) 0,041 / 0,025 | ⛔ dừng (< 0,10) |
| **S3** Đặc trưng giọng | audio, folds | `src/layers/l1_build_inputs.py` (parselmouth/Praat; `--desc rich` = 9 đặc trưng; `--pitch tone_residual` = trừ thanh) | `prosody.csv` (z + 5 mức), `build_report.txt` (kèm mốc logistic) | ✅ |
| **S4** Dựng prompt T/TP/TPs/P (+ `--lang vi`, `--format desc_first`) | asr, prosody | `src/layers/l1_build_inputs.py` | `examples` (4 điều kiện × 4.999 câu) | ✅ |
| **S5** Mổ layer zero-shot | prompt + adapter IEMOCAP fold_5 của Thực | `l1_dump_hidden.py`, `l1_probe.py`, `p0_checks.py`; notebook `l1_*`, `p0_i1_*`, `i3_*` | `results/L1/`, `results/P0/`, `results/I3/` | ✅ |
| **S6** Train QLoRA trên ViSEC | prompt + `prosody.csv` | `src/train/sft_lora.py` (`--lang`, `--desc`, `--pitch`, `--init_adapter`, `--prosody_tokens`, `--answer_space`, `--base`); notebook `train_<RUN>[_s7]` từ `make_notebook_train.py` | mỗi fold: `preds_{val,test}_{T,TP,TPs}.csv`, `scores_*.npy`, `metrics.json`, `gen_check.csv`, `train_log.csv`, `adapter/` (adapter chỉ ở Kaggle Output + HF) | ✅ 18 run (9 cấu hình × 2 seed) |
| **S7** Gộp + CI | runs | `src/train/aggregate.py --pred_col pred_greedy` | `main_table.csv`, `contrasts.csv`, `report.txt` trong `results/P2/agg_*` | ✅ |
| **S8** L3 mổ layer adapter đã train | output notebook train (s42) | `src/layers/l3_trained_layers.py`; notebook `l3_*` | `results/L3/<RUN>/l3_probe_table.csv`, `l3_contrasts.csv`, `fig_l3.png` | ✅ TP, TPvi |
| S8b Đẩy adapter | output notebook train | `src/hf/push_hf.py`, `notebooks/push_hf_kaggle.ipynb` | HF `janek230806/visec-speechcue-lora` (private, 18 run) | ✅ |

## 2. Phần cải tiến (kế hoạch, chi tiết + giờ GPU ở `ROADMAP.md` mục 2–3)

| Bước | Đầu vào | Script / notebook (cần tạo) | Đầu ra | Trạng thái |
|---|---|---|---|---|
| **B1** Ghép muộn LLM chỉ lời + logistic giọng | `preds_*_T.csv` (điểm) của run T + `prosody.csv` | `src/baselines/late_fusion.py` (CPU) | `results/B/late_fusion/` | 📋 |
| **B2** Mốc âm thanh SSL (emotion2vec, wav2vec2-XLS-R; đóng băng + LR/MLP) | audio + `v1_folds.csv` | `src/baselines/ssl_probe.py`, `notebooks/ssl_visec_kaggle.ipynb` | `results/B/ssl/` | 📋 |
| **B3** Mốc chữ PhoBERT | `asr_orig.jsonl` + folds | `src/baselines/phobert_ft.py`, notebook | `results/B/phobert/` | 📋 |
| B4 Ghép SSL + LLM | B1 + B2 | `late_fusion.py` | `results/B/fusion_ssl/` | 📋 |
| **P4-a** TPspvi (2 seed) | như S6 | `sft_lora.py --lang vi --answer_space`; `PREREG_P4.md` | `results/P2/runs_r4/` | 📋 chờ Trí quyết + PREREG |
| P4-b Seed 3 (T, TP, TPsp) | như S6 | thêm seed vào `make_notebook_train.py` | `runs_r4/*_s123` | 📋 |

## 3. Quy ước chung
- **Chia dữ liệu:** 5 fold `v1_folds.csv` (StratifiedGroupKFold theo người nói + audio trùng). Test fold k, val fold k+1, train 3 fold còn lại. Fold 0 = speaker 0 (2.217 câu). Kiểm 09/12: không người nói / nhóm nào nằm ở hơn 1 fold.
- **Số chính:** macro-F1 theo greedy dựng lại từ điểm (`--pred_col pred_greedy`), gộp out-of-fold, trung bình 2 seed; CI 95% bootstrap theo nhóm (2.000 lần); luôn kèm bản bỏ speaker 0.
- **Quy tắc quyết định viết trước khi chạy** (`docs/layers/PREREG_*.md`); sửa sau khi xem số phải ghi rõ.
- **Ký hiệu điều kiện test:** T = lời + "No speech description…"; TP = lời + mô tả giọng thật; TPs = lời + mô tả giọng của câu khác (đối chứng); P = chỉ mô tả giọng.
