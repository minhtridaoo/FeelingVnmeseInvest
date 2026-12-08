# PIPELINE — từ dữ liệu đến paper

Mỗi bước gồm: đầu vào → script/notebook → đầu ra → trạng thái. Bước nặng chạy trên Kaggle T4 x2.

```
S0 Dữ liệu ─► S1 ASR ─► S2 Thanh điệu × F0 (G1, G2) ─────────────────────────────┐
                    └─► S3 Mổ layer L1 ─► S4 Kiểm rẻ P0 ─► S5 Sửa đầu vào (I1/I3/I2) ─► S6 LoRA ít (P2) ─► S8 Viết paper
                                                        S7 Đối chứng tiếng Anh (P3) ─┘
```

| Bước | Đầu vào | Script / notebook | Đầu ra | Trạng thái |
|---|---|---|---|---|
| **S0** Kiểm ViSEC (V0) | HF `Vinh727/HusTep_ViSEC` (parquet, sha256 `6300d01d…`) | `src/visec/v0_audit_visec.py` | `results/visec_v0_v2/v0_report.txt`, `v0_meta.csv` | ✅ |
| **S1** ASR (V1a) | parquet | `notebooks/v1a_visec_phowhisper_kaggle.ipynb` (`src/visec/v1a_asr_phowhisper.py`) | `asr_orig.jsonl`, `asr_flat.jsonl` (5.280/5.280) | ✅ Kaggle lần 4 |
| **S2a** G1: phần F0 do thanh có mang cảm xúc? (V1b) | v0_meta, F0, asr_orig | `src/visec/v1b_tone_f0_analysis.py` | `v1_report.txt`, `v1_folds.csv` (**5 fold dùng cho mọi bước sau**) | ✅ Không đạt |
| **S2b** G2: làm phẳng F0 có phá lời? (V2) | asr_orig, asr_flat | `src/visec/v2_flatten_asr_score.py` | `v2_report.txt`, `v2_pairs.csv`, `v2_subs.csv` | ✅ Ủng hộ |
| S2c Đối chứng PSOLA giữ F0 (`resyn`) + đối chứng tiếng Anh | | (chưa viết) | | ⏳ |
| **S3** L1 mổ layer | asr_orig, v1_folds, adapter fold_5 | `notebooks/l1_layers_visec_kaggle.ipynb` (`src/layers/l1_*.py`) | `results/L1/` | ✅ H1 đạt, H2 không đạt, H3 đạt, H4 đạt |
| **S4** P0: ghép thẳng, hiệu chỉnh nhãn, probe hạng thấp, bỏ speaker 0 | hidden state L1 (hoặc tự dump lại) | `notebooks/p0_i1_visec_kaggle.ipynb` (`src/layers/p0_checks.py`; cùng script chạy I1/I3 qua `--alt_name`) | `p0_results.zip` | 🔧 Lần 1 có P0a–c (`docs/layers/KET_QUA_P0_2026-12-04_mot_phan.md`), hỏng ở P0d vì fold 0 = speaker 0 → đã sửa, **chạy lại** |
| **S5-I1** Mô tả đặt trước lời | như S3 | cùng notebook với P0 (`--format desc_first`) | trong `p0_results.zip` | ⏳ Chờ chạy |
| **S5-I3** Pitch trừ khuôn thanh | như S3; hidden L1 (adapter) làm mốc | `notebooks/i3_visec_kaggle.ipynb`: builder `--pitch tone_residual` + `p0_checks.py --alt_name I3 --alt_conds TP,TPs,P --only_alt`. Quy tắc: `docs/layers/PREREG_I3.md` | `i3_results.zip` | ⏳ **Chờ chạy** (code + notebook xong, kiểm tí hon) |
| S5-I2 Mô tả mịn hơn | | (chưa viết) | | 📋 |
| **S2d** Căn chỉnh âm tiết | ASR + audio | `src/visec/v1d_ctc_align.py` (CTC wav2vec2 tiếng Việt), `v1c --syllables` (đánh giá), `notebooks/align_ctc_visec_kaggle.ipynb` | `syllables_ctc.parquet`; R²(thanh) độ dốc F0 | ⛔ **07/12: dừng.** CTC base 0,041, large 0,025 < 0,10 → hạn chế |
| S6 **Train trên ViSEC** (bảng chính): đợt 1 = T, TP, TPI3; 5 fold V1; seed 42, sau đó seed 7 | `tr_inputs` (`l1_build_inputs.py --labels visec4`) + chat_template của Thực | `src/train/sft_lora.py`, `src/train/aggregate.py`, `notebooks/train_{T,TP,TPI3}_visec_kaggle.ipynb` | `p2_{run}_results.zip`: metrics, preds, bảng + hiệu ghép cặp | 🟡 **06/12:** seed 42 xong (`results/P2/`, KET_QUA_P2); seed 7 chờ chạy (`train_*_s7`); **đợt 2:** seed 7 + TPvi + TPI2 (PREREG_P2B), **TPinit = LoRA ít từ adapter của Thực (PREREG_P2C)**, TPI3ctc có điều kiện |
| **S7 Đợt 3 (PREREG_P3)**: TPviinit, TV/TPV (vector giọng), L3 (mổ layer adapter đã train), TPsp, TPqwen | như S6 + `prosody.csv` (9 z) + output train (cho L3) | `sft_lora.py` (`--prosody_tokens`, `--answer_space`, `--base`), `src/layers/l3_trained_layers.py`, `notebooks/train_*`, `notebooks/l3_*` | `p2_*_results.zip`, `l3_*_results.zip` | 📦 07/12 tối: lượt 3 = TPV, TV, L3 (TPvi, TP), TPsp, (TPqwen); hoãn TPviinit |
| S6-ref Mốc IEMOCAP (Thực) | Drive `NCKH]` | (của Thực) | Text 75,87 · SpeechCue 77,38 · VowelPrompt 77,67 · InstructERC 76,88 WF1 | ✅ |
| S7 Đối chứng tiếng Anh: L1 trên IEMOCAP S5 | rows R2 của Thực | (chưa viết) | | 📋 |
| S8 Viết paper | mọi bước trên | | | 📋 |

**Quy ước chung:**
- **Chia dữ liệu:** 5 fold của `v1_folds.csv` (StratifiedGroupKFold; nhóm theo người nói và audio trùng; đã bỏ audio trùng và nhãn mâu thuẫn), còn 4.999 câu.
- **Thống kê:** CI 95% bằng bootstrap theo nhóm 2.000 lần; hiệu số bootstrap ghép cặp. Quy tắc quyết định viết **trước** khi chạy (`docs/layers/PREREG_*.md`).
- **Kaggle:** chạy tay đến cell `SMOKE OK`, rồi Save Version → Save & Run All. Cell báo `DỪNG` thì dừng lại và gửi log.
- **Ký hiệu điều kiện prompt:**
  - T = lời + "No speech description…"
  - TP = lời + mô tả giọng thật
  - TPs = lời + mô tả giọng của câu khác cảm xúc
  - P = lời thay bằng "..." + mô tả giọng
