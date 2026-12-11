# TỔNG HỢP ĐỀ TÀI 3 — FeelingVnmeseInvest (từ đầu đến 09/12/2026)

> **Cập nhật 09/12 tối:** chẩn đoán `docs/layers/CHAN_DOAN_LOI_2026-12-09.md` cho thấy sau hiệu chỉnh trên val, TPvi và TPsp không khác TP; giọng giúp vững (+6,76, bỏ speaker 0 +4,29); Qwen +1,27. Những chỗ dưới đây gọi TPvi/TPsp là "cải tiến vững" chỉ đúng **theo greedy**. Đường lối mới: `docs/DUONG_LOI_MOI_2026-12-09.md`.

**LLM có dùng được thông tin giọng nói để nhận diện cảm xúc tiếng Việt không? — Mô tả giọng, thanh điệu và LLM trên ViSEC**

- **Người làm:** Đào Minh Trí. **Hướng dẫn:** cô Quý. **Cộng tác:** Thực (đề tài 2, mốc IEMOCAP).
- **Repo:** `github.com/minhtridaoo/FeelingVnmeseInvest` (thư mục `lab cô quý/đề tài 3/`). Commit mới nhất lúc viết: `c0d189a` (08/12 20:50).
- **Đọc cho người mới:** mục 1 (tóm tắt) → mục 5 (ký hiệu) → mục 6 (kết quả). Đường dẫn tính từ gốc repo, trừ khi ghi khác. Số thập phân dùng dấu phẩy. "[a; b]" là khoảng tin cậy 95%.

---

## 1. Tóm tắt trong 1 phút

- **Bài toán:** đoán cảm xúc (vui, buồn, trung tính, giận) của một câu nói tiếng Việt bằng LLM. LLM nhận **lời** (từ ASR) và **một dòng mô tả giọng bằng chữ** (ví dụ "cao độ cao, âm lượng rất cao, nói nhanh"). Cách này lấy từ SpeechCueLLM / VowelPrompt cho tiếng Anh (đề tài 2 của Thực).
- **Vì sao tiếng Việt đáng làm:** tiếng Việt có **thanh điệu**. Cao độ (F0) vừa mang nghĩa từ vừa mang cảm xúc, nên mô tả giọng kiểu tiếng Anh có thể không còn đúng.
- **Đã tìm ra** (2 seed, CI bootstrap theo nhóm):
  1. Giọng giúp: 35,84 → 41,87 macro-F1 (+6,03), khoảng **gấp 3** mức giúp ở tiếng Anh. Nhưng bỏ speaker 0 chỉ còn +2,34.
  2. Làm phẳng F0 **phá luôn lời** tiếng Việt (G2).
  3. Prompt tiếng Việt (44,48) và nhãn có dấu cách (46,01) là hai cải tiến vững.
  4. Mọi cách "sửa phía giọng" (trừ thanh, mô tả mịn, vector giọng) đều không giúp.
  5. Thông tin giọng có trong biểu diễn của LLM; nút thắt ở **đầu ra / cách giải mã**.
- **Hướng bài:** benchmark + phân tích, nộp Interspeech 2027 (hạn 09/02/2027). Kế hoạch: `ROADMAP.md`.

## 2. Dòng thời gian: làm gì, ngày nào, commit nào, vì sao

**Trước đề tài 3** (nguồn: `lab cô quý/WORKLOG.md`, `đề tài 2/`):

| Ngày | Sự kiện | Vì sao / kết quả |
|---|---|---|
| 25–30/10/2026 | Rà 14 paper; nhận VowelPrompt + mốc của Thực; chạy E0–E8 trên IEMOCAP | E8 "chữ đánh lừa": kết quả âm (`đề tài 2/VAD_IEMOCAP/outputs/e8_log.txt`) |
| 05–06/11 | E14: mô tả 5 mức có mất thông tin không (commit `79d6fa7`, `70c8dca` ở repo đề tài 2); gặp cô | Tiền thân của chẩn đoán "chữ là nút thắt" |
| 13–14/11 | Thực đưa đề cương (`đề tài 2/decuongnghiencu/decuong.tex`), có RQ4/E4 thăm dò ngôn ngữ thanh điệu trên ViSEC | Đề tài 3 tách ra từ RQ4 |
| trước 03/12 | Cô góp ý "invest trên tiếng Việt" (không có biên bản; `lab cô quý/notes/huong_tieng_viet.md`) | Đưa tiếng Việt thành trục chính |

**Đề tài 3** (nguồn: `WORKLOG.md`, `git log`):

| Ngày | Bước | Quyết định và lý do | Commit |
|---|---|---|---|
| 03–04/12 | **S0–S2**: V0 kiểm ViSEC (7 vấn đề, speaker 0 chiếm 44%); V1a ASR PhoWhisper; G1 (không đạt); **G2 làm phẳng F0 phá lời** (ủng hộ mạnh) | Chọn ViSEC; chia 5 fold theo người nói; G2 cho thấy không thể "tắt giọng" bằng làm phẳng F0 ở tiếng Việt | `ddb8498` |
| 04/12 | **L1** mổ 11 layer (adapter IEMOCAP của Thực, zero-shot) | Theo lời Thực: "lưu layer đầu, giữa, cuối, mổ ra phân tích". Kết quả: giọng có trong biểu diễn, probe hơn đầu ra +6,16 | `ddb8498` |
| 04–05/12 | **P0** kiểm rẻ trên hidden; **I1** đặt mô tả trước lời; **I3** trừ thanh | P0d hỏng vì fold 0 = speaker 0 → sửa. I1 không đạt; I3 chỉ giúp ngoài LLM. → zero-shot khép lại | `3f412ed`, `54eacb6`, `dc5b82c` |
| 05/12 | Định hướng lại paper | Đọc Drive của Thực: cần **bảng train trên ViSEC** đặt cạnh IEMOCAP; mục tiêu Scopus, Interspeech 2027 | `dc5b82c` |
| 06/12 | **P2** seed 42: T, TP, TPI3 | Giọng giúp. Phát hiện nhãn `sad` bị tách `>s` → **đổi số chính sang greedy dựng lại từ điểm** | `3fe5452` |
| 06–07/12 | **Đợt 2**: seed 7, TPvi, TPI2, căn chỉnh CTC (ALIGN), TPinit ("LoRA ít" từ adapter Thực) | ALIGN không đạt (R² 0,041 / 0,025 < 0,10) → **dừng nhánh mức âm tiết** (`docs/HAN_CHE_BAI.md`) | `80eaa66`, `4b55c13` |
| 07/12 | **Lượt 2 chốt** (2 seed): TPvi tốt hơn; TPI2, TPinit không khác. **Đợt 3** (PREREG_P3) | Seed 42 thổi phồng cả 3 hàng → chỉ kết luận trên 2 seed. Hoãn TPviinit | `fd0b1c5`, `955c329` |
| 07/12 18:15 | Báo cáo tiến độ cho cô + đính chính so với IEMOCAP | "+7,2 so với +1,5" là so hai cách tính khác nhau → sửa thành khoảng gấp 3 | `0671bf0` |
| 08/12 | **Lượt 3** đọc xong: TV, TPV, TPsp, L3 | TPV không có lợi → **không** làm TPVvi; bài = benchmark + phân tích | `5a55af2` |
| 08/12 tối | **TPqwen**; dọn workspace; đẩy 18 run lên HF (private) | Qwen không khác; phát hiện phạt lặp mặc định của Qwen | `c0d189a` |
| 09/12 | Phép so thêm; đánh giá tổng thể; ROADMAP/PIPELINE mới; tài liệu này; slide 10/12 | Thiếu mốc mạnh ngoài LLM → B1–B4 | (chưa commit) |

## 3. Dữ liệu

### 3.1 ViSEC (dữ liệu chính)

| Mục | Giá trị | Nguồn |
|---|---|---|
| Nguồn | Bản sao HF `Vinh727/HusTep_ViSEC` (parquet, kiểm sha256 trong notebook). Bản gốc của nhóm HUST (bài pitch-fusion, ICASSP 2024; xem mục 7) | `notebooks/make_notebook_train.py`; `lab cô quý/notes/huong_tieng_viet.md` |
| Gốc | 5.280 câu, 147 người nói, 16 kHz, trung bình 2,17 s, tổng 3,18 giờ; neutral 1.507 · angry 1.466 · happy 1.228 · sad 1.079 | `results/visec_v0_v2/v0_report.txt` |
| Sau làm sạch (V1) | **4.999 câu**, 145 nhóm (gộp người nói + audio trùng), 147 người nói; neutral 1.505 · angry 1.465 · sad 1.056 · happy 973 | `results/visec_v0_v2/v1_folds.csv` |
| Nhãn `visec4` | 4 lớp: happy, sad, neutral, angry (`--labels visec4` trong builder) | `src/layers/l1_build_inputs.py` |
| Chia 5 fold V1 | StratifiedGroupKFold theo nhóm. Kích thước 2.217 / 693 / 694 / 700 / 695. **Fold 0 = toàn bộ speaker 0**. Test fold k, val fold k+1, train 3 fold còn lại. Kiểm 09/12: không người nói / nhóm nào nằm ở hơn 1 fold | `v1_folds.csv`; `docs/layers/PREREG_P2.md` |
| Cột của `v1_folds.csv` | `uid, speaker_id, group, emotion, accent, fold` | như trên |
| 7 vấn đề V0 | index không duy nhất; speaker 0 chiếm 42–44%; 555 dòng audio trùng (277 nhóm); miền Trung chỉ 326 câu; 35/147 người nói chỉ 1 cảm xúc; 237 câu bị clip; độ lệch F0 Bắc > Nam | `docs/vietnamese/01_VISEC_7_DIEM_VA_TRIEN_KHAI.md` |

### 3.2 ASR (`visec_asr_outputs`)
- PhoWhisper-medium trên Kaggle (lần 4 mới thành công), 5.280/5.280 câu × 2 bản (audio gốc, audio đã làm phẳng F0).
- File: `results/visec_v0_v2/asr_orig.jsonl`, `asr_flat.jsonl`; zip gốc `results/results full/visec_asr_outputs.zip`.
- Không có lời chuẩn; trung vị 8 âm tiết/câu; 4.917/4.999 lời khác nhau.

### 3.3 Đặc trưng giọng
- **5 đặc trưng câu** (theo notebook v3 của Thực): F0 trung bình, F0 độ lệch, cường độ trung bình, cường độ độ lệch, tốc độ nói (âm tiết / khoảng hữu thanh). Trích bằng parselmouth (Praat).
- **I2 (9 đặc trưng):** thêm khoảng F0 (p90 − p10), độ dốc F0 cuối câu, tỉ lệ hữu thanh, HNR.
- **I3 (trừ thanh):** pitch phần dư sau khi trừ khuôn thanh (`--pitch tone_residual`).
- Chuẩn hoá z theo người nói (≥ 10 câu; còn lại z toàn cục), rồi chia **5 mức** theo phân vị toàn bộ dữ liệu (không dùng nhãn) để viết thành chữ.
- File: `prosody.csv` trong mỗi run; mốc logistic ngoài LLM ghi ở `build_report.txt` (5 đặc trưng z: 37,6; 9 đặc trưng z: 38,7 macro-F1).

### 3.4 IEMOCAP (mốc tiếng Anh, của Thực)
- 5 lớp, leave-one-session-out, có ngữ cảnh 12 lượt hội thoại; LLaMA-3-8B + LoRA r16, 1 epoch, lr 2e-4.
- **Hai bộ số, phải nói rõ dùng bộ nào:** (a) Drive `NCKH]` 28/11, WF1 trung bình theo fold: Text 75,87, SpeechCue 77,38 (+1,51); (b) đề tài 2 `outputs/per_fold_recomputed.csv`, WF1 gộp: 76,11 → 78,63 (+2,52).
- ViSEC cùng cách tính: +4,90 (trung bình theo fold), +7,21 (gộp) → khoảng gấp 3. Nguồn: `docs/history/BAO_CAO_TIEN_DO_2026-12-07.md` mục 4.2.

## 4. Pipeline từng bước: input → xử lý → output

[[SVG]]

| Bước | Input | Xử lý (script / notebook) | Output (định dạng) |
|---|---|---|---|
| S0 Kiểm dữ liệu | parquet HF | `src/visec/v0_audit_visec.py` | `v0_report.txt`, `v0_meta.csv` |
| S1 ASR | audio | `src/visec/v1a_asr_phowhisper.py`; `notebooks/v1a_visec_phowhisper_kaggle.ipynb` | `asr_*.jsonl` (uid, text) |
| S2 Thanh điệu × F0 | asr, F0 | `v1b_tone_f0_analysis.py` (G1 + chia fold), `v2_flatten_asr_score.py` (G2), `v1c_syllable_tone_slope.py` + `v1d_ctc_align.py` (ALIGN) | `v1_folds.csv`, `v2_report.txt`, `v2_pairs.csv` |
| S3–S4 Đặc trưng + prompt | audio, asr, folds | `src/layers/l1_build_inputs.py` (`--labels visec4`, `--lang`, `--desc`, `--pitch`, `--format`) | `prosody.csv`, prompt 4 điều kiện, `build_report.txt` |
| S5 Mổ layer zero-shot | prompt + adapter IEMOCAP fold_5 | `l1_dump_hidden.py` → `l1_probe.py`; `p0_checks.py` | `results/L1/`, `results/P0/`, `results/I3/` (bảng probe, CI) |
| S6 Train QLoRA | prompt, prosody | `src/train/sft_lora.py`; notebook `train_<RUN>[_s7]_visec_kaggle.ipynb` (sinh bởi `make_notebook_train.py`) | mỗi fold: `preds_{val,test}_{T,TP,TPs}.csv` (cột `uid, speaker_id, group, gold, pred, pred_greedy, s_happy, s_sad, s_neutral, s_angry`), `scores_*.npy`, `metrics.json` (`info` gồm hparams, score_map, gen_check; `results`), `gen_check.csv`, `train_log.csv`, `DONE.json` |
| S7 Gộp + CI | thư mục runs (nối seed bằng `+`) | `src/train/aggregate.py --pred_col pred_greedy --contrast "A:cond - B:cond"` | `main_table.csv` (macro-F1/WF1/acc gộp và trung bình fold, bản bỏ speaker 0), `contrasts.csv` (hiệu, CI 95%), `report.txt` |
| S8 L3 | output train s42 | `src/layers/l3_trained_layers.py`; notebook `l3_<RUN>` | `l3_probe_table.csv`, `l3_contrasts.csv`, `fig_l3.png` |
| Đẩy adapter | output train | `src/hf/push_hf.py`, `notebooks/push_hf_kaggle.ipynb` | HF `janek230806/visec-speechcue-lora` (private, 18 run) |

Công thức train (giữ đúng công thức Thực): LLaMA-3-8B-Instruct (`unsloth/llama-3-8b-Instruct`), QLoRA 4-bit nf4, LoRA r16 α32 dropout 0,05, lr 2e-4, 1 epoch, batch 4 × tích luỹ 4, warmup 3%; T4 x2 trên Kaggle (`metrics.json` → `info.hparams`).

**Số chính:** macro-F1 theo **greedy dựng lại từ điểm** (giống sinh chữ greedy thật, kiểm bằng `gen_check`), gộp out-of-fold 4.999 câu, trung bình 2 seed (42, 7); CI 95% bootstrap theo nhóm (2.000 lần), luôn kèm bản bỏ speaker 0. Quy tắc quyết định khoá trước (`docs/layers/PREREG_*.md`).

## 5. Ký hiệu các cấu hình

**Điều kiện test** (mỗi mô hình đều được chấm trên cả 3):
- **T**: lời + "No speech description…" (không có giọng).
- **TP**: lời + mô tả giọng thật của câu.
- **TPs**: lời + mô tả giọng của câu khác (đối chứng: nếu mô hình dùng nội dung mô tả thì TPs phải tụt).

**Cấu hình train** (tên run):

| Mã | Khác TP ở đâu | Đợt | PREREG |
|---|---|---|---|
| **T** | Train và test chỉ có lời (không mô tả) | P2 | P2 |
| **TP** | Lời + mô tả giọng 5 mức tiếng Anh (SpeechCue) — mốc so của mọi hàng sau | P2 | P2 |
| **TPI3** | Pitch trong mô tả đã trừ khuôn thanh (mức câu) | P2 | P2 |
| **TPI2** | Mô tả mịn: 9 đặc trưng thay vì 5 | đợt 2 | P2B |
| **TPvi** | Prompt + mô tả bằng tiếng Việt | đợt 2 | P2B |
| **TPinit** | Khởi tạo LoRA từ adapter IEMOCAP của Thực ("LoRA ít") | đợt 2 | P2C |
| **TV** | Thay dòng mô tả chữ bằng 4 token vector giọng (9 đặc trưng z → MLP 9→256→4×4096) | lượt 3 | P3-b |
| **TPV** | Giữ mô tả chữ, thêm 4 token vector giọng | lượt 3 | P3-c (chính) |
| **TPsp** | Đích `<answer> {nhãn}</answer>` có dấu cách, để mọi nhãn cùng nhánh token (sửa lệch `sad`) | lượt 3 | P3-e |
| **TPqwen** | Mô hình nền Qwen2.5-7B-Instruct thay LLaMA-3 | lượt 3 | P3-f (chỉ mô tả) |
| **L3** | Không phải cấu hình train: mổ layer của adapter đã train (TP, TPvi) so với adapter IEMOCAP chưa train | lượt 3 | P3-d |
| TPI3ctc, TPviinit, TPVvi | Đã dừng / hoãn / bỏ (ALIGN không đạt; TPinit không giúp; TPV không giúp) | — | — |

Đuôi `_s42`, `_s7` là seed. "TP+s7" trong `aggregate.py` nghĩa là gộp hai seed.

## 6. Kết quả (2 seed, greedy macro-F1 test TP, gộp 4.999 câu)

| Cấu hình | macro-F1 | So với TP [CI 95%] | Bỏ speaker 0 | Kết luận | Nguồn |
|---|---|---|---|---|---|
| T | 35,84 (test T) | TP − T **+6,03 [+0,79; +8,23]** | +2,34 | giọng giúp, vững | `results/P2/agg_final_2seed_greedy/` |
| **TP** | **41,87** | — | — | mốc | như trên |
| TPI3 | 42,24 | +0,37 [−0,55; +1,79] | | không khác | như trên |
| TPI2 | 42,13 | +0,26 [−0,82; +0,78] | | không khác | `results/P2/agg_round2_final_2seed_greedy/` |
| TPinit | 42,69 | +0,82 [−0,25; +1,42] | | không khác | như trên |
| **TPvi** | **44,48** | **+2,61 [+0,40; +3,76]** | +1,37 | tốt hơn, vững | như trên |
| TV | 35,62 | −6,24 [−8,26; −1,75] | −4,17 | kém hơn | `results/P2/agg_round3_final_2seed_greedy/` |
| TPV | 39,08 | −2,79 [−4,32; −1,42] | −2,95 | không có lợi (kém hơn) | như trên |
| **TPsp** | **46,01** | **+4,15 [+1,57; +5,47]** | +2,64 | sửa được lệch `sad` (F1 sad 23,8 → 40,2) | như trên |
| TPqwen | 43,82 | +1,95 [−0,84; +3,42] | +0,52 | không khác (chỉ mô tả) | `results/P2/agg_round3_qwen_pred_greedy/` |

**Phân tích:**
- L1: probe ở layer cuối hơn đầu ra LLM +6,16; đặc trưng giọng giải mã được R² 0,79 ở L12 (`docs/layers/KET_QUA_L1_2026-12-04.md`).
- L3: sau train, (TP − TPs) ở L32 không đổi: TP +0,34 [−2,34; +2,00], TPvi +0,10 [−2,51; +1,22] (`results/L3/`).
- G2: làm phẳng F0 gây 14,8% lỗi chỉ đổi thanh (đối chứng 0,13%), 62,8% bị đổi về thanh ngang (`docs/vietnamese/02_KET_QUA_V1_V2_2026-12-04.md`).
- Mốc ngoài LLM: logistic trên 9 đặc trưng giọng đạt 38,7, **hơn** LLM chỉ lời (35,84) (`results/P2/runs_r3/TPV_s7/build_report.txt`).
- Chi tiết lượt 3: `docs/layers/KET_QUA_P3_2026-12-08.md`. Đánh giá: `docs/DANH_GIA_TONG_THE_2026-12-09.md`.

## 7. Tài liệu tham khảo (paper và công cụ)

Lấy từ `.bib` và tài liệu của dự án (kiểm 09/12). **Đề tài 3 chưa có file `.bib` riêng**; mọi mục "có trong .bib" là từ `lab cô quý/đề tài 2/decuongnghiencu/refs.bib` (26 mục, đầu file ghi đã đối chiếu arXiv ngày 13/11/2026). `latex/` và `paper/` trong repo là đề tài khác (AWM-JEPA), trừ file `paper/do audio llm listen or read.pdf` (= VoxParadox).

### 7.1 Có trong `.bib` (đã có tên, tác giả, mã định danh)

| Khoá | Tên bài | Tác giả / năm | Mã | Dùng để làm gì |
|---|---|---|---|---|
| speechcuellm | Beyond Silent Letters: Amplifying LLMs in Emotion Recognition with Vocal Nuances | Wu và cs., 2024 | arXiv 2407.21315 | **Phương pháp gốc** của TP (mô tả giọng bằng chữ); mốc IEMOCAP |
| vowelprompt | VowelPrompt: Hearing Speech Emotions from Text via Vowel-level Prosodic Augmentation | Wang và cs., 2026 | arXiv 2602.06270 | Mốc IEMOCAP; giọng mức nguyên âm |
| instructerc | InstructERC: Reforming Emotion Recognition in Conversation with Multi-task Retrieval-Augmented Large Language Models | Lei và cs., 2023 | arXiv 2309.11911 | Mốc IEMOCAP (công thức prompt / LoRA) |
| lora | LoRA: Low-Rank Adaptation of Large Language Models | Hu và cs., 2021 | arXiv 2106.09685 | LoRA / PEFT |
| emotion2vec | emotion2vec: Self-Supervised Pre-Training for Speech Emotion Representation | Ma và cs., 2023 | arXiv 2312.15185 | Mốc âm thanh SSL dự kiến (B2) |
| qwen2audio | Qwen2-Audio Technical Report | Chu và cs., 2024 | arXiv 2407.10759 | Liên quan: audio LLM |
| voxparadox | Do Audio LLMs Listen or Read? Analyzing and Mitigating Paralinguistic Failures with VoxParadox | Pang, Chaubey, Soleymani, 2026 | arXiv 2605.27772 | Liên quan: LLM "đọc" hơn "nghe" |
| heardnotheeded | Heard but Not Heeded: Paralinguistic Information Encoding and Loss in Audio-Language Models | Koduru và cs., 2026 | arXiv 2609.00727 | Liên quan trực tiếp tới C3 (mổ layer: có trong biểu diễn, mất ở đầu ra) |
| representedignored | Represented but Ignored: A Causal Account of Prosodic Underuse in Audio-Language Models | Peng, Nuchged, 2026 | arXiv 2608.19211 | Liên quan tới C3 |
| mismatched | Modality Collapse as Mismatched Decoding: Information-Theoretic Limits of Multimodal LLMs | Billa, 2026 | arXiv 2602.23136 | Liên quan tới C3/C4 (giải mã) |
| cremaasis | When Vocal Tone and Literal Meaning Diverge: An Acoustic-Semantic Incongruity Study for Large Audio-Language Models | Chen và cs., 2026 | arXiv 2608.28966 | Liên quan |
| gacl | Beyond Text Following: Repairable Arbitration Reversals in Audio-Language Models | Gao và cs., 2026 | arXiv 2606.05161 | Liên quan |
| whowins | Who Wins the Conflict? Mechanistic Interpretability of Text Bias in Audio LLMs | Cho và cs., 2026 | arXiv 2606.18924 | Liên quan |
| tdparaling | Text Dominance in Paralinguistic Conflict: Tracing Suppression Through Audio LLM Circuits | Banerjee và cs., 2026 | arXiv 2610.25599 | Liên quan |
| hearexpect | When Models Hear What They Expect: Diagnosing Prosodic Heuristics in Multimodal Sarcasm Detection | Chen và cs., 2026 | arXiv 2608.30204 | Liên quan |
| contratalk | When Text Misleads: Inconsistent-Aware Reasoning for Audio-Grounded Dialogue | Lu và cs., 2026 | arXiv 2608.27176 | Liên quan |
| emis | Evaluating Emotion Recognition in Spoken Language Models on Emotionally Incongruent Speech | Corrêa và cs., 2025 | arXiv 2510.25054 | Liên quan |
| humdial | HumDial-EIBench: A Human-Recorded Multi-Turn Emotional Intelligence Benchmark for Audio Language Models | Wang và cs., 2026 | arXiv 2604.11594 | Liên quan (benchmark) |
| cogaudio | Beyond Semantic Dominance: Cognitive Affective Reasoning and Empathetic Response Alignment in Audio Language Models | Zhao và cs., 2026 | arXiv 2606.06940 | Liên quan |
| liang2025 | Tone in Perspective: A Computational Typological Analysis of Tone Function in ASR | Liang, Levow, 2025 (SIGTYP) | DOI 10.18653/v1/2025.sigtyp-1.11 | Liên quan tới G2 (thanh điệu × ASR) |
| bayescue, ernst2002, knill2004 | (tích hợp tín hiệu kiểu Bayes) | 2026 / 2002 / 2004 | arXiv 2610.19407; DOI 10.1038/415429a; DOI 10.1016/j.tins.2004.10.007 | Khung lý thuyết của đề tài 2; tùy chọn |
| meld, esd, cremad | MELD; ESD; CREMA-D | 2018 / 2021 / 2014 | arXiv 1810.02508; 2105.14762; DOI 10.1109/taffc.2014.2336244 | Bộ dữ liệu của đề tài 2; **không dùng** ở đề tài 3 |

### 7.2 Chỉ được nhắc trong tài liệu, chưa có trong `.bib` (cần kiểm trước khi trích)

| Tên | Thông tin đang có | Dùng để làm gì | Trạng thái |
|---|---|---|---|
| ViSEC / pitch-fusion (HUST) | ICASSP 2024, tr. 12386–12390; DOI 10.1109/ICASSP48485.2024.10448373; HF `hustep-lab/ViSEC` | **Bộ dữ liệu chính** + mốc đã công bố trên ViSEC | cần kiểm tên bài và đủ tác giả |
| arXiv 2604.01711 | ghi là "Human-Guided Reasoning with LLMs for Vietnamese SER" (nhãn link, chưa chắc là tên chính xác) | Đối thủ gần nhất: LLM cho SER tiếng Việt | cần kiểm tên chính xác |
| PhoWhisper | arXiv 2406.02555; mô hình `vinai/PhoWhisper-medium` | ASR | cần kiểm tên, tác giả |
| ViP-VL | arXiv 2606.10360 | Liên quan / mốc ViSEC mạnh | cần kiểm |
| VLSP 2025 ASR/SER | ACL Anthology 2025.vlsp-1.x | Liên quan | cần kiểm |
| Michaud & Vũ Ngọc Tuấn 2004 | Speech Prosody 2004 | Ngữ âm thanh điệu tiếng Việt | cần kiểm |
| Chang và cs. | PLOS ONE 2023, DOI 10.1371/journal.pone.0283635 | Thanh điệu × cảm xúc | cần kiểm |
| arXiv 2609.26054 | SER lâm sàng tiếng Trung | Thanh điệu × cảm xúc | cần kiểm |
| VNEMOS, UIT-VSMEC, ViGoEmotions, ViDA; VoxEmo, SEABED | các mã arXiv / LREC trong `notes/huong_tieng_viet.md` | Bộ dữ liệu / liên quan tiếng Việt, đa ngôn ngữ | cần kiểm |
| wav2vec2 CTC tiếng Việt | mô hình `nguyenvulebinh/wav2vec2-base-vietnamese-250h`, `nguyenvulebinh/wav2vec2-large-vi-vlsp2020` | Căn chỉnh âm tiết (ALIGN) | thiếu trích dẫn bài wav2vec2 |
| MFA (Montreal Forced Aligner) | tài liệu mô hình tiếng Việt v2.0.0 | Căn chỉnh (đã cân nhắc, không dùng) | thiếu trích dẫn |

### 7.3 Công cụ đang dùng nhưng chưa có trích dẫn nào (phải bổ sung)
LLaMA-3-8B-Instruct (mô hình nền); Qwen2.5-7B-Instruct (TPqwen); QLoRA 4-bit nf4 / bitsandbytes (PEFT); Praat / parselmouth (đặc trưng giọng); wav2vec2 / XLS-R (căn chỉnh, mốc SSL); IEMOCAP (bộ dữ liệu mốc); bootstrap theo nhóm (kiểm định); PhoBERT (mốc chữ dự kiến). **Không ghi tên bài / tác giả ở đây khi chưa kiểm**; khi viết bài thì lấy từ trang chính thức của từng công cụ (việc W1 trong `ROADMAP.md`).

## 8. Hạn chế đã biết
Speaker 0 chiếm 44% (fold 0); lời từ ASR, không có lời chuẩn; 2 seed (nhiễu khoảng ±1,7); một bộ dữ liệu; chưa có mốc âm thanh / chữ mạnh; so IEMOCAP khác thiết lập (5 so với 4 lớp, có/không ngữ cảnh, A100 so với T4 4-bit); giấy phép ViSEC chưa rõ. Chi tiết: `docs/HAN_CHE_BAI.md`, `docs/DANH_GIA_TONG_THE_2026-12-09.md` mục 5.
