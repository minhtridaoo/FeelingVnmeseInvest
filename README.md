# FeelingVnmeseInvest — Giọng nói trong LLM nhận diện cảm xúc tiếng Việt

**Câu hỏi nghiên cứu:** ở một ngôn ngữ có thanh điệu như tiếng Việt, LLM dùng thông tin giọng (prosody) để nhận diện cảm xúc như thế nào? Cao độ (F0) bị thanh điệu chen vào thì phải đưa giọng vào LLM ra sao để mô hình *thực sự dùng* nó?

**Bối cảnh:**
- Lab cô Quý. Người làm: Minh Trí; Thực (đề tài 2: SpeechCueLLM/VowelPrompt trên IEMOCAP) góp ý hướng.
- Cô góp ý nên "invest trên tiếng Việt" (12/2026).
- Hướng của Thực: chạy tiếng Việt có giọng kèm lời, mổ các layer, rồi **xử lý lại đầu vào + LoRA ít**.

**Ràng buộc:** mọi việc nặng chạy trên **Kaggle GPU T4 x2**. Máy cá nhân chỉ kiểm logic bằng dữ liệu tí hon.

## Kết quả đến nay (thăm dò, 03–04/12/2026)

| Mã | Kết quả | Trạng thái |
|---|---|---|
| V0 | ViSEC: 5.280 câu, 147 người nói, 4 cảm xúc. Có 7 điểm cần xử lý: speaker 0 chiếm 42%, 277 nhóm audio trùng, miền Trung chỉ 326 câu, không có bản ghi lời | Xong |
| V1a | Lời lấy bằng PhoWhisper-medium (Kaggle, lần 4 thành công), 5.280/5.280 câu × (âm thanh gốc, bản làm phẳng F0) | Xong |
| **G2** (V2) | **Làm phẳng F0 phá lời tiếng Việt theo đúng kiểu thanh điệu.** 14,8% phép thay chỉ đổi thanh (đối chứng 0,13%); 62,8% bị đổi thành thanh ngang | Ủng hộ mạnh; còn thiếu đối chứng PSOLA giữ F0 và đối chứng tiếng Anh |
| G1 (V1b) | Phần F0 do thanh điệu tạo ra không mang cảm xúc ở mức thống kê câu | Không đạt quy tắc khoá trước |
| **L1** | Mổ 11 layer của LLaMA-3-8B + adapter SpeechCueLLM (fold_5) trên ViSEC | Xong |

**Kết luận L1:**
1. Mô hình đọc được mô tả giọng: giải mã lại 5 đặc trưng được R² 0,85.
2. Giọng thêm khoảng 3 điểm macro-F1 trong biểu diễn (CI > 0). Khi bỏ speaker 0, hiệu yếu đi.
3. Thông tin giọng không mất ở các layer cuối. Nhãn chỉ được đọc ra ở L24–L32.
4. **Nút thắt ở đầu vào:** dòng mô tả chở đúng 5 mức đặc trưng. Probe khi chỉ có giọng đạt 37,5, bằng logistic trên 5 con số (37,6).
5. Đầu ra thấp hơn biểu diễn 6 điểm, nghi do lệch nhãn (dự đoán quá nhiều neutral, bỏ sad).

**Định hướng paper (05/12):** [`docs/DINH_HUONG_PAPER_2026-12-05.md`](docs/DINH_HUONG_PAPER_2026-12-05.md). Kết quả chính sẽ là train trên ViSEC, đặt cạnh mốc IEMOCAP của Thực; phần zero-shot là phân tích.

**Sơ đồ bài toán để trình bày với cô:** [`docs/pipeline_bai_toan.html`](docs/pipeline_bai_toan.html) (mở bằng trình duyệt).

Chi tiết từng bước: [`PIPELINE.md`](PIPELINE.md). Hướng tới paper: [`ROADMAP.md`](ROADMAP.md) (bản trực quan: [`docs/roadmap.html`](docs/roadmap.html)). Việc đang làm: [`HANDOFF.md`](HANDOFF.md).

**Lượt 2 chốt (07/12, 2 seed):** prompt tiếng Việt **44,5** (+2,6 so với TP, vững); mô tả mịn và LoRA ít từ adapter Thực **không khác**. Xem `docs/layers/KET_QUA_P2B_P2C_2026-12-07.md`.

**Đợt 3 (07/12, sẵn sàng chạy, `docs/layers/PREREG_P3.md`):** prompt tiếng Việt + adapter Thực; vector giọng vào thẳng LLM; mổ layer adapter đã train; nhãn có dấu cách; Qwen2.5. Lộ trình: `docs/KAGGLE_RUNBOOK.md`.

**Trạng thái mọi phương pháp:** [`docs/TRANG_THAI_PHUONG_PHAP.md`](docs/TRANG_THAI_PHUONG_PHAP.md). **P2 cuối (07/12, 2 seed):** T 35,8 · TP 41,9 · TPI3 42,2; giọng +6,0 vững; trừ thanh mức câu không khác. Sơ bộ: prompt tiếng Việt +3,9. Nhánh âm tiết đã dừng ([`docs/HAN_CHE_BAI.md`](docs/HAN_CHE_BAI.md)).

**Kết quả P2, train trên ViSEC (06/12, seed 42, sơ bộ):** [`docs/layers/KET_QUA_P2_2026-12-06.md`](docs/layers/KET_QUA_P2_2026-12-06.md)
- Macro-F1: Text 35,2 → SpeechCue 41,0 → đã trừ thanh 41,7 (greedy).
- **Giọng giúp, và vững** (+5,8; bỏ speaker 0 +3,2). *(Đính chính 07/12: so với IEMOCAP phải cùng cách tính: WF1 trung bình theo fold +4,9 so với +1,5, khoảng gấp 3; xem `BAO_CAO_TIEN_DO_2026-12-07.md`.)*
- Trừ thanh ở mức câu không khác (+0,7, CI chứa 0).
- Nhãn `sad` của LLaMA-3 (`>s`) làm greedy lệch: F1 của `sad` tụt khoảng 20 điểm.

**Đợt 2 (06/12, sẵn sàng chạy):** seed 7; prompt tiếng Việt (TP-vi); mô tả mịn 9 đặc trưng (I2); căn chỉnh âm tiết bằng CTC (`v1d`), rồi I3-CTC. Quy tắc ở `docs/layers/PREREG_P2B.md` và `PREREG_ALIGN.md`.

**Kết quả P0 + I1 + I3 (05/12, đủ):** [`docs/layers/KET_QUA_P0_I1_I3_2026-12-05.md`](docs/layers/KET_QUA_P0_I1_I3_2026-12-05.md)
- LLM chưa tích hợp giọng hơn phép ghép thẳng (P0a).
- Hiệu giọng không vững khi bỏ speaker 0 (P0d).
- Đổi vị trí mô tả không giúp (I1).
- Pitch trừ thanh chỉ giúp ở ngoài LLM, +1,1 (I3-c).
- → Bảng chính = train trên ViSEC (`docs/layers/PREREG_P2.md`, 3 notebook `notebooks/train_*`). Mục tiêu: Interspeech 2027 (hạn 09/02/2027).

## Cấu trúc

| Thư mục | Nội dung |
|---|---|
| `src/visec/` | V0 kiểm dữ liệu, V1a ASR PhoWhisper, V1b thanh điệu–F0 (G1), V2 làm phẳng F0 → ASR (G2) |
| `src/layers/` | L1: dựng prompt + đặc trưng Praat (`--format desc_first` = I1, `--pitch tone_residual` = I3), dump hidden, probe. P0: `p0_checks.py` (cũng so khuôn I1/I3 với L1 qua `--alt_name`) |
| `src/train/` | P2: `sft_lora.py` (QLoRA trên ViSEC, chấm điểm nhãn + greedy), `aggregate.py` (bảng chính + hiệu ghép cặp, gộp seed), `feat_baseline.py` (P2B-e). `src/layers/l3_trained_layers.py` (P3-d) |
| `notebooks/` | Notebook Kaggle: `v1a_*` (ASR), `l1_*` (mổ layer), `p0_i1_*` (P0 + I1), `i3_*` (I3), `train_{T,TP,TPI3}_*` (P2). File `make_notebook_*.py` đóng script vào notebook |
| `docs/vietnamese/` | Đề xuất hướng tiếng Việt (có đoạn LaTeX sửa đề cương của Thực), 7 điểm ViSEC, kết quả V1/V2 |
| `docs/layers/` | PREREG_L1, PREREG_P0, PREREG_I3, PREREG_P2, kết quả L1, P0/I1/I3, plan L2, hướng dẫn chạy L1 |
| `docs/messages/` | Tin nhắn đã/sẽ gửi Thực |
| `docs/history/` | Bản trích WORKLOG chung của lab, 03–04/12 |
| `results/visec_v0_v2/` | Báo cáo V0/V1/V2, lời ASR (`asr_orig.jsonl`, `asr_flat.jsonl`), fold V1, log Kaggle lần 4 |
| `results/L1/`, `results/P0/`, `results/I3/` | Bảng, hình, log của L1, P0 (+I1), I3 |
| `data/` | **Không đưa vào git.** Xem `data/README.md` |

**Ngoài repo (`.gitignore`):**
- `latex/` và `paper/`: đề cương AWM-JEPA, là đề tài khác, có sẵn trong thư mục này. Muốn đưa vào repo thì xoá 2 dòng tương ứng trong `.gitignore`.
- Audio ViSEC, adapter của Thực, hidden state.

## Chạy

| Bước | Notebook | Hướng dẫn |
|---|---|---|
| V1a | `notebooks/v1a_visec_phowhisper_kaggle.ipynb` | Mục 1 của `docs/vietnamese/01_VISEC_7_DIEM_VA_TRIEN_KHAI.md` |
| L1 | `notebooks/l1_layers_visec_kaggle.ipynb` | `docs/layers/HUONG_DAN_CHAY_L1.md` |
| P0 + I1 | `notebooks/p0_i1_visec_kaggle.ipynb` | Mục "Việc ngay" trong `HANDOFF.md` |
| I3 | `notebooks/i3_visec_kaggle.ipynb` | Ô markdown đầu notebook; quy tắc ở `docs/layers/PREREG_I3.md` |

- **Kaggle input:** một dataset gồm `asr_orig.jsonl`, `v1_folds.csv` và `adapter_fold_5/`. Bản trên máy ở `lab cô quý/đề tài 2/ViSEC_VN/kaggle_upload_L1/`; trên Kaggle đã upload hôm 04/12.
- **Kiểm local** (thư mục `_local_test/`, gitignore):
  - builder: `--limit 40 --nproc 1`;
  - dump: `--tiny_model _local_test/tiny_model --adapter _local_test/tiny_adapter --layers 0,1,2,4` (LLaMA 8M tham số, dùng tokenizer thật);
  - `peft` và `accelerate` không cài sẵn trên máy, nên đặt `PYTHONPATH=_local_test/pylib` trên cùng dòng lệnh;
  - input tí hon có sẵn: `_local_test/t_inputs` (L1), `_local_test/t_i3` (I3), hidden `_local_test/t_hs`, `_local_test/t_hs_i3`. Ví dụ:
    `python src/layers/p0_checks.py --hs _local_test/t_hs --inputs _local_test/t_inputs --hs_alt _local_test/t_hs_i3 --inputs_alt _local_test/t_i3 --alt_name I3 --alt_conds TP,TPs,P --only_alt --out _local_test/t_i3_res --quick --n_boot 200`
