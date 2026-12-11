# FeelingVnmeseInvest — Giọng nói trong LLM nhận diện cảm xúc tiếng Việt

**Câu hỏi nghiên cứu:** ở một ngôn ngữ có thanh điệu như tiếng Việt, LLM dùng thông tin giọng (prosody) để nhận diện cảm xúc như thế nào, và nút thắt nằm ở đâu?

- Lab cô Quý. Người làm: Minh Trí; Thực (đề tài 2: SpeechCueLLM/VowelPrompt trên IEMOCAP) góp ý hướng.
- Mọi việc nặng chạy trên **Kaggle GPU T4 x2**; máy cá nhân chỉ kiểm logic bằng mô hình tí hon (`_local_test/`).
- Mục tiêu: **Interspeech 2027, hạn 09/02/2027**.

## Bắt đầu ở đâu (bản đồ tài liệu)

| File | Dùng để | Cách cập nhật |
|---|---|---|
| `HANDOFF.md` | **Trạng thái hiện tại + việc tiếp** (đọc đầu tiên) | sửa đè mỗi phiên, giữ ngắn |
| `docs/TRANG_THAI_PHUONG_PHAP.md` | Cây trạng thái + bảng số mọi phương pháp | sửa ngay khi có kết quả |
| `ROADMAP.md` | Việc tiếp (giả thuyết, script, giờ GPU, tiêu chí), lịch Kaggle, khả năng đăng | khi đổi kế hoạch |
| `PIPELINE.md` | Từng bước input → script → output (hiện có + cải tiến) | khi thêm bước |
| `WORKLOG.md` | Nhật ký từng phiên | chỉ nối thêm |
| `docs/TONG_HOP_DE_TAI_3.md` (+ `.html/.pdf`) | **Tổng hợp từ đầu đến cuối cho người mới**: dòng thời gian, dữ liệu, pipeline, ký hiệu, kết quả, danh sách paper | khi có mốc lớn |
| `docs/DANH_GIA_TONG_THE_2026-12-09.md` | Đạt yêu cầu chưa; điểm mạnh/yếu; mối đe dọa tới tính đúng đắn | theo đợt |
| `docs/layers/CHAN_DOAN_LOI_2026-12-09.md` (+ `results/DIAG/`, `src/analysis/diagnose_p4.py`) | Chẩn đoán lỗi trên preds sẵn có: ma trận nhầm, sửa/hỏng, ASR, ổn định, hiệu chỉnh | khi có run mới |
| `docs/DUONG_LOI_MOI_2026-12-09.md` | **Đường lối mới** (bản ngắn): học được gì, vì sao chọn SSL + hiệu chỉnh, thử nghiệm nào quyết định | khi đổi hướng |
| `BAO_CAO_TIEN_DO_2026-12-10.md` (+ `docs/*.html/.pdf`) | Báo cáo tiến độ cho cô | bản mới theo ngày |
| `docs/SLIDE_BAO_CAO_2026-12-10.html/.pdf`, `docs/KICH_BAN_SLIDE_2026-12-10.md` | Slide + kịch bản nói + hỏi đáp | theo buổi báo cáo |
| `docs/layers/PREREG_*.md`, `KET_QUA_*.md` | Quy tắc khoá trước / kết quả từng đợt | một file mỗi đợt |
| `docs/KAGGLE_RUNBOOK.md` | Notebook nào chạy ở đâu, input gì | khi có notebook mới |
| `docs/history/` | Bản cũ: HANDOFF dài, ROADMAP/PIPELINE cũ, README cũ, báo cáo 07/12 và 08/12 | không sửa |

**Kết quả chính** (2 seed): giọng giúp +6,0 (TP 41,9 so với chỉ lời 35,8); prompt tiếng Việt 44,5; nhãn có dấu cách 46,0; vector giọng kém hơn mô tả chữ; Qwen2.5 không khác. Chẩn đoán 09/12: sau hiệu chỉnh trên val, TPvi/TPsp ≈ TP, giọng giúp vững (+6,8), Qwen +1,3; hướng mới P4 = embedding SSL (`docs/DUONG_LOI_MOI_2026-12-09.md`). Chi tiết: `HANDOFF.md` mục 2.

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
| `docs/history/` | Bản cũ (không sửa): HANDOFF dài, ROADMAP/PIPELINE cũ, README cũ, báo cáo 07/12, WORKLOG lab 03–04/12 |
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
