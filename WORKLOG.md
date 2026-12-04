# WORKLOG — FeelingVnmeseInvest

Chỉ nối thêm vào cuối. Nhãn: `EXECUTED` / `PENDING` / `PROPOSED`. Bản đầy đủ của 03–04/12 (trước khi có repo) nằm ở `docs/history/WORKLOG_lab_2026-12-03_04.md`.

## 2026-12-03/04 — Hướng tiếng Việt, V0–V2

**Trạng thái:** `EXECUTED`.

- Cô góp ý "invest trên tiếng Việt". Đề xuất ở `docs/vietnamese/00_DE_XUAT_HUONG_TIENG_VIET.md` (G1/G2/G3, phương án A/B).
- V0: kiểm ViSEC, ra 7 điểm cần xử lý.
- V1a: PhoWhisper trên Kaggle, hỏng 3 lần do lỗi code (OOM; dict bị pipeline sửa; biến `gc` trùng tên module), **lần 4 thành công**. Bài học: mỗi câu cần khoảng 3,9 GiB GPU; code viết cho GPU cũng phải chạy thử trên CPU.
- V2 (G2) ủng hộ mạnh; V1b (G1) không đạt. Kết quả ở `docs/vietnamese/02_KET_QUA_V1_V2_2026-12-04.md`.
- Tin nhắn gửi Thực ở `docs/messages/GUI_THUC_V1_V2_2026-12-04.md`. **Chưa rõ đã gửi chưa.**

## 2026-12-04 13:30 — L1: code + notebook

**Trạng thái:** `EXECUTED`.

- Thực share adapter SpeechCueLLM (5 fold, LLaMA-3-8B LoRA r16, IEMOCAP 5 nhãn; Google Drive tài khoản thứ 2, ổ H:).
- Viết builder, dump, probe, notebook Kaggle và `PREREG_L1`.
- **Phát hiện kỹ thuật:**
  - Nhãn `sad` tách token thành `>s`+`ad`, nên điểm nhãn đọc ở 2 vị trí.
  - Vì LLM chỉ nhìn ngược, token lời đứng trước mô tả giống hệt nhau ở T/TP/TPs → thêm pool `text2`.
  - Multiprocessing Pool chạy lại cả script trên Windows → local dùng `--nproc 1`.

## 2026-12-04 17:00 — L1: kết quả Kaggle

**Trạng thái:** `EXECUTED`.

- Đủ 16/16 phần; gen_check khớp 8/8; dump 65 phút, probe 27 phút.
- H1 ĐẠT (+3,05 / +3,14 / +2,82 ở L4 / L16 / L32); H2 KHÔNG ĐẠT; H3 ĐẠT (R² 0,85); H4 ĐẠT (+6,2, nghi do lệch nhãn).
- Probe P 37,5 ≈ logistic trên 5 đặc trưng 37,6 → nút thắt ở đầu vào.

## 2026-12-04 17:30 — P0 + I1: code + notebook

**Trạng thái:** `EXECUTED` (code, kiểm tí hon); `PENDING` (chạy Kaggle).

- `src/layers/p0_checks.py`: P0a–d và I1.
- Builder thêm `--format desc_first`.
- Notebook `p0_i1_visec_kaggle.ipynb`: tự dùng output L1 nếu có, không thì dump lại.
- `docs/layers/PREREG_P0.md` khoá trước khi chạy.

## 2026-12-04 19:00 — Gom thành repo FeelingVnmeseInvest + bắt đầu I3

**Trạng thái:** `EXECUTED` (sắp xếp, harness); `PENDING` (I3 chưa có notebook).

- Theo yêu cầu của Trí, gom toàn bộ phần làm ngày 03–04/12 vào `lab cô quý/đề tài 3/`, làm gốc repo `github.com/minhtridaoo/FeelingVnmeseInvest`. Chưa `git init`, chưa push; Trí tự push.
- Nguồn đã gom:
  - notes/scripts/notebook V0–V2 từ worktree `sharp-bouman-dcd791/notes/`;
  - kết quả từ `đề tài 2/ViSEC_VN/outputs/`;
  - L1/P0 từ `đề tài 3/vi-prosody-llm-layers/` (thư mục này đã gộp vào, xoá);
  - bản L1 cũ đã commit `53000a3` trên nhánh `claude/lora-layer-analysis-5e673b` của repo `D:\MINHTRIHOCCODE`.
- Bản gốc ở `đề tài 2/ViSEC_VN/` giữ nguyên; **repo này là bản chính** từ nay.
- Harness mới: README, PIPELINE, ROADMAP, WORKLOG, HANDOFF.
- I3: builder thêm `--pitch tone_residual`. Cách làm: F0 tại 5 điểm mỗi âm tiết, khuôn thanh theo (vùng, thanh, điểm) học cross-fit trên 4 fold còn lại, đặc trưng pitch = trung bình/độ lệch chuẩn của phần dư. Đã chạy thử 40 câu. Builder cũng in mốc logistic trên 5 đặc trưng.
- `latex/` và `paper/` (đề cương AWM-JEPA, đề tài khác) có sẵn trong thư mục; để ngoài git qua `.gitignore`.
