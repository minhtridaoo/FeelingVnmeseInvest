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

## 2026-12-04 (phiên tiếp theo) — Tin nhắn Thực + I3 xong code và notebook

**Trạng thái:** `EXECUTED` (code, kiểm tí hon, tin nhắn); `PENDING` (Trí push, gửi tin, chạy P0 và I3 trên Kaggle).

- Kiểm lại việc gom repo và harness của phiên trước: đã đủ, không làm lại. Trong lúc phiên này chạy, Trí đã `git init` và push commit đầu `ddb8498` (18:02). Phần dưới đây chưa commit.
- **Tin nhắn Thực:** `docs/messages/GUI_THUC_L1_2026-12-04.md`. Gồm 5 kết quả L1, phần đang chạy (P0, I1, I3), hạn chế, và 3 câu hỏi (adapter fold/seed khác, E0b, rows R2 IEMOCAP S5).
- **I3:**
  - `p0_checks.py` tổng quát hoá phần I1 thành khối ALT (`--hs_alt`, `--inputs_alt`, `--alt_name`, `--alt_conds`, `--only_alt`). Thêm so P(alt) − P(gốc).
  - Khi đặc trưng đổi (I3), script tính thêm logistic z(alt) − z(gốc) và ghép thẳng [T ⊕ z(alt)] − [T ⊕ z].
  - `--only_alt` bỏ P0b-base, P0c, P0d. File kết quả đặt tên `i3_*`.
  - P0b giờ báo thêm đầu ra của điều kiện P.
  - `docs/layers/PREREG_I3.md`: khoá trước khi chạy. Có 4 kiểm hợp lệ, quy tắc I3-a..e, bảng đọc kết quả. Dự đoán trước là hiệu nhỏ (≤ 1 điểm), vì khuôn thanh chỉ giải thích khoảng 11% biến thiên F0 (V1).
  - `notebooks/make_notebook_i3.py` → `notebooks/i3_visec_kaggle.ipynb`, 12 cell. Tự tìm hidden L1 trong input; không có thì dump lại chỉ adapter.
  - Kiểm tí hon (40 câu, mô hình 8M): dump I3 (TP/TPs/P, 2 shard) chạy được; `p0_checks` chạy hết ở cả chế độ I3 lẫn P0 + I1 cũ (`--hs_i1`). Mọi cell code của 2 notebook parse được.
  - Trên 40 câu: mức volume/rate/donor giống L1 100%; mức pitch giống 47%; R² khuôn thanh 0,04 (quá ít câu, chưa có nghĩa).
- **Notebook P0 đóng lại:** chỉ cell builder và cell `p0_checks.py` đổi. Bản cũ trong Downloads vẫn dùng được.
- **P2 chưa làm:** để sau P0, vì P0b quyết định có cần LoRA hay không.
- `.claude/worktrees/lora-layer-analysis-5e673b/.scratch/` bị dọn giữa phiên. Lúc 18:03, `tiny_model`/`tiny_adapter` đã được chuyển sang `_local_test/`, và `.gitignore` có thêm dòng `_local_test/`. Mình bổ sung vào `_local_test/` các input và hidden tí hon (`t_inputs`, `t_i3`, `t_hs`, `t_hs_i3`), cùng `pylib` (cài lại `peft` 0.22 và `accelerate` 1.16).

## 2026-12-04 (tối) — P0 lần 1 hỏng ở P0d; sửa và ghi kết quả P0a–c

**Trạng thái:** `EXECUTED` (P0a–c, sửa lỗi, kiểm tí hon); `PENDING` (chạy lại P0 cho P0d + I1).

- Trí chạy P0 + I1 bằng notebook riêng `ojanek/l1-layers-visec-kaggle-2`, input là output của `ojanek/l1-layers-visec-kaggle` (L1). Kaggle API: L1 COMPLETE, có đủ 16 phần `l1_hs`; `-2` ERROR, 0 file output, nên `i1_hs` đã mất. Build, smoke 8/8 và dump I1 (khoảng 25 phút) đều ổn. `p0_checks.py` dừng ở P0d với `ValueError: zero-size array`.
- **Nguyên nhân:** fold 0 của `v1_folds.csv` = đúng 2.217 câu của speaker 0; fold 1–4 không có speaker 0. Bỏ speaker 0 thì fold 0 rỗng; khi chọn λ trên fold validation rỗng thì `macro_f1` gặp mảng rỗng.
  - Kiểm tí hon trước đó không bắt được, vì `--quick` chỉ có 1 λ nên bỏ qua bước chọn λ. **Bài học:** kiểm tí hon phải chạy cả không `--quick`.
- **Sửa:**
  - `cv_probe` và `calibrate` lặp trên các fold có mặt;
  - PCA chặn hạng theo kích thước dữ liệu (chỉ có tác dụng khi dữ liệu tí hon);
  - P0d in số câu và các fold còn lại;
  - notebook P0/I3 dùng lại `i1_hs`/`i3_hs` có sẵn trong input.
- **Kiểm:** bản cũ tái hiện được lỗi trên input tí hon có fold 0 chỉ chứa speaker 0. Bản mới chạy qua cả P0 và I3, có và không có `--quick`.
- **Kết quả từng phần:** `docs/layers/KET_QUA_P0_2026-12-04_mot_phan.md`. Log ở `results/P0/kaggle_run1_loi_P0d.log`.
  - P0a "chưa tích hợp" (+1,18 @L32);
  - P0b KHÔNG ĐẠT (lấp 56%, còn +2,49 CI > 0);
  - P0c r64.
- **Hệ quả cho cách đọc L1:** "bỏ speaker 0 lúc đánh giá" = bỏ nguyên fold 0.

## 2026-12-05 — Rà tiến độ đầu ngày + roadmap trực quan

**Trạng thái:** `EXECUTED` (rà soát, roadmap, harness); `PENDING` (Trí commit, chạy lại P0, chạy I3, gửi tin Thực).

- Kiểm bằng Kaggle API: `l1-layers-visec-kaggle-2` vẫn ERROR (04/12 10:39 UTC). Chưa có lần chạy P0/I3 nào mới. `l1-layers-visec-kaggle` COMPLETE.
- Git: `3f412ed` (I3) đã push. Phần 04/12 tối (sửa P0d, Save Version thẳng, KET_QUA_P0 một phần) chưa commit.
- **Roadmap trực quan:**
  - `docs/roadmap.html` gồm: việc của Trí; 5 giai đoạn với trạng thái; điểm quyết định; mốc M1–M5; bảng khẳng định ↔ bằng chứng.
  - `ROADMAP.md` thêm sơ đồ mermaid ở đầu. Cập nhật C2, C4 bằng P0a, P0b; cập nhật trạng thái M1, M2.
- Thư mục push Kaggle cho P0 (notebook mới + metadata của `-2`) chuyển vào `_local_test/kaggle_push_p0/` (gitignore). Dọn thư mục tạm `%TEMP%\fvi_i3`.
- README thêm tóm tắt kết quả P0 lần 1 và link roadmap.
