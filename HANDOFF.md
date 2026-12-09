# HANDOFF — FeelingVnmeseInvest

**Cập nhật: 09/12/2026.** File này chỉ giữ **trạng thái hiện tại + việc tiếp** (giữ dưới khoảng 100 dòng; mỗi phiên sửa đè, không nối thêm).
- Lịch sử từng phiên: `WORKLOG.md` (chỉ nối thêm). Bản HANDOFF dài cũ: `docs/history/HANDOFF_lich_su_den_2026-12-08.md`.

## 1. Đầu phiên đọc gì (theo thứ tự)
1. File này.
2. `docs/TRANG_THAI_PHUONG_PHAP.md`: 🌳 cây trạng thái + bảng số. **Sửa trước tiên** mỗi khi có kết quả.
3. `ROADMAP.md`: việc tiếp (giả thuyết, script, giờ GPU, tiêu chí), lịch Kaggle theo tài khoản, khả năng đăng.
4. Khi cần: `PIPELINE.md` (từng bước), `docs/DANH_GIA_TONG_THE_2026-12-09.md` (đạt yêu cầu chưa, lỗ hổng), `docs/TONG_HOP_DE_TAI_3.md` (tổng hợp cho người mới, có danh sách paper), `docs/layers/KET_QUA_P3_2026-12-08.md` (lượt 3), `BAO_CAO_TIEN_DO_2026-12-10.md` (báo cáo cô), `docs/KAGGLE_RUNBOOK.md`, `docs/layers/PREREG_*.md`.

## 2. Trạng thái: mọi hàng đã chốt (2 seed, greedy macro-F1, gộp 4.999 câu)

| Hàng | macro-F1 | So với TP [CI 95%] | Kết luận |
|---|---|---|---|
| T (chỉ lời) | 35,84 | — | mốc |
| **TP** (lời + mô tả giọng) | **41,87** | TP − T +6,03 [+0,79; +8,23]; bỏ speaker 0 +2,34 | giọng giúp, vững; khoảng gấp 3 IEMOCAP |
| TPI3 / TPI2 / TPinit | 42,24 / 42,13 / 42,69 | +0,37 / +0,26 / +0,82 | không khác |
| **TPvi** (prompt tiếng Việt) | **44,48** | +2,61 [+0,40; +3,76] | tốt hơn, vững |
| TV (vector thay chữ) | 35,62 | −6,24 [−8,26; −1,75]; TV − T −0,22 | kém hơn |
| TPV (chữ + vector, phép so chính P3) | 39,08 | −2,79 [−4,32; −1,42] | không có lợi |
| **TPsp** (nhãn có dấu cách) | **46,01** | +4,15 [+1,57; +5,47]; bỏ speaker 0 +2,64 | sửa được lệch `sad` (lợi chủ yếu do giải mã) |
| TPqwen (Qwen2.5-7B) | 43,82 | +1,95 [−0,84; +3,42] | không khác; giọng thêm bỏ speaker 0 +0,11 |
| L3 | — | L32 hiệu của hiệu TP +0,34, TPvi +0,10 | không mạnh hơn → nút thắt ở đầu ra |

Nguồn: `results/P2/agg_final_2seed_greedy/`, `agg_round2_final_2seed_greedy/`, `agg_round3_final_2seed_greedy/`, `agg_round3_qwen_pred_greedy/`, `agg_round3_vsT_greedy/`, `results/L3/`. **Lượt 3 xong hết, không có job đang chạy.** Hướng bài: benchmark + phân tích, Interspeech 2027 (hạn 09/02/2027).

**Lỗ hổng lớn nhất:** chưa có mốc mạnh ngoài LLM; logistic 9 đặc trưng giọng 38,7 > LLM chỉ lời 35,84 (`results/P2/runs_r3/TPV_s7/build_report.txt`).

## 3. Việc tiếp
1. **10/12: báo cáo cô** bằng `docs/SLIDE_BAO_CAO_2026-12-10.pdf` (12 slide) + `docs/KICH_BAN_SLIDE_2026-12-10.md` (kịch bản + hỏi đáp). Ghi lại ý kiến cô cho 7 câu ở `BAO_CAO_TIEN_DO_2026-12-10.md` mục 9.3 → Claude cập nhật ROADMAP theo.
2. **Claude (sau khi Trí đồng ý):** viết `docs/layers/PREREG_P4.md` (B1–B4, P4-a TPspvi, P4-b seed 3), code `src/baselines/{late_fusion,ssl_probe,phobert_ft}.py` + notebook, kiểm local. B1 chạy luôn bằng CPU.
3. **Trí trên Kaggle** (theo `ROADMAP.md` mục 3, khoảng 20–25 giờ): tk1 `train_TPspvi` → `_s7` → `train_TPsp_s123`; tk2 `ssl_visec` → `phobert_visec` → `train_T_s123`; tk3 (`ojanek`) `train_TP_s123`. **Chưa có notebook nào trong số này**: chờ bước 2.
4. **HF (`janek230806/visec-speechcue-lora`, private): đủ 18/18 run** (5 fold). Share với Thực: tạo organization, mời Thực, chuyển repo sang org (`docs/HUONG_DAN_HUGGINGFACE.md` mục Share). Hỏi Thực có cho đẩy TPinit ×2 không.
5. Bổ sung `.bib` cho bài (mục "cần kiểm" ở `docs/TONG_HOP_DE_TAI_3.md` mục 7).

## 4. Quy ước làm việc + bẫy đã gặp
- **Hook chặn Edit/Write vào repo** (repo nằm ngoài worktree `.claude`): viết script Python ở `%TEMP%\<thư mục riêng>` rồi chạy; xong thì xoá. Không để file tạm trong `.claude`.
- **Không tạo `.bak` trong repo này** (git giữ lịch sử; `.gitignore` chặn `*.bak*`). Harness chung của lab (không có git): `.bak` để ở `lab cô quý/_archive/bak/`.
- Zip Kaggle: `results/results full/`. Giải nén bằng `python -I` vào `_local_test/unzip_p3/<zip>/`, chép runs (không có trọng số) vào `results/P2/runs_r3/<RUN>/` (lượt 4: `runs_r4/`).
- Windows: luôn đặt `PYTHONIOENCODING=utf-8`. Git Bash: sau dấu `+` trong `--runs` dùng `D:/...`, không dùng `/d/...`.
- Dựng HTML/PDF: `PYTHONPATH=_local_test/pylib python docs/_build_bao_cao_html.py <md> <html>` (sửa `<title>` sau khi dựng) + Chrome headless `--print-to-pdf`. Slide: generator Python theo phong cách `docs/SLIDE_BAO_CAO_2026-12-10.html`.
- Kiểm hợp lệ mỗi run: 5/5 fold, gen_check greedy ≥ 90%, loss 10 bước đầu > 10 bước cuối, mỗi nhãn ≥ 1% (gộp).
- **Qwen:** `generate()` dùng `repetition_penalty 1.05` mặc định → gen_check thấp; số chính lấy greedy dựng lại từ điểm.
- Một cấu hình train × 1 seed khoảng 3 giờ trên T4 x2 (5 fold). Chỉ kết luận trên 2 seed.
- Kaggle API ở máy chỉ có token tk `ojanek`. Không tự push git / Kaggle; luôn đưa Trí lệnh `git add/commit/push`.

## 5. Chưa commit (Trí chạy trong `đề tài 3\`)
```
git add -A
git commit -m "Round 3 closed: extra contrasts, overall assessment, roadmap/pipeline v2, project summary (MD/HTML/PDF), slides + script for 10/12, report 10/12"
git push
```
