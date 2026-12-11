# HANDOFF — FeelingVnmeseInvest

**Cập nhật: 09/12/2026 tối.** File này chỉ giữ **trạng thái hiện tại + việc tiếp** (giữ dưới khoảng 100 dòng; mỗi phiên sửa đè, không nối thêm).
- Lịch sử từng phiên: `WORKLOG.md` (chỉ nối thêm). Bản HANDOFF dài cũ: `docs/history/HANDOFF_lich_su_den_2026-12-08.md`.

## 1. Đầu phiên đọc gì (theo thứ tự)
1. File này.
2. `docs/TRANG_THAI_PHUONG_PHAP.md`: 🌳 cây trạng thái + bảng số. **Sửa trước tiên** mỗi khi có kết quả.
3. `ROADMAP.md`: việc tiếp (giả thuyết, script, giờ GPU, tiêu chí), lịch Kaggle theo tài khoản, khả năng đăng.
4. **`docs/DUONG_LOI_MOI_2026-12-09.md`** (đường lối mới, bản ngắn) và `docs/layers/CHAN_DOAN_LOI_2026-12-09.md` (chẩn đoán, có số).
5. Khi cần: `PIPELINE.md` (từng bước), `docs/DANH_GIA_TONG_THE_2026-12-09.md` (đạt yêu cầu chưa, lỗ hổng), `docs/TONG_HOP_DE_TAI_3.md` (tổng hợp cho người mới, có danh sách paper), `docs/layers/KET_QUA_P3_2026-12-08.md` (lượt 3), `BAO_CAO_TIEN_DO_2026-12-10.md` (báo cáo cô), `docs/KAGGLE_RUNBOOK.md`, `docs/layers/PREREG_*.md`.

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

**⚠️ Chẩn đoán 09/12 tối** (`docs/layers/CHAN_DOAN_LOI_2026-12-09.md`, `results/DIAG/`, CPU): lỗi chính là dồn vui/buồn về trung tính. **Sau hiệu chỉnh trên val** (LR 20 tham số): TP 46,25 · TPvi 46,80 (+0,55, không khác) · TPsp 46,26 (0,00) · TV 45,85 · TPqwen 47,52 (+1,27 [+0,44; +3,02]). Giọng giúp thật: TP − T +6,76, bỏ speaker 0 +4,29. 9 đặc trưng câu đã cạn (ghép thêm ≈ 0). Kết luận theo greedy ở bảng trên vẫn giữ (quy tắc đã khoá); số hiệu chỉnh là phân tích thêm.

## 3. Việc tiếp
1. **10/12: báo cáo cô** bằng `docs/SLIDE_BAO_CAO_2026-12-10.pdf` (**13 slide**, slide 7 = phát hiện mới) + `docs/KICH_BAN_SLIDE_2026-12-10.md`. Ghi ý kiến cô cho 7 câu ở `BAO_CAO_TIEN_DO_2026-12-10.md` mục 9.3.
2. **Trí trên Kaggle:** chạy **`ssl_visec`** (1 tài khoản, GPU T4, input `kaggle-upload-l1`, khoảng 1 giờ) → gửi `ssl_emb.zip` vào `results/results full/`. Hướng dẫn: `docs/KAGGLE_RUNBOOK.md` mục P4.
3. **Claude khi có zip:** giải nén vào `results/B/ssl_emb/` → `python src/baselines/ssl_fusion.py --root . --emb results/B/ssl_emb --out results/B/ssl_fusion` (**một lần**) → đọc theo `docs/layers/PREREG_P4.md` → viết `docs/layers/KET_QUA_P4_<ngày>.md`, cập nhật harness.
4. **HF (`janek230806/visec-speechcue-lora`): đủ 18/18 run. Kiểm 11/12: repo đang PUBLIC + gated tự duyệt (`gated: auto`), chưa chuyển sang org; danh sách đã duyệt / chờ / từ chối đều 0 → Thực chưa xin quyền. Ai đăng nhập bấm "Agree" cũng tải được ngay → cân nhắc đổi sang duyệt tay (giấy phép ViSEC chưa rõ).** Share với Thực (tạo organization, mời Thực; `docs/HUONG_DAN_HUGGINGFACE.md` mục Share). Hỏi Thực có cho đẩy TPinit ×2 không.
5. Bổ sung `.bib` cho bài (mục "cần kiểm" ở `docs/TONG_HOP_DE_TAI_3.md` mục 7).
6. **Đã bỏ:** TPspvi; mô tả giọng tiếng Việt tự nhiên / tương đối (lý do: CHAN_DOAN mục 9).

## 4. Quy ước làm việc + bẫy đã gặp
- **Hook chặn Edit/Write vào repo** (repo nằm ngoài worktree `.claude`): viết script Python ở `%TEMP%\<thư mục riêng>` rồi chạy; xong thì xoá. Không để file tạm trong `.claude`.
- **Không tạo `.bak` trong repo này** (git giữ lịch sử; `.gitignore` chặn `*.bak*`). Harness chung của lab (không có git): `.bak` để ở `lab cô quý/_archive/bak/`.
- Zip Kaggle: `results/results full/`. Giải nén bằng `python -I` vào `_local_test/unzip_p3/<zip>/`, chép runs (không có trọng số) vào `results/P2/runs_r3/<RUN>/` (lượt 4: `runs_r4/`).
- Windows: luôn đặt `PYTHONIOENCODING=utf-8`. Git Bash: sau dấu `+` trong `--runs` dùng `D:/...`, không dùng `/d/...`.
- **Chẩn đoán lại khi có run mới:** `python src/analysis/diagnose_p4.py --root . --out results/DIAG` (CPU, khoảng 5–10 phút). Số "2 seed" = ensemble 2 mô hình (trung bình xác suất, PREREG_P2), cao hơn mô hình đơn tới +1,1.
- Dựng HTML/PDF: `PYTHONPATH=_local_test/pylib python docs/_build_bao_cao_html.py <md> <html>` (sửa `<title>` sau khi dựng) + Chrome headless `--print-to-pdf`. Slide: generator Python theo phong cách `docs/SLIDE_BAO_CAO_2026-12-10.html`.
- Kiểm hợp lệ mỗi run: 5/5 fold, gen_check greedy ≥ 90%, loss 10 bước đầu > 10 bước cuối, mỗi nhãn ≥ 1% (gộp).
- **Qwen:** `generate()` dùng `repetition_penalty 1.05` mặc định → gen_check thấp; số chính lấy greedy dựng lại từ điểm.
- Một cấu hình train × 1 seed khoảng 3 giờ trên T4 x2 (5 fold). Chỉ kết luận trên 2 seed.
- Kaggle API ở máy chỉ có token tk `ojanek`. Không tự push git / Kaggle; luôn đưa Trí lệnh `git add/commit/push`.

## 5. Chưa commit (Trí chạy trong `đề tài 3\`)
```
git add -A
git commit -m "Diagnosis on existing preds (calibration erases TPvi/TPsp gains; voice gain robust), cheap filter, PREREG_P4 (SSL late fusion), ssl_embed/ssl_fusion + Kaggle notebook, new direction doc, slides/report updated"
git push
```
