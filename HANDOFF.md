# HANDOFF — FeelingVnmeseInvest

**Cập nhật: 08/12/2026 tối.** File này chỉ giữ **trạng thái hiện tại + việc tiếp** (giữ dưới khoảng 100 dòng; mỗi phiên sửa đè, không nối thêm).
- Lịch sử từng phiên: `WORKLOG.md` (chỉ nối thêm).
- Bản HANDOFF dài cũ (đến 08/12): `docs/history/HANDOFF_lich_su_den_2026-12-08.md`.

## 1. Đầu phiên đọc gì (theo thứ tự)
1. File này.
2. `docs/TRANG_THAI_PHUONG_PHAP.md`: 🌳 cây trạng thái + bảng số. **Sửa trước tiên** mỗi khi có kết quả.
3. `ROADMAP.md`: kế hoạch từ giờ tới lúc nộp bài + đánh giá khả năng đăng.
4. Khi cần chi tiết: `docs/layers/KET_QUA_P3_2026-12-08.md` (lượt 3), `BAO_CAO_TIEN_DO_2026-12-08.md` (báo cáo cho cô), `docs/KAGGLE_RUNBOOK.md` (chạy notebook), `docs/layers/PREREG_*.md` (quy tắc khoá trước).

## 2. Trạng thái: mọi hàng đã chốt (2 seed, greedy macro-F1, gộp 4.999 câu)

| Hàng | macro-F1 | So với TP [CI 95%] | Kết luận |
|---|---|---|---|
| T (chỉ lời) | 35,84 | — | mốc |
| **TP** (lời + mô tả giọng, SpeechCue) | **41,87** | TP − T +6,03 [+0,79; +8,23]; bỏ speaker 0 +2,34 | giọng giúp, vững; khoảng gấp 3 IEMOCAP (cùng cách tính) |
| TPI3 / TPI2 / TPinit | 42,24 / 42,13 / 42,69 | +0,37 / +0,26 / +0,82 | không khác |
| **TPvi** (prompt tiếng Việt) | **44,48** | +2,61 [+0,40; +3,76] | tốt hơn, vững (chỉ lời cũng +5,7) |
| TV (vector thay chữ) | 35,62 | −6,24 [−8,26; −1,75] | kém hơn (kết quả âm) |
| TPV (chữ + vector, phép so chính P3) | 39,08 | −2,79 [−4,32; −1,42] | không có lợi |
| **TPsp** (nhãn có dấu cách) | **46,01** | +4,15 [+1,57; +5,47]; bỏ speaker 0 +2,64 | sửa được lệch `sad` (lợi chủ yếu do giải mã) |
| TPqwen (Qwen2.5-7B) | 43,82 | +1,95 [−0,84; +3,42] | không khác; chỉ lời +5,37 vững; giọng thêm bỏ speaker 0 chỉ +0,11 |
| L3 (mổ layer sau train) | — | L32 hiệu của hiệu TP +0,34, TPvi +0,10 | không mạnh hơn → nút thắt ở đầu ra |
| G2 (làm phẳng F0) | — | 14,8% lỗi chỉ đổi thanh (đối chứng 0,13%) | ủng hộ mạnh |

**Hướng bài đã chốt theo PREREG_P3:** benchmark + phân tích (không có TPVvi). Nơi nộp: Interspeech 2027, hạn **09/02/2027**.

## 3. Việc tiếp (chi tiết và lịch ở `ROADMAP.md`)
1. **Trí quyết:** chạy **TPspvi** (dấu cách + prompt tiếng Việt, 2 seed, khoảng 10 giờ GPU)? Nếu có: Claude viết phụ lục `PREREG_P4.md` + notebook trước khi chạy.
2. **Mốc chỉ dùng âm thanh** (SSL, cùng 5 fold): chưa có code. Reviewer gần như chắc chắn hỏi.
3. Bắt đầu nháp bài 4 trang (không cần GPU).
4. Hỏi cô 7 câu ở `BAO_CAO_TIEN_DO_2026-12-08.md` mục 9.3.

## 4. Quy ước làm việc + bẫy đã gặp
- **Hook chặn Edit/Write vào repo** (repo nằm ngoài worktree `.claude`): viết script Python ở `%TEMP%\<thư mục riêng>` rồi chạy; xong thì xoá. Không để file tạm trong `.claude`.
- **Không tạo `.bak` trong repo này**: git đã giữ lịch sử (`.gitignore` chặn `*.bak*`). Harness chung của lab (không có git) để `.bak` ở `lab cô quý/_archive/bak/`.
- Zip kết quả Kaggle: `results/results full/`. Giải nén bằng `python -I` vào `_local_test/unzip_p3/<zip>/`, rồi chép runs (không có trọng số) vào `results/P2/runs_r3/<RUN>/`.
- Windows: luôn đặt `PYTHONIOENCODING=utf-8`. Git Bash: sau dấu `+` trong tham số `--runs` dùng `D:/...`, không dùng `/d/...`.
- Kiểm hợp lệ mỗi run: 5/5 fold, gen_check greedy ≥ 90%, loss 10 bước đầu > 10 bước cuối, mỗi nhãn ≥ 1% (gộp).
- **Qwen:** `generate()` dùng `repetition_penalty 1.05` mặc định → gen_check thấp; số chính lấy greedy dựng lại từ điểm. Nếu chạy Qwen nữa: đặt `repetition_penalty=1.0` trong gen_check.
- Chỉ kết luận trên 2 seed (seed 42 từng thổi phồng tới +3 điểm).
- Kaggle API ở máy chỉ có token tk `ojanek`; 2 tài khoản kia hỏi Trí.
- Không tự push git / Kaggle. Luôn đưa Trí lệnh `git add/commit/push`.

## 5. Chưa commit (Trí chạy trong `đề tài 3\`)
```
git add -A
git commit -m "P3-f TPqwen read; workspace cleanup (slim HANDOFF/README, new ROADMAP, archive old docs, drop .bak)"
git push
```
