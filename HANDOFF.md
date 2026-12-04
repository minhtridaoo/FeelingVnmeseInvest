# HANDOFF — FeelingVnmeseInvest

## ▶ TRẠNG THÁI HIỆN TẠI — 04/12/2026 19:00

**Cho session mới: đọc theo thứ tự** `HANDOFF.md` (file này) → `README.md` → `PIPELINE.md` → `docs/layers/KET_QUA_L1_2026-12-04.md` → `docs/layers/PREREG_P0.md`.

**Đã có:**
- V0–V2 xong: G2 ủng hộ mạnh, G1 không đạt.
- L1 xong: mô hình đọc được mô tả giọng; giọng thêm khoảng 3 điểm trong biểu diễn; thông tin không mất ở cuối; nút thắt ở đầu vào; đầu ra thấp hơn biểu diễn 6 điểm, nghi do lệch nhãn.
- Code và notebook P0 + I1 xong, kiểm bằng mô hình tí hon.

**Việc ngay (Trí):**
1. Push repo lên GitHub (lệnh ở cuối file này).
2. Chạy `notebooks/p0_i1_visec_kaggle.ipynb` trên Kaggle T4 x2:
   - Input: dataset đã upload hôm L1 (`asr_orig.jsonl`, `v1_folds.csv`, `adapter_fold_5/`). Nếu L1 đã Save Version thì add thêm output của notebook L1.
   - Chạy tay cell 1 → 5 đến `SMOKE OK`, rồi Save Version → Save & Run All.
   - Thời gian: khoảng 1,5 giờ nếu có output L1, khoảng 2,5 giờ nếu không.
   - Tải `p0_results.zip` về.

**Việc tiếp (Claude, session sau):**
1. Đọc `p0_results.zip` theo `docs/layers/PREREG_P0.md`, ghi kết quả vào `docs/layers/`.
2. **I3, phần còn lại:**
   - thêm `--alt_name` và `--only_alt` vào `src/layers/p0_checks.py` (phần I1 hiện cố định tên "I1"; I3 không có T nên chỉ dùng TP/TPs/P);
   - viết `notebooks/make_notebook_i3.py`: builder `--pitch tone_residual` → assert phần volume/rate giống L1 → smoke 8 câu → dump adapter TP, TPs, P → phân tích;
   - viết `docs/layers/PREREG_I3.md` trước khi chạy.
3. Soạn tin nhắn gửi Thực kết quả L1 (+ P0), đặt ở `docs/messages/`.
4. Sau P0: chọn hướng P1 (I2/I3) hay P2 (LoRA ít), theo bảng "Đọc kết quả gộp" trong PREREG_P0.

- **Lưu ý notebook:** `notebooks/*.ipynb` là bản đã kiểm, trùng với bản Trí đang có trong Downloads. Cell `l1_build_inputs.py` bên trong là bản **trước I3**.
  - Chạy P0 thì không ảnh hưởng: `--pitch` mặc định `raw`, nên kết quả như cũ.
  - Khi cần notebook có I3, chạy `python notebooks/make_notebook_p0.py` để đóng lại; đã thử 04/12, chỉ cell builder thay đổi.

**Còn mở:**
- Hỏi cô: tiếng Việt là trục chính (A) hay nhánh phụ (B).
- Giấy phép ViSEC.
- Đăng ký dữ liệu VLSP SER (có lời chuẩn).
- Đối chứng PSOLA giữ F0 và đối chứng tiếng Anh cho G2.
- Hỏi Thực có thay E0b bằng phép thử trên ViSEC không.

## Ràng buộc làm việc

- Việc nặng chỉ chạy trên Kaggle T4 x2 (2 tài khoản). Máy cá nhân chỉ dùng `--limit 40 --nproc 1` và `--tiny_model`.
- Quy tắc quyết định viết trước khi chạy. Không nói quá kết quả.
- Không sửa file của Thực (đề cương `đề tài 2/decuongnghiencu/decuong.tex`); chỉ đưa đoạn vá.
- **Claude không tự push.** Trí tự push.
- Dữ liệu và gói Kaggle ở ngoài repo: xem `data/README.md`.

## Push lên GitHub (Trí tự chạy, trong PowerShell)

```powershell
cd "D:\MINHTRIHOCCODE\LABB\workspace\lab cô quý\đề tài 3"
git init -b main
git add .
git status
git commit -m "Init FeelingVnmeseInvest: V0-V2, L1, P0/I1, I3 builder, harness"
git remote add origin https://github.com/minhtridaoo/FeelingVnmeseInvest.git
git push -u origin main
```

- Xem `git status` trước khi commit: **không** được có `latex/`, `paper/`, file `.safetensors` hay `.zip`.
- Nếu repo GitHub đã có sẵn commit (ví dụ README tạo trên web), chạy `git pull origin main --allow-unrelated-histories` trước khi push.
- Thư mục này nằm bên trong repo git lớn `D:\MINHTRIHOCCODE`. `git init` ở đây tạo repo riêng; repo lớn sẽ thấy nó như một thư mục chưa theo dõi, không ảnh hưởng gì.
