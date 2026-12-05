# HANDOFF — FeelingVnmeseInvest

## ▶ TRẠNG THÁI HIỆN TẠI — 05/12/2026 (đầu ngày: chưa chạy gì mới)

**Kiểm lúc đầu phiên (Kaggle API + git):**
- `l1-layers-visec-kaggle-2` (P0) vẫn ERROR từ 04/12 10:39 UTC, **chưa chạy lại**. I3 chưa chạy.
- Git: `3f412ed` (I3) đã push. Bản sửa lỗi P0d, notebook "Save Version thẳng", kết quả P0a–c và roadmap **chưa commit**.

**Roadmap trực quan:** `docs/roadmap.html` (mở bằng trình duyệt). Sơ đồ mermaid ở đầu `ROADMAP.md` (GitHub hiển thị được).

**Việc của Trí, theo thứ tự:**
1. Commit + push (lệnh ở cuối file).
2. **Chạy lại P0 (Kaggle tài khoản 1, khoảng 40 phút):**
   - mở `l1-layers-visec-kaggle-2` → File → Import Notebook → `notebooks/p0_i1_visec_kaggle.ipynb`;
   - giữ 2 input;
   - bấm thẳng Save Version → Save & Run All;
   - cell 3 phải in `CHẠY LẠI L1: False`; cuối log phải có `ALL OK`.
   - Hoặc Claude push qua API: thư mục `_local_test/kaggle_push_p0/` có sẵn, lệnh `python -m kaggle kernels push -p _local_test/kaggle_push_p0`.
3. **Chạy I3 (khoảng 1,5–2 giờ):** notebook mới từ `notebooks/i3_visec_kaggle.ipynb`.
   - Input: dataset `kaggle-upload-l1` + output `l1-layers-visec-kaggle`. Bấm thẳng Save Version.
   - Nếu chạy trên tài khoản 2 thì phải share dataset (và notebook L1) cho tài khoản đó. Không thì notebook tự dump lại L1 adapter (thêm khoảng 35 phút).
4. Gửi tin nhắn cho Thực: `docs/messages/GUI_THUC_L1_2026-12-04.md`, kèm link repo.
5. Gửi `p0_results.zip` và `i3_results.zip` cho Claude.
6. Hỏi cô: A (tiếng Việt là trục chính) hay B (nhánh phụ).

## ▷ TRẠNG THÁI TRƯỚC ĐÓ — 04/12/2026, P0 chạy lần 1 hỏng ở P0d (đã sửa) + I3 sẵn sàng

**Mới nhất:**
- **P0 lần 1 (Kaggle):** P0a, P0b, P0c có số. Bị dừng ở P0d, nên P0d và phần phân tích I1 chưa có; dump I1 thì đã xong. Xem `docs/layers/KET_QUA_P0_2026-12-04_mot_phan.md`.
  - P0a: LLM **chưa** tích hợp hơn phép ghép thẳng ((T+z) − TP @L32 = +1,18).
  - P0b: **KHÔNG ĐẠT.** Hiệu chỉnh lệch nhãn chỉ lấp 56% khoảng hở; còn +2,49 [+1,22; +5,26].
  - P0c: hạng nhỏ nhất đạt ≥ đầy đủ − 1 là r64; r4 đã được khoảng 42.
- **Nguyên nhân lỗi:** fold 0 của V1 chứa đúng và chỉ speaker 0. Bỏ speaker 0 thì fold 0 rỗng.
  - Đã sửa: `cv_probe` và `calibrate` chỉ lặp trên các fold còn dữ liệu.
  - Hai notebook giờ dùng lại được `i1_hs`/`i3_hs` có sẵn trong input (cell 3 in `DÙNG LẠI I1/I3`).
  - Đã kiểm tí hon, không dùng `--quick`.
- **Chạy lại P0:** import lại `notebooks/p0_i1_visec_kaggle.ipynb` (bản mới) vào Kaggle.
  - **Đã kiểm bằng Kaggle API (04/12):**
    - `ojanek/l1-layers-visec-kaggle` là notebook L1, trạng thái COMPLETE. Output có đủ `l1_hs`: 8 thư mục × 2 shard = 16 `DONE`, cộng thêm `l1_inputs` và `l1_results.zip`. **Đây là input đúng.**
    - `ojanek/l1-layers-visec-kaggle-2` là notebook chạy P0 lần 1, trạng thái ERROR, **0 file output**. Nên `i1_hs` của lần đó đã mất và phải dump lại.
  - Cách chạy lại: dùng notebook `-2`, giữ 2 input (dataset `kaggle-upload-l1` + output `l1-layers-visec-kaggle`). Thay code bằng `notebooks/p0_i1_visec_kaggle.ipynb` bản mới (File → Import Notebook).
  - Cell 3 phải in `CHẠY LẠI L1: False | DÙNG LẠI I1: False`. Toàn bộ mất khoảng 40 phút.
  - **Bấm thẳng Save Version được**, không cần chạy tay trước. Cell 1–6 tự dừng nếu sai. Cell 7 (phân tích) có hỏng thì không làm version ERROR: notebook vẫn đóng gói `p0_checks.log` và giữ `i1_hs` ở output. Lý do: Kaggle xoá toàn bộ output của version ERROR. Cuối log phải có `ALL OK`.
  - Có thể push từ máy (cũng là Save Version): đặt notebook với tên `l1-layers-visec-kaggle-2.ipynb` cùng `kernel-metadata.json` (lấy bằng `python -m kaggle kernels pull ojanek/l1-layers-visec-kaggle-2 -p <thư mục> -m`) trong một thư mục, rồi chạy `python -m kaggle kernels push -p <thư mục>`.


**Cho session mới: đọc theo thứ tự** `HANDOFF.md` (file này) → `README.md` → `PIPELINE.md` → `docs/layers/KET_QUA_L1_2026-12-04.md` → `docs/layers/PREREG_P0.md` → `docs/layers/PREREG_I3.md`.

**Đã có:**
- V0–V2 xong: G2 ủng hộ mạnh, G1 không đạt.
- L1 xong: mô hình đọc được mô tả giọng; giọng thêm khoảng 3 điểm trong biểu diễn; thông tin không mất ở cuối; nút thắt ở đầu vào; đầu ra thấp hơn biểu diễn 6 điểm, nghi do lệch nhãn.
- P0 + I1: code và notebook xong, chờ chạy.
- **I3 xong code và notebook, chờ chạy:**
  - `src/layers/p0_checks.py` thêm `--hs_alt`, `--inputs_alt`, `--alt_name`, `--alt_conds`, `--only_alt`. Phần I1 cũ giờ là trường hợp riêng; `--hs_i1`/`--inputs_i1` vẫn dùng được.
  - Ở chế độ I3, script so thêm mốc ngoài LLM: logistic trên 5 đặc trưng mới so với 5 đặc trưng cũ, và ghép thẳng T + đặc trưng mới.
  - Notebook `notebooks/i3_visec_kaggle.ipynb`, đóng bằng `notebooks/make_notebook_i3.py`.
  - Quy tắc khoá trước: `docs/layers/PREREG_I3.md`.
  - Đã kiểm bằng mô hình tí hon (40 câu): chế độ I3 chạy hết, chế độ P0 + I1 cũ cũng chạy hết.
- **Tin nhắn gửi Thực về L1:** `docs/messages/GUI_THUC_L1_2026-12-04.md` (mục A dán thẳng, mục B là file đính kèm).
- **Notebook P0 đã đóng lại** theo code mới. Chỉ 2 cell đổi: builder (có thêm I3, mặc định vẫn `raw`) và `p0_checks.py` (in thêm đầu ra của điều kiện P ở P0b).
  - Bản P0 cũ trong Downloads vẫn chạy được và cho cùng các dòng QUYẾT ĐỊNH. Đã chạy rồi thì không cần chạy lại.

**Việc ngay (Trí):**
1. Commit + push phần I3 của phiên này (lệnh ở cuối file này).
2. Gửi tin nhắn cho Thực, kèm link `github.com/minhtridaoo/FeelingVnmeseInvest` thay cho file đính kèm.
3. **Kaggle tài khoản 1, P0:** `notebooks/p0_i1_visec_kaggle.ipynb` → `p0_results.zip`, cách chạy như cũ.
4. **Kaggle tài khoản 2, I3 (chạy song song được):** `notebooks/i3_visec_kaggle.ipynb` → `i3_results.zip`.
   - Input giống P0. Nếu có output của notebook L1 hoặc P0 (có `l1_hs/`) thì add vào. Không có thì notebook tự dump lại L1, chỉ biến thể adapter, mất khoảng 35 phút.
   - Chạy tay cell 1 → 5 đến `SMOKE OK`. Cell 5 kiểm volume/rate/donor phải giống L1 rồi chạy thử 8 câu. Sau đó Save Version → Save & Run All.
   - Thời gian: khoảng 1,5 giờ nếu có output L1, khoảng 2 giờ nếu không.

**Việc tiếp (Claude, session sau):**
1. Đọc `p0_results.zip` theo `PREREG_P0.md` và `i3_results.zip` theo `PREREG_I3.md`. Ghi `docs/layers/KET_QUA_P0_*.md` và `KET_QUA_I3_*.md`. Chép bảng, hình nhỏ vào `results/P0/`, `results/I3/`.
2. Nếu Trí chưa gửi tin nhắn cho Thực, cập nhật mục "Đang chạy" bằng kết quả P0/I3.
3. **P2 (LoRA ít trên ViSEC):** viết khung **sau khi có P0**, vì P0b quyết định có cần LoRA hay không. Theo bảng "Đọc kết quả gộp" của `PREREG_P0.md`:
   - nếu P0b là "lệch nhãn" thì bắt đầu bằng hiệu chỉnh và đầu đọc tuyến tính, LoRA chỉ thêm khi vượt hai mốc này;
   - khung chung cho mọi cấu hình: 5 fold V1; chọn layer và hạng LoRA (hạng gợi ý từ P0c); ít nhất 2 seed; đo cả phần đóng góp của giọng (TP − TPs sau khi train);
   - khuôn đầu vào lấy cái tốt nhất từ I1/I3.
   - Viết `PREREG_P2.md` trước khi chạy.
4. Chọn hướng P1 tiếp (I2 mô tả mịn hơn?) theo bảng "Đọc kết quả" của `PREREG_I3.md`.

**Còn mở:**
- Hỏi cô: tiếng Việt là trục chính (A) hay nhánh phụ (B).
- Giấy phép ViSEC.
- Đăng ký dữ liệu VLSP SER (có lời chuẩn).
- Đối chứng PSOLA giữ F0 và đối chứng tiếng Anh cho G2.
- Hỏi Thực: có thay E0b bằng phép thử trên ViSEC không; có adapter fold/seed khác không; xin rows R2 IEMOCAP Session 5 (cho P3).

## ▷ TRẠNG THÁI TRƯỚC ĐÓ — 04/12/2026 19:00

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
- **Kiểm local:** dùng `_local_test/` trong repo (gitignore). Thư mục có mô hình 8M tham số, adapter tí hon, input 40 câu (L1 và I3), hidden tí hon, và `peft`/`accelerate` trong `_local_test/pylib`. Lệnh mẫu ở README mục "Chạy". Bản cũ trong `.claude/.../.scratch` không còn.

## Push lên GitHub (Trí tự chạy, trong PowerShell)

Repo đã có commit đầu `ddb8498` trên `origin/main` (Trí push lúc 18:02, 04/12). Các lần sau:

```powershell
cd "D:\MINHTRIHOCCODE\LABB\workspace\lab cô quý\đề tài 3"
git status
git add .
git commit -m "<mô tả ngắn>"
git push
```

- Commit gợi ý cho phần đang chờ (05/12): `git commit -m "P0: sửa P0d (fold 0 = speaker 0), Save Version thẳng, kết quả P0a-c, roadmap"`.

- Xem `git status` trước khi commit: **không** được có `latex/`, `paper/`, `_local_test/`, file `.safetensors` hay `.zip`.
- Thư mục này là repo riêng, nằm bên trong repo git lớn `D:\MINHTRIHOCCODE`. Chạy lệnh git **trong** `đề tài 3\`, đừng chạy ở `D:\MINHTRIHOCCODE`.
