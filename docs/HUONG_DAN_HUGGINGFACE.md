# Hướng dẫn đẩy trọng số (adapter LoRA) và dữ liệu lên Hugging Face

Script: `src/hf/push_hf.py`. Mặc định repo **private**. Luôn chạy `--dry_run` trước.

Ý tưởng: 3 tài khoản Kaggle không cần thấy nhau. Mỗi tài khoản tự đẩy adapter của mình vào **cùng 1 repo HF**, bằng **cùng 1 token**. README trên repo tự gộp các run.

Không đẩy: audio ViSEC (giấy phép chưa rõ; script tự chặn), adapter `*init*` (dẫn xuất từ adapter của Thực; chỉ đẩy khi Thực đồng ý, thêm `--allow_thuc`).

---

## PHẦN A — Làm 1 lần trên Hugging Face

**A1. Tạo tài khoản / đăng nhập** ở https://huggingface.co.

**A2. Tạo token có quyền ghi**
1. Bấm ảnh đại diện (góc phải trên) → **Settings** → **Access Tokens**.
2. **Create new token** → chọn loại **Write** → đặt tên `kaggle-push` → **Create token**.
3. Copy chuỗi `hf_...` và cất vào chỗ an toàn (chỉ hiện 1 lần). **Không dán token vào code, notebook hay git.**

**A3. Chọn tên repo** (script tự tạo, không cần tạo tay):
- Trọng số: `<user_HF>/visec-speechcue-lora`
- Dữ liệu dẫn xuất: `<user_HF>/visec-speechcue-derived`

---

## PHẦN B — Làm ở MỖI tài khoản Kaggle (tk1, tk2, tk3)

**B1. Kiểm notebook train có lưu adapter không**
1. Mở notebook train (ví dụ `train_TPvi`) → tab **Output** của version đã chạy xong (Save Version).
2. Phải thấy `runs/<run>/fold0..fold4/adapter/adapter_model.safetensors`.
3. Không thấy thì version đó không lưu adapter → bỏ qua run đó.

**B2. Thêm token vào Secrets** (mỗi tài khoản 1 lần)
1. Tạo notebook mới: **Create → New Notebook**. Đặt tên `push_hf`.
2. Menu **Add-ons → Secrets → Add Secret**: Label = `HF_TOKEN`, Value = token ở A2 → Save.
3. Tích ô bên cạnh `HF_TOKEN` để **gắn secret vào notebook này**.

**B3. Cài đặt notebook**
- Panel phải → **Session options**: Accelerator = **None** (CPU, không tốn quota GPU); **Internet = On**.

**B4. Gắn output các notebook train làm input**
1. Panel phải → **Input → + Add Input**.
2. Chọn bộ lọc **Your Work** → **Notebooks** → bấm **+** cạnh từng notebook train của tài khoản này.
3. Kiểm đường dẫn, chạy cell:
```
!ls -d /kaggle/input/*/runs/*/
```
Ghi lại các đường dẫn kiểu `/kaggle/input/train-tpvi-visec-kaggle/runs/TPvi_s42/`.

**B5. Đưa script vào notebook**
Trên máy mở `src/hf/push_hf.py`, copy toàn bộ. Trong notebook tạo cell, dòng đầu là `%%writefile push_hf.py`, dán nội dung bên dưới, chạy cell.

**B6. Cài thư viện**
```
!pip -q install -U huggingface_hub
```

**B7. Chạy thử (dry run)**: thay đường dẫn bằng cái ở B4
```
!python push_hf.py adapters --repo <user_HF>/visec-speechcue-lora --runs /kaggle/input/<...>/runs/TPvi_s42 /kaggle/input/<...>/runs/TPvi_s7 --dry_run
```
Kiểm: đúng repo, ghi `private`; mỗi fold có `adapter_config.json`, `adapter_model.safetensors`, `tokenizer/...`; dung lượng khoảng vài chục đến vài trăm MB mỗi run. Dòng `! ... bỏ qua` = fold đó không có adapter.

**B8. Đẩy thật**: chạy lại đúng lệnh B7 nhưng **bỏ `--dry_run`**. Cuối log có `XONG: https://huggingface.co/...`.

**B9. Lặp lại B2–B8 ở tài khoản tiếp theo**, cùng `--repo`, chỉ đổi `--runs`.

---

## PHẦN C — Kiểm trên Hugging Face

1. Mở `https://huggingface.co/<user_HF>/visec-speechcue-lora` → tab **Files**: mỗi run 1 thư mục.
2. Tab **Model card**: bảng "Run | Fold có adapter" phải liệt kê run của **cả 3 tài khoản** (đẩy lần sau gộp lần trước).
3. Repo phải có nhãn **Private**.

---

## PHẦN D — Đẩy dữ liệu dẫn xuất (trên máy, PowerShell)

```powershell
cd "D:\MINHTRIHOCCODE\LABB\workspace\lab cô quý\đề tài 3"
pip install -U huggingface_hub
hf auth login          # dán token, trả lời n khi hỏi git credential
python src/hf/push_hf.py data --repo <user_HF>/visec-speechcue-derived --files results/visec_v0_v2/asr_orig.jsonl results/visec_v0_v2/v1_folds.csv --dry_run
```
Kiểm danh sách rồi chạy lại **không có** `--dry_run`. Muốn thêm `prosody.csv`: giải nén một zip kết quả (ví dụ `results/results full/p2_TPvi_s42_results.zip`), thêm đường dẫn file vào sau `--files`.

---

## Gặp lỗi

| Lỗi | Cách xử lý |
|---|---|
| `401` / `Invalid token` | Secret chưa tích gắn vào notebook (B2.3), hoặc token loại Read → tạo token Write |
| `403` khi tạo repo | Token không có quyền ghi vào namespace đó; kiểm `<user_HF>` đúng tên tài khoản |
| `DỪNG: không thấy fold*` | Đường dẫn `--runs` sai; chạy lại lệnh `ls` ở B4 |
| `DỪNG: ... adapter của Thực` | Run `*init*`; hỏi Thực trước, đồng ý thì thêm `--allow_thuc` |
| Không kết nối được | Bật Internet (B3); tài khoản Kaggle phải xác minh số điện thoại |
| Đẩy nhầm public | Repo → Settings → Change visibility → Private |
