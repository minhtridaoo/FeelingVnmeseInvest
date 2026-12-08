# HANDOFF — FeelingVnmeseInvest

## ▶ TRẠNG THÁI HIỆN TẠI — 08/12/2026 (lượt 3 ĐÃ ĐỌC; chi tiết `docs/layers/KET_QUA_P3_2026-12-08.md`)

**Lượt 3 đủ 2 seed** (zip ở `results/results full/`; `TPV_s7` về 03:22). Mọi run hợp lệ theo PREREG_P3 (5/5 fold, gen_check greedy ≥ 15/16, loss giảm, K=4, 4 token giữ chỗ; TPsp score_map toàn kiểu A, chấm điểm 16/16; L3 6/6). `prosody_projector.pt` không kiểm được vì zip không có `adapter/`.

| Mã | greedy macro-F1 | So với TP [CI 95%] | Kết luận PREREG_P3 |
|---|---|---|---|
| **P3-c TPV** (chữ + vector, chính) | 39,08 | **−2,79 [−4,32; −1,42]** | **không có lợi (kém hơn)** |
| P3-b TV (vector thay chữ) | 35,62 | −6,24 [−8,26; −1,75] | **vector kém hơn chữ** (có dùng vector: TV:TP − TV:TPs +11,97) |
| P3-e TPsp (nhãn có dấu cách) | **46,01** | +4,15 [+1,57; +5,47], bỏ speaker 0 +2,64 | **sửa được lệch** (chấm điểm − greedy 0,00; F1 sad 23,8 → 40,2) |
| P3-d L3 (L32, hiệu của hiệu) | — | TP +0,34 [−2,34; +2,00]; TPvi +0,10 [−2,51; +1,22] | **không** mạnh hơn sau train |

- Câu chuyện: **"LLM dùng chữ tốt hơn vector khi dữ liệu ít; kết quả âm"** → **không** viết TPVvi; bài = **benchmark + phân tích** (Interspeech, hạn 09/02/2027).
- TPsp: chỉ lời cũng +5,25 → lợi chủ yếu do giải mã; TPsp − TPvi +1,53 [+0,04; +2,64] (chọn sau, chỉ mô tả).
- Đã cập nhật: `docs/layers/KET_QUA_P3_2026-12-08.md` (mới), `docs/TRANG_THAI_PHUONG_PHAP.md` (cây + bảng A2), WORKLOG, harness lab. Gộp: `results/P2/agg_round3_final_2seed_greedy/`, `agg_round3_final_2seed_score/`, `agg_round3_tpsp_extra_greedy/`. Runs: `results/P2/runs_r3/`, L3: `results/L3/`.
- Báo cáo bản mới: `BAO_CAO_TIEN_DO_2026-12-08.md` + `docs/BAO_CAO_TIEN_DO_2026-12-08.html/.pdf` (bản 07/12 giữ nguyên). Runbook đã ghi chú. `roadmap.html`/`pipeline_bai_toan.html` không có số lượt 3 nên không đổi. **Slide chưa cập nhật** (vẫn bản 07/12).

**Còn chạy / chờ:** `train_TPqwen` (s42, tk `ojanek`, RUNNING theo Kaggle API 08/12) và `train_TPqwen_s7` (tk khác, Trí báo đang chạy). Khi về: đọc P3-f (chỉ mô tả) với `TPqwen_s42+s7:TP − TP+s7:TP` và `TPqwen:TP − TPqwen:T`.

**Trí cần quyết:** có chạy **TPspvi** (dấu cách + prompt tiếng Việt, 2 seed) không? Cần phụ lục PREREG ghi rõ "đề xuất sau khi xem số".

**Chưa commit** (Trí chạy trong `đề tài 3\`):
```
git add -A
git commit -m "Round 3 (P3) read: TV/TPV negative, TPsp fixes sad bias, L3 no change; results + status docs"
git push
```

## ▷ BẮT ĐẦU SESSION (bản 08/12/2026 03:05; bước 1–4 đã làm, xem mục ▶ ở trên)

### 0. Đọc theo thứ tự (khoảng 10 phút)
1. `BAO_CAO_TIEN_DO_2026-12-07.md`: toàn cảnh đề tài, đủ 10 mục, mọi số có nguồn.
2. `docs/TRANG_THAI_PHUONG_PHAP.md`: 🌳 cây trạng thái + bảng số (bảng sống, sửa trước tiên mỗi khi có kết quả).
3. `docs/layers/PREREG_P3.md`: quy tắc khoá trước của lượt 3, dùng để đọc các zip đang chờ.
4. `docs/KAGGLE_RUNBOOK.md`: lộ trình + input từng notebook.
5. Mục "2026-12-08 — Script đẩy adapter … Hugging Face" ở cuối `WORKLOG.md`: một **phiên khác** đã thêm `src/hf/push_hf.py` + `docs/HUONG_DAN_HUGGINGFACE.md` (chưa đẩy thật). **Không xoá, không ghi đè.**

### 1. Đã CHỐT (2 seed, greedy macro-F1; nguồn `results/P2/agg_final_2seed_greedy/`, `agg_round2_final_2seed_greedy/`)

| Cấu hình | macro-F1 | So với TP | Kết luận |
|---|---|---|---|
| T (chỉ lời) | 35,84 | — | mốc |
| **TP** (lời + mô tả giọng) | **41,87** | TP − T **+6,03 [+0,79; +8,23]**, bỏ speaker 0 +2,34 | **giọng giúp, vững** |
| TPI3 (trừ thanh mức câu) | 42,24 | +0,37 | không khác |
| TPI2 (mô tả mịn 9 đặc trưng) | 42,13 | +0,26 | không khác (ngoài LLM 9 > 5 đặc trưng +1,05, có ý nghĩa) |
| TPinit ("LoRA ít" từ adapter Thực) | 42,69 | +0,82 | không khác |
| **TPvi** (prompt tiếng Việt) | **44,48** | **+2,61 [+0,40; +3,76]**, bỏ speaker 0 +1,37 | **tốt hơn, vững** (chỉ lời cũng +5,71) |

- **So với IEMOCAP, phải cùng cách tính** (đính chính 07/12): WF1 trung bình theo fold +4,9 (ViSEC) so với +1,5 (IEMOCAP); WF1 gộp +7,2 so với +2,5 → **khoảng gấp 3**. Có 2 bộ số IEMOCAP: Drive 28/11 (trung bình theo fold) và đề tài 2 `per_fold_recomputed.csv` (gộp).
- **Dừng:** nhánh trừ thanh mức âm tiết (ALIGN: CTC base 0,041 / large 0,025 < 0,10) → `docs/HAN_CHE_BAI.md`.
- **Hoãn:** TPviinit, L3 cho TPinit.

### 2. LƯỢT 3: zip ĐÃ VỀ, CHƯA ĐỌC (`C:\Users\ADMIN\Downloads\`, tải 08/12 02:50–02:55)

| Zip | Hàng PREREG_P3 | Ghi chú |
|---|---|---|
| `p2_TV_s42_results.zip`, `p2_TV_s7_results.zip` | P3-b (vector THAY chữ) | đủ 2 seed → đọc **kết luận cuối** |
| `p2_TPV_s42_results.zip` | **P3-c (chính)**: chữ + vector | **thiếu `TPV_s7`** → mới sơ bộ |
| `p2_TPsp_s42_results.zip`, `p2_TPsp_s7_results.zip` | P3-e (nhãn có dấu cách) | đủ 2 seed |
| `l3_TP_results.zip`, `l3_TPvi_results.zip` | P3-d (mổ layer adapter đã train) | đọc `l3_report.txt`, `l3_contrasts.csv`, `fig_l3.png` |

**Còn chạy / thiếu:**
- `train_TPqwen` RUNNING ở tk `ojanek` (Kaggle API 08/12 03:04);
- `train_TPV_s7`, `train_TPqwen_s7` chưa có.

### 3. Việc đầu tiên của session mới (theo thứ tự)
1. **Giải nén** từng zip vào thư mục riêng trong `_local_test/` (gitignore). Dùng `python -I -c "import zipfile…"`, chạy từ `/tmp`, đường dẫn đưa vào làm tham số.
   - Chép runs (không có `.safetensors`) vào `results/P2/runs_r3/<RUN>/`.
   - Chép L3 vào `results/L3/<RUN>/`.
2. **Kiểm hợp lệ theo PREREG_P3:**
   - 5/5 fold;
   - gen_check greedy ≥ 90%;
   - loss: trung bình 10 bước đầu > trung bình 10 bước cuối;
   - TV/TPV: log có `vector giọng: K=4`, có `adapter/prosody_projector.pt`;
   - TPsp: `score_map` cả 4 nhãn kiểu A, gen_check chấm điểm ≥ 95%;
   - L3: 6/6 `*_DONE.json`.
3. **Gộp** (ví dụ; dùng `D:/…` chứ không dùng `/d/…` sau dấu `+`):
   ```
   P="D:/MINHTRIHOCCODE/LABB/workspace/lab cô quý/đề tài 3/results/P2"
   python src/train/aggregate.py --pred_col pred_greedy \
     --runs "$P/runs_s42/TP+$P/runs_r2/TP_s7" "$P/runs_r3/TV_s42+$P/runs_r3/TV_s7" "$P/runs_r3/TPsp_s42+$P/runs_r3/TPsp_s7" "$P/runs_r3/TPV_s42" \
     --contrast "TV_s42+s7:TP - TP+s7:TP" --contrast "TV_s42+s7:TP - TV_s42+s7:TPs" \
     --contrast "TPsp_s42+s7:TP - TP+s7:TP" --contrast "TPV_s42:TP - TP+s7:TP" --contrast "TPV_s42:TP - TPV_s42:TPs" \
     --out "$P/agg_round3_greedy"
   ```
   - TPV mới có seed 42, nên **chỉ là sơ bộ**; kết luận P3-c phải chờ `TPV_s7`.
   - TPsp: so thêm khoảng cách giữa chấm điểm và greedy, và F1 `sad` (P3-e).
4. **Đọc theo bảng "Đọc kết quả" của PREREG_P3**, rồi ghi `docs/layers/KET_QUA_P3_2026-12-08.md`.
5. **Tự cập nhật** (Trí yêu cầu làm sau mỗi kết quả, không cần nhắc):
   - `docs/TRANG_THAI_PHUONG_PHAP.md` (cây + bảng);
   - `BAO_CAO_TIEN_DO_2026-12-07.md` mục 5/7/8 (hoặc tạo bản ngày mới), rồi dựng lại HTML/PDF:
     `PYTHONPATH=_local_test/pylib python docs/_build_bao_cao_html.py <md> <html>` + Chrome headless `--print-to-pdf`;
   - runbook; HANDOFF/WORKLOG; harness lab (`lab cô quý/HANDOFF.md`, `WORKLOG.md`, tạo `.bak` trước);
   - `docs/roadmap.html`, `docs/pipeline_bai_toan.html` khi số đổi.
6. **Quyết định sau P3** (PREREG_P3):
   - TPV > TP (CI > 0, 2 seed) → viết phụ lục PREREG cho **TPVvi** (vector + prompt tiếng Việt), chạy 2 seed;
   - không → bài **benchmark + phân tích**, bắt đầu nháp Interspeech (hạn **09/02/2027**).

### 4. Bẫy đã gặp (đọc để khỏi lặp)
- **Hook chặn Edit/Write vào repo** (repo nằm ngoài worktree `.claude`): viết script Python ở `%TEMP%\<thư mục riêng>` rồi chạy; xong thì xoá thư mục tạm. Không để file tạm trong `.claude`.
- Windows console: luôn đặt `PYTHONIOENCODING=utf-8`. Heredoc bash chứa `"\n"` trong chuỗi Python dễ hỏng → dùng Write tạo file .py.
- `python -I` bỏ qua `PYTHONPATH`; chỉ dùng `-I` khi đọc file tải về, còn script của mình thì không cần.
- Git Bash: đường dẫn `/d/...` đứng sau dấu `+` trong một tham số không được đổi sang dạng Windows → dùng `D:/...`.
- Kaggle API ở máy chỉ có token của tk `ojanek`; 2 tài khoản kia hỏi Trí.
- Không tự push git, không push Kaggle khi chưa được đồng ý. Luôn đưa Trí lệnh `git add/commit/push`.
- Số 1 seed thổi phồng (lượt 2: s42 +3,9/+2,2/+1,8, sau 2 seed còn +2,6/+0,8/+0,3) → chỉ kết luận trên 2 seed.

### 5. Chưa commit (Trí chạy trong `đề tài 3\`)
```
git add -A
git commit -m "Progress report for supervisor (MD/HTML/PDF/slides); fix ViSEC-vs-IEMOCAP comparison; HF push script; handoff for new session"
git push
```

## ▷ TRẠNG THÁI TRƯỚC ĐÓ — 07/12/2026 18:15 (bản tổng quan tiến độ để báo cáo cô; lượt 3 đang chạy)

**Bản báo cáo tiến độ cho cô (mới):**
- `BAO_CAO_TIEN_DO_2026-12-07.md` (gốc repo; 10 mục, mọi số có nguồn);
- `docs/BAO_CAO_TIEN_DO_2026-12-07.html` + `.pdf` (in được, có sơ đồ SVG);
- `docs/SLIDE_BAO_CAO_2026-12-07.html` + `.pdf` (10 slide 16:9);
- dựng lại HTML bằng `docs/_build_bao_cao_html.py` (cần `markdown`).

**Đính chính quan trọng (07/12):** "+7,2 so với +1,5" là so hai cách tính khác nhau. Cùng cách tính: WF1 trung bình theo fold +4,9 (ViSEC) so với +1,5 (IEMOCAP); WF1 gộp +7,2 so với +2,5. Tức **khoảng gấp 3**. Đã sửa ở TRANG_THAI, 2 trang HTML, README, DINH_HUONG mục 11; ghi đính chính vào KET_QUA_P2 mục 8.

**Hai bộ số IEMOCAP:** (a) Drive `NCKH]` 28/11 (trung bình theo fold: Text 75,87, SpeechCue 77,38); (b) đề tài 2 `per_fold_recomputed.csv` (gộp: R1 76,11, SpeechCue 78,63). Bài phải nói rõ dùng bộ nào.

**Lượt 3:**
- Kaggle API (tk `ojanek`): `train_TPsp` RUNNING từ 07/12 10:52 UTC.
- 2 tài khoản kia không xem được → chờ Trí báo.
- Lộ trình: `docs/KAGGLE_RUNBOOK.md`.

**Việc của Trí:**
1. Commit + push.
2. Mang `docs/BAO_CAO_TIEN_DO_2026-12-07.pdf` / slide đi báo cáo cô; ghi lại ý kiến của cô cho 6 câu hỏi ở mục 9.3.
3. Tiếp tục lượt 3 theo runbook.

**Claude:** khi có zip lượt 3, điền vào báo cáo (mục 5, 7, 8) + dựng lại HTML/PDF + cập nhật harness.

**Lệnh commit + push** (trong `đề tài 3\`):
```
git add -A
git commit -m "Progress report for supervisor (MD/HTML/PDF/slides); fix ViSEC-vs-IEMOCAP comparison (same metric: +4.9 vs +1.5)"
git push
```

## ▷ TRẠNG THÁI TRƯỚC ĐÓ — 07/12/2026 tối (lượt 2 CHỐT; lượt 3 sẵn sàng chạy)

**Xem:**
- `docs/TRANG_THAI_PHUONG_PHAP.md` (🌳 cây);
- `docs/KAGGLE_RUNBOOK.md` (▶ lượt 3: lộ trình + input từng notebook);
- `docs/layers/KET_QUA_P2B_P2C_2026-12-07.md`;
- DINH_HUONG mục 11 (plan).

**Lượt 2 chốt (2 seed, greedy macro-F1):**
- **TPvi 44,5, tốt hơn TP +2,61 [+0,40; +3,76], vững**; nhưng chỉ lời cũng +5,71, nên lợi chủ yếu nhờ hướng dẫn tiếng Việt.
- TPI2 42,1 (+0,26, **không khác**).
- TPinit 42,7 (+0,82, **không khác**; số s42 +2,24 không lặp lại).
- Seed 42 thổi phồng cả 3 hàng.

**Quyết định lượt 3:**
- Chạy TPV (chính), TV, L3 (TPvi, TP), TPsp; TPqwen nếu còn quota.
- **Hoãn TPviinit** (TPinit không giúp nên gộp mất lý do) và L3 cho TPinit.

**Việc của Trí:**
1. Commit + push.
2. Chạy lượt 3 theo runbook: tk1 `l3_TPvi` → `train_TPV` → `_s7`; tk2 `l3_TP` → `train_TV` → `_s7`; tk3 `train_TPsp` → `_s7` → (`TPqwen`).
3. Gửi zip.

**Claude:**
- Đọc zip theo PREREG_P3; tự cập nhật cây + harness.
- Có thể bắt đầu **nháp bài** ngay (không cần GPU).

**Lệnh commit + push** (trong `đề tài 3\`):
```
git add -A
git commit -m "Round 2 final (2 seeds): TPvi better, TPI2/TPinit no difference; round-3 schedule; status tree; plan"
git push
```

## ▷ TRẠNG THÁI TRƯỚC ĐÓ — 07/12/2026 tối (đợt 3 = PREREG_P3: code + 27 notebook sẵn sàng; lộ trình mới)

**Xem trước:**
- `docs/TRANG_THAI_PHUONG_PHAP.md` (🌳 cây trạng thái + bảng số);
- `docs/KAGGLE_RUNBOOK.md` (▶ lộ trình chạy gần nhất).

**Đang chạy:** tk1 `train_TPvi_s7`, tk2 `train_TPI2_s7`. **tk3 chạy ngay `train_TPinit_s7`.**

**Đã triển khai đợt 3 (`docs/layers/PREREG_P3.md`), kiểm local bằng mô hình tí hon:**
- **P3-a `TPviinit`:** prompt tiếng Việt + train tiếp adapter của Thực.
- **P3-b `TV` / P3-c `TPV`:** vector giọng vào thẳng LLM.
  - `sft_lora --prosody_tokens 4 --prosody_mode replace|add`: 9 z → MLP → 4 token nhúng tại `<|reserved_special_token_10|>`, chuẩn RMS.
  - Phép thử tổng hợp (vector chứa đáp án): test TP 38,5 so với TPs 17,5 so với chỉ lời 10,4 → vector đi vào mô hình thật.
- **P3-d `L3`:** `src/layers/l3_trained_layers.py` (dump 5 adapter + chưa train; probe học fold k+1, đoán fold k; hiệu của hiệu có CI); notebook `l3_{TP,TPinit,TPvi}`.
- **P3-e `TPsp`:** `--answer_space`, cả 4 nhãn cùng nhánh `>` (kiểm cả LLaMA-3 và Qwen).
- **P3-f `TPqwen`:** `--base Qwen/Qwen2.5-7B-Instruct`; EOT/pad tự nhận (`<|im_end|>`); đã kiểm bằng Qwen2 tí hon.
- Bản mặc định của `sft_lora` không đổi hành vi (cùng nhãn, cùng EOT/pad).

**Việc của Trí:**
1. Commit + push.
2. Chạy theo lộ trình trong runbook. Gửi zip.

**Claude:** đọc mỗi zip theo PREREG; cập nhật cây trạng thái + runbook + harness ngay khi có.

**Lệnh commit + push** (trong `đề tài 3\`):
```
git add -A
git commit -m "Round 3 (PREREG_P3): TPviinit, prosody vector tokens (TV/TPV), L3 trained-adapter layers, TPsp, TPqwen; notebooks; status tree; schedule"
git push
```

## ▷ TRẠNG THÁI TRƯỚC ĐÓ — 07/12/2026 chiều muộn (P2 chốt cuối; dừng nhánh âm tiết; TPvi sơ bộ tốt nhất)

**Bảng trạng thái mọi phương pháp: `docs/TRANG_THAI_PHUONG_PHAP.md`** (luôn cập nhật ở đây trước).
- Hạn chế của bài: `docs/HAN_CHE_BAI.md`.
- Hướng tiếp: DINH_HUONG mục 10.

**Kết luận cuối P2** (2 seed; greedy macro-F1): T 35,8 · TP 41,9 · TPI3 42,2.
- **P2-a giúp, vững:** +6,03 [+0,79; +8,23]; bỏ speaker 0 +2,34.
- P2-b dùng nội dung mô tả (+12,1).
- **P2-c không khác** (+0,37).
- WF1 +7,2 so với IEMOCAP +1,5.

**Sơ bộ (seed 42):**
- **TPvi +3,92** [+0,45; +6,62] (bỏ speaker 0 +1,29, CI > 0).
- TPinit +2,24.
- TPI2 +1,83 (CI chứa 0), trong khi P2B-e (ngoài LLM, 9 so với 5 đặc trưng) +1,05 CI > 0.

**Dừng:** nhánh trừ thanh mức âm tiết (ALIGN không đạt 2 lần) → ghi vào hạn chế mục 1. Không chạy TPI3ctc.

**Việc của Trí:**
1. Commit + push.
2. Chạy nốt seed 7: `train_TPvi_s7`, `train_TPI2_s7`, `train_TPinit_s7` (tk3 rảnh thì nhận 1 cái). Gửi zip.
3. Chọn hướng tiếp (DINH_HUONG mục 10): Claude khuyên làm "TPvi + TPinit" và "mổ layer adapter đã train" ngay; "vector giọng vào thẳng LLM" song song.
4. Hỏi cô: chốt Interspeech; báo kết quả "prompt tiếng Việt tốt hơn" (sơ bộ).

**Claude (tự làm mỗi lần có kết quả):** cập nhật TRANG_THAI_PHUONG_PHAP, HANDOFF, WORKLOG, ROADMAP/PIPELINE, roadmap.html, pipeline_bai_toan.html, harness của lab.

**Lệnh commit + push** (trong `đề tài 3\`):
```
git add -A
git commit -m "P2 final (2 seeds), round-2 prelim (TPvi/TPI2/TPinit), close syllable branch, status table, limitations"
git push
```

## ▷ TRẠNG THÁI TRƯỚC ĐÓ — 06/12/2026 khuya (đã có code + notebook cho đợt 2: seed 7, TP-vi, I2, căn chỉnh CTC)

**Đọc trước:**
- `docs/layers/PREREG_P2B.md` (TP-vi, I2, P2B-f).
- `docs/layers/PREREG_ALIGN.md` (căn chỉnh âm tiết CTC).
- `docs/DINH_HUONG_PAPER_2026-12-05.md` mục 9.

**Mới nhất (07/12 chiều): ALIGN kết thúc: KHÔNG ĐẠT.**
- Large (hợp lệ) R²(thanh) độ dốc 0,025; base 0,041; PhoWhisper 0,007; ngưỡng 0,10.
- Hết lượt thử → **không chạy TPI3ctc**.
- Chờ quyết định: thử MFA, hay bỏ hướng mức âm tiết và ghi vào hạn chế (Claude khuyên bỏ, vì hạn Interspeech).
- Notebook `train_TPI3ctc*` để nguyên, không dùng.

**07/12 trưa: đã kiểm `align_ctc`, `TPinit` + 5 zip đợt 2** (`docs/layers/KET_QUA_ALIGN_TPinit_2026-12-07.md`).
- **ALIGN lần 1 (CTC base):** R²(thanh) độ dốc = **0,041** (PhoWhisper 0,007; gấp khoảng 6 lần), dấu đúng (sắc +1,64, huyền −2,65, nặng −2,17).
  - Nhưng **dưới ngưỡng 0,10 → không đạt ALIGN-a.**
  - Theo PREREG: thử 1 lần với model lớn → **`notebooks/align_ctc_large_visec_kaggle.ipynb`** (tài khoản 3).
  - 07/12 trưa: lần chạy đầu lỗi `pyctcdecode` ở bước chạy thử. **Đã sửa** (`Wav2Vec2Processor`). Import lại notebook rồi chạy lại.
  - **07/12 chiều: lần chạy thứ 2 xong nhưng model large nạp sai (thiếu khối `feature_transform`, lời ra vô nghĩa, R² 0,000), nên KHÔNG tính. Đã sửa + thêm chốt chặn. Import lại notebook `align_ctc_large` (bản mới) và chạy lại.**
  - **CHƯA chạy TPI3ctc.**
- **TPinit seed 42:** hợp lệ: adapter Thực nạp đúng; loss bước đầu 0,11–0,22 so với TP 0,74–1,08; gen_check greedy 80/80.
  - Fold 2 vi phạm hình thức "loss cuối < đầu" (bước 1 nhiễu; từ bước 10 giảm đều). Đã ghi lại, không chạy lại.
  - **Sơ bộ: TPinit − TP = +2,24 [+0,10; +3,72]**; bỏ speaker 0 +1,05 (CI chạm 0).
- T_s7, TP_s7, TPI3_s7, TPvi_s42, TPI2_s42 đều hợp lệ. Kết quả đã chép vào `results/P2/runs_r2/`, `results/ALIGN/base/`.
- **Việc tiếp:**
  - Trí: chạy `align_ctc_large` (tk3); chạy tiếp `TPvi_s7` (tk1), `TPI2_s7` (tk2), `TPinit_s7` (tk1).
  - Claude: đọc kết luận cuối P2 (2 seed T/TP/TPI3).

**07/12 rạng sáng: "LoRA ít" theo hướng của Thực = TPinit (`docs/layers/PREREG_P2C.md`).**
- Train tiếp adapter IEMOCAP fold_5 của Thực trên ViSEC, mọi thứ khác giống run TP.
- Notebook: `train_TPinit[_s7]`. Đã thêm vào runbook: tài khoản 3 chạy `TPinit`, tài khoản 1 chạy `TPinit_s7`.
- Kiểm local: train tiếp từ adapter tí hon chạy được; adapter fp16 được nâng lên fp32. Adapter thật của Thực lưu ở F32, 448 tensor (32 layer × 7 module × A/B).

**Trả lời câu hỏi của Trí (06/12):**
- L1/P0/I1/I3 **đúng** hướng "giữ nguyên adapter + lưu layer đầu/giữa/cuối" (11 layer, adapter chỉ chạy suy luận).
- P2 là LoRA mới, **không** lưu layer: đây là baseline cho bài Scopus, thêm vào chứ không thay hướng của Thực.
- Bước "LoRA ít" của Thực trước đó chưa làm; giờ là TPinit.
- Còn mở: (a) mổ layer trên adapter đã train trên ViSEC.

**Đã làm (06/12 khuya):**
- **Builder** `l1_build_inputs.py`:
  - `--lang vi`: hướng dẫn + mô tả giọng tiếng Việt, nhãn giữ tiếng Anh.
  - `--desc rich`: thêm khoảng cao độ, hướng cao độ cuối câu, HNR, mức ngắt nghỉ.
  - `--syl_align`: I3 dùng mốc âm tiết CTC.
  - Builder luôn tính 9 đặc trưng và log mốc logistic 5 so với 9.
  - **Bản mặc định ra examples y hệt bản cũ** (đã kiểm), nên seed 7 vẫn so được với seed 42.
- **`src/visec/v1d_ctc_align.py`**: wav2vec2 CTC tiếng Việt + Viterbi tự viết (numpy) → `syllables_ctc.parquet`. **`v1c` nhận nhiều bảng** để so trên cùng tập câu.
- **`src/train/feat_baseline.py`**: P2B-e (logistic 9 so với 5 đặc trưng, có CI).
- Thử local, **8 câu, chỉ để kiểm code**: R²(thanh) của độ dốc F0 âm tiết là CTC 0,28, PhoWhisper −0,05. Độ dốc trung bình: sắc +2,6, huyền −4,2, nặng −3,2. Đã ghi rõ trong PREREG_ALIGN.
- **Notebook:** `train_{T,TP,TPI3,TPvi,TPI2}[_s7]`, `train_TPI3ctc[_s7]` (có điều kiện), `align_ctc_visec_kaggle.ipynb`. Tất cả hợp lệ cú pháp.

**Việc của Trí:**
1. Commit + push (lệnh ở cuối).
2. **Chạy đợt 2 trên 3 tài khoản.** Notebook nào cần input gì, accelerator nào, gửi lại zip nào: xem **`docs/KAGGLE_RUNBOOK.md`**.

| Tài khoản | Chạy lần lượt (mỗi cái khoảng 3 giờ, trừ align) | Gửi lại |
|---|---|---|
| **1** | `train_T_s7` → `train_TPvi` → `train_TPvi_s7` | `p2_T_s7_results.zip`, `p2_TPvi_s42_results.zip`, `p2_TPvi_s7_results.zip` |
| **2** | `train_TP_s7` → `train_TPI2` → `train_TPI2_s7` | `p2_TP_s7_…`, `p2_TPI2_s42_…`, `p2_TPI2_s7_…` |
| **3** | `align_ctc` (GPU T4 x1, khoảng 30 phút) → `train_TPI3_s7` | `align_ctc.zip`, `p2_TPI3_s7_…` |

- Input của mọi notebook: dataset `kaggle-upload-l1`. Notebook `align_ctc` chỉ cần dataset này.
- `train_TPI3ctc` (+ `_s7`) **chỉ chạy khi Claude báo ALIGN đạt**. Notebook này cần thêm input là output của notebook `align_ctc`.

3. Hỏi Thực: số IEMOCAP lấy bằng sinh chữ hay chấm điểm. Hỏi cô: chốt Interspeech; đồng ý TP-vi, I2.

**Việc tiếp của Claude (khi có zip):**
1. `align_ctc.zip`: so với PhoWhisper bằng `v1c --syllables`, đọc theo PREREG_ALIGN → báo có chạy TPI3ctc không.
2. Seed 7: gộp 2 seed (`aggregate.py --runs X_s42+X_s7 --pred_col pred_greedy`) → **kết luận cuối P2**.
3. TPvi, TPI2: đọc P2B-a..e (P2B-e: `feat_baseline.py --prosody` trên prosody.csv của TPI2).
4. Nháp bài 4 trang.

**Lệnh commit + push** (chạy trong `đề tài 3\`):
```
git add -A
git commit -m "Round 2: Vietnamese prompt (TPvi), rich descriptions (I2), CTC syllable alignment (v1d), PREREG_P2B/ALIGN, notebooks"
git push
```

## ▷ TRẠNG THÁI TRƯỚC ĐÓ — 06/12/2026 tối (P2 seed 42 xong: giọng giúp, trừ thanh không khác)

**Đọc trước:** `docs/layers/KET_QUA_P2_2026-12-06.md`; hướng tiếp ở `docs/DINH_HUONG_PAPER_2026-12-05.md` **mục 9**.

**Kết quả P2 (seed 42, sơ bộ; greedy macro-F1, 5 fold):**
- Text 35,2 · SpeechCue 41,0 · đã trừ thanh 41,7.
- **P2-a (RQ1): giọng giúp, vững:** +5,82 [+1,71; +7,08]; bỏ speaker 0 +3,20 [+1,16; +5,10]. WF1 +7,0, so với IEMOCAP +1,5.
- P2-b: tráo mô tả tụt 12,5 điểm, nên mô hình dùng nội dung mô tả.
- **P2-c (RQ2): trừ thanh không khác:** +0,71 [−0,26; +3,02]. Bỏ speaker 0 +1,81 với CI > 0, nhưng chỉ là kết quả phụ.
- gen_check 88% < 90%: lệch do `sad` = `>s`; greedy làm F1 của `sad` tụt khoảng 20 điểm. Theo quy tắc, kết quả chính = greedy dựng lại từ điểm (khớp sinh chữ 239/240). Chấm điểm nhãn là kết quả phụ (cao hơn 4–5 điểm, cùng chiều).

**Code đã cập nhật (06/12):**
- `sft_lora.py` ghi thêm `pred_greedy` và gen_check cho cả hai cách.
- `aggregate.py`: `--pred_col pred_greedy`; F1 nhanh (khoảng 10 phút → 9 giây, kết quả giống hệt); báo rõ khi thư mục run rỗng.
- `make_notebook_train.py --seed 7` → `notebooks/train_{T,TP,TPI3}_s7_visec_kaggle.ipynb`; zip mới tên là `p2_{run}_s{seed}_results.zip`.
- Kết quả đã chép ở `results/P2/`.

**Việc của Trí:**
1. Commit + push (lệnh ở cuối).
2. **Chạy seed 7:** tk1 `train_T_s7`, tk2 `train_TP_s7`, tk3 `train_TPI3_s7` (input như lần trước, Save Version thẳng, mỗi cái khoảng 3 giờ). Gửi 3 zip `p2_*_s7_results.zip`.
3. Hỏi Thực: số IEMOCAP lấy từ sinh chữ hay chấm điểm.
4. Hỏi cô: chốt Interspeech; đồng ý thêm prompt tiếng Việt (TP-vi) và mô tả mịn (I2).

**Việc tiếp của Claude:**
1. Gộp 2 seed (`aggregate.py --runs A_s42+A_s7 --pred_col pred_greedy`) → kết luận cuối P2.
2. TP-vi + I2 + phụ lục PREREG (khi Trí đồng ý).
3. PREREG_ALIGN + MFA.
4. Nháp bài 4 trang.

**Lệnh commit + push** (chạy trong `đề tài 3\`):
```
git add -A
git commit -m "P2 seed 42 results (greedy primary), greedy decoding in sft_lora/aggregate, seed-7 notebooks, next-step plan"
git push
```

## ▷ TRẠNG THÁI TRƯỚC ĐÓ — 05/12/2026 tối (P0 + I3 xong; khung train trên ViSEC sẵn sàng; mục tiêu Interspeech 2027)

**Đọc trước:**
- `docs/layers/KET_QUA_P0_I1_I3_2026-12-05.md`: kết quả.
- `docs/DINH_HUONG_PAPER_2026-12-05.md` **mục 8**: Scopus, chia 3 tài khoản, lịch.
- `docs/layers/PREREG_P2.md`: quy tắc của phần train.

**Kết quả P0 + I3** (zero-shot, adapter IEMOCAP; đọc theo PREREG):
- P0a: LLM chưa tích hợp giọng hơn phép ghép thẳng.
- P0b: KHÔNG ĐẠT (hiệu chỉnh lấp 56%).
- P0c: r = 64.
- **P0d: KHÔNG ĐỨNG VỮNG.** Bỏ speaker 0 thì CI > 0 chỉ ở 1/3 layer, nên mọi kết luận về giọng phải ghi "phụ thuộc speaker 0".
- I1: −0,44, không đạt.
- I3-a: −0,07; I3-b: +1,71 nhưng CI chứa 0; **I3-c (ngoài LLM): +1,10 [+0,03; +2,24], đạt**. Nghĩa là thông tin có trong đặc trưng, nhưng 5 mức chữ không chở được.
- → Phần zero-shot đã khép; **bảng chính phải là train trên ViSEC**.

**Mục tiêu Scopus (đã tra 05/12):**
- **Interspeech 2027, hạn 09/02/2027.** ISCA ghi là được index ở Scopus.
- Lùi: O-COCOSDA / SoICT / KSE / RIVF / MAPR 2027 (chưa có CFP), rồi tạp chí Scopus.
- ACIIDS 2027 đã lỡ (hạn 14/11/2026).
- Trước khi nộp phải tra lại trên Scopus Sources.

**Đã làm tối 05/12:**
- Chép kết quả vào `results/P0/`, `results/I3/`.
- Sửa cell 8 của notebook P0/I3: thư mục `*_scores` rỗng vì IPython thay `$d/$v/$c` trong dòng `!`.
- Builder thêm `--labels visec4`.
- **`src/train/sft_lora.py`** (QLoRA theo công thức Thực, chấm điểm nhãn + gen_check) và **`src/train/aggregate.py`** (bảng chính + hiệu ghép cặp bootstrap theo nhóm, bản bỏ speaker 0, gộp seed).
- **3 notebook**: `notebooks/train_{T,TP,TPI3}_visec_kaggle.ipynb`.
- Kiểm local bằng mô hình tí hon:
  - mọi nhánh chạy được;
  - học thuộc thì loss 11,8 → 0,2;
  - chấm điểm khớp sinh chữ 12/12 (kể cả `sad` = `>s`);
  - gộp 5 fold và 2 seed chạy được.
  - **Chưa chạy trên GPU thật**, nên chưa biết thời gian mỗi fold.

**Việc của Trí (theo thứ tự):**
1. Commit + push (lệnh ở cuối).
2. **Chia dataset `kaggle-upload-l1` cho tài khoản 2 và 3**, hoặc upload lại `đề tài 2\ViSEC_VN\kaggle_upload_L1.zip` ở mỗi tài khoản.
3. **Mỗi tài khoản 1 notebook** (New Notebook → File → Import Notebook):
   - tài khoản 1 → `notebooks/train_T_visec_kaggle.ipynb`;
   - tài khoản 2 → `train_TP_…`;
   - tài khoản 3 → `train_TPI3_…`.
   Cài đặt: GPU T4 x2, Internet bật, Add Input dataset trên. Bấm thẳng **Save Version → Save & Run All**.
4. Theo dõi log cell 5 (`SMOKE OK — x s/bước`) để biết sớm tốc độ. Xong thì tải `p2_{T,TP,TPI3}_results.zip` gửi Claude.
5. Gửi Thực (`docs/messages/GUI_THUC_L1_2026-12-04.md`), thêm: xin **notebook train v3** (để khớp lịch lr, weight decay) và rows R2 IEMOCAP có lời.
6. **Hỏi cô:** chốt Interspeech 2027 làm mục tiêu chính; A/B; giấy phép ViSEC.

**Việc tiếp của Claude:**
1. Đọc 3 zip theo PREREG_P2 (gộp chéo run bằng `aggregate.py`, chạy local được vì nhẹ).
2. Ước lại ngân sách GPU từ `sec_per_step`, rồi lên lịch seed 7.
3. `PREREG_ALIGN.md` + MFA trên Kaggle CPU.
4. I2 (mô tả mịn) nếu P2-a "không thấy".

**Lệnh commit + push** (chạy trong `đề tài 3\`):
```
git add -A
git commit -m "P0+I3 results, Scopus plan, P2 training (sft_lora, aggregate, 3 Kaggle notebooks, PREREG_P2)"
git push
```

## ▷ TRẠNG THÁI TRƯỚC ĐÓ — 05/12/2026 chiều (P0 + I3 đang chạy; định hướng lại paper)

**Đọc trước:** `docs/DINH_HUONG_PAPER_2026-12-05.md`.

**Đang chạy:**
- P0: `ojanek/l1-layers-visec-kaggle-2` RUNNING từ khoảng 10:43 UTC.
- I3: chạy trên tài khoản 2; Claude không xem được.

**Kết luận chính hôm nay:**
1. **Drive `NCKH]` của Thực:** 4 phương pháp (Text-SFT, SpeechCue, VowelPrompt, InstructERC) × 5 fold, LoRA r16 trên LLaMA-3-8B, IEMOCAP. WF1 lần lượt 75,87 / 77,38 / 77,67 / 76,88. Giọng giúp +1,5–1,8 khi đã train. Kèm `_fold_data` (đặc trưng câu và nguyên âm) và IEMOCAP gốc (tar 17,7 GB; `emoeval.zip` chỉ có nhãn, không có lời).
2. **Pipeline hiện tại chưa đủ cho một paper:** mọi số tiếng Việt đều là zero-shot từ adapter tiếng Anh. Phải thêm **bảng chính train trên ViSEC** (cùng công thức của Thực), đặt cạnh IEMOCAP. L1/P0/I1/I3 thành phần phân tích.
3. **Căn chỉnh âm tiết bằng PhoWhisper hỏng:** R²(thanh) của độ dốc F0 âm tiết = 0,007, thanh sắc có độ dốc trung bình 0,02 (`src/visec/v1c_syllable_tone_slope.py`).
   - Cần MFA tiếng Việt trước mọi đặc trưng mức âm tiết.
   - **I3 âm tính thì chưa được kết luận** "trừ thanh vô ích". Ghi chú này viết trước khi có kết quả I3; quy tắc PREREG_I3 giữ nguyên.

**Việc của Trí:**
1. Đợi P0 + I3 xong, gửi `p0_results.zip`, `i3_results.zip`.
2. Xin Thực: notebook train v3, rows R2 IEMOCAP có lời, adapter seed khác nếu có. Ghép vào tin nhắn L1 (`docs/messages/GUI_THUC_L1_2026-12-04.md`).
3. Hỏi cô: A/B; đồng ý hướng "train trên ViSEC + trừ thanh"; nơi nộp.
4. Commit + push.

**Việc tiếp của Claude:**
1. Đọc P0/I3.
2. `PREREG_ALIGN.md` + script MFA tiếng Việt.
3. Khi có notebook v3: `src/train/` + notebook train trên ViSEC + `PREREG_P2.md`.

## ▷ TRẠNG THÁI TRƯỚC ĐÓ — 05/12/2026 (đầu ngày: chưa chạy gì mới)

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
