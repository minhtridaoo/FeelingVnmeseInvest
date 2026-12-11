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

## 2026-12-05 chiều — Đọc Drive của Thực, đánh giá pipeline, định hướng lại paper

**Trạng thái:** `EXECUTED` (đọc Drive, đo V1c, viết định hướng, cập nhật roadmap); `PROPOSED` (định hướng mới, chờ Trí/cô duyệt); `PENDING` (P0, I3 đang chạy).

- Kaggle API: P0 (`-2`) RUNNING từ khoảng 10:43 UTC. L1 COMPLETE (04/12). I3 ở tài khoản 2, không xem được.
- **Drive `NCKH]`:**
  - 4 phương pháp × 5 fold (LoRA r16, LLaMA-3-8B, IEMOCAP 5 nhãn; test 1 session, val 1, train 3; A100, 28/11).
  - WF1: Text-SFT 75,87 ± 3,91; SpeechCue 77,38 ± 3,88; VowelPrompt 77,67 ± 3,03; InstructERC 76,88 ± 3,77. SpeechCue hơn Text ở cả 5 fold.
  - `_fold_data`: `utt_norm` (10.039 câu), `vowels_norm` (142k nguyên âm, MFA), câu minh hoạ IERC.
  - `iemocap/`: tar 17,7 GB + `emoeval.zip` (nhãn, không có lời).
- **V1c (mới, `src/visec/v1c_syllable_tone_slope.py`):** trên 35.996 âm tiết, R² cross-fit của độ dốc F0 theo thanh = 0,007 (thanh × vùng 0,020; cảm xúc −0,001). Độ dốc trung bình của thanh sắc = 0,02.
  - Nghĩa là mốc thời gian PhoWhisper không khớp âm tiết. Cần MFA trước I3-MFA và mô tả theo âm tiết.
  - Ghi trước khi có kết quả I3. Quy tắc PREREG_I3 giữ nguyên, chỉ thêm giới hạn khi diễn giải.
- **Đánh giá:** pipeline hiện tại chỉ cho phần phân tích; thiếu bảng chính train trên ViSEC.
- **Đề xuất:** khung RQ1–RQ3, bảng chính 6 cấu hình × 2 bộ dữ liệu, giai đoạn A → E, phương án lùi "benchmark + phân tích". Xem `docs/DINH_HUONG_PAPER_2026-12-05.md`.
- Cập nhật ROADMAP (tên mới, RQ, C0/C6, M2/M3), PIPELINE (S2d, S6, S6-ref), `docs/roadmap.html`, README.

## 2026-12-05 tối — Đọc P0 + I3, định hướng Scopus, khung train trên ViSEC

**Trạng thái:** `EXECUTED` (đọc kết quả, sửa notebook, viết và kiểm local code train, PREREG_P2); `PROPOSED` (Interspeech 2027, chia 3 tài khoản); `PENDING` (chạy train trên Kaggle).

- **Kết quả:** `docs/layers/KET_QUA_P0_I1_I3_2026-12-05.md`. File gốc ở `results/P0/`, `results/I3/`.
  - P0a chưa tích hợp; P0b không đạt (56%); P0c r64.
  - **P0d không đứng vững**: bỏ speaker 0, TP − TPs = +1,30 / **+1,77** / +1,51 ở L4 / L16 / L32; CI > 0 chỉ ở L16.
  - I1 −0,44, không đạt. I3-a −0,07; I3-b +1,71 (CI chứa 0); **I3-c +1,10 [+0,03; +2,24], đạt**.
  - Đọc gộp: nút thắt ở cách mã hoá giọng thành chữ, và ở việc chưa train trên tiếng Việt.
- **Lỗi notebook:** thư mục `*_scores/` trong zip rỗng (cell 8). Nguyên nhân: IPython thay `$d/$v/$c` của vòng `for` bash trong dòng `!` bằng biến Python. Đã sửa sang Python (glob + shutil) ở `make_notebook_p0.py`, `make_notebook_i3.py`. Bài học: không viết biến shell `$x` trong dòng `!` của notebook.
- **Scopus (tra web 05/12):**
  - Interspeech 2027: hạn 09/02/2027 (trang chính thức), ISCA ghi được index ở Scopus.
  - ACIIDS 2027 đã đóng (14/11/2026).
  - SoICT, KSE, RIVF, MAPR, O-COCOSDA 2027 chưa có CFP.
  - Ghi ở DINH_HUONG mục 8, kèm lịch 9 tuần và cách chia 3 tài khoản (T / TP / TPI3).
- **Code mới:**
  - `l1_build_inputs.py --labels visec4`.
  - `src/train/sft_lora.py`:
    - QLoRA nf4, công thức của Thực; loss chỉ trên câu trả lời;
    - chấm điểm nhãn sau `<answer>` (T/TP/TPs × test/val), hiệu chỉnh logistic trên val (kết quả phụ), gen_check;
    - có DONE.json để chạy tiếp được;
    - cờ chỉ để kiểm: `--debug_train_head`, `--debug_eval_train`.
  - `src/train/aggregate.py`: macro-F1/WF1 (gộp out-of-fold và trung bình qua fold), bản bỏ speaker 0, hiệu ghép cặp bootstrap theo `group`, gộp seed bằng trung bình softmax.
  - `notebooks/make_notebook_train.py` → 3 notebook:
    - GPU0 chạy fold 0, 2, 4; GPU1 chạy fold 1, 3;
    - canh giờ 11 giờ; dùng lại fold đã xong;
    - cell 6–7 hỏng cũng không làm version ERROR.
- **Kiểm local (tiny model, CPU nhẹ):**
  - Chỉ-LoRA trên model tí hon không học được: loss 11,76 → 11,34. Đã chứng minh đây là giới hạn của model chứ không phải lỗi: gradient của LoRA có ở cả hai chế độ checkpointing; train toàn bộ thì loss xuống 0,01.
  - Thêm `--debug_train_head` thì loss 11,8 → 0,2, gen_check khớp 12/12.
  - Các nhánh `--init_adapter`, trộn `T,TP`, `--val_fold -1`, gộp 5 fold × 2 seed đều chạy được.
  - Cả 5 notebook hợp lệ cú pháp.
- **`docs/layers/PREREG_P2.md`**, khoá trước khi chạy:
  - P2-a (TP − T, chính), P2-b (TP − TPs), P2-c (TPI3 − TP, chính), P2-d/e/f chỉ mô tả;
  - kiểm hợp lệ (5/5 fold, gen_check ≥ 90%, loss giảm);
  - seed 42 cho kết luận sơ bộ, kết luận cuối trên trung bình 2 seed;
  - bảng đọc kết quả gồm cả phương án lùi.

## 2026-12-06 — Đọc P2 seed 42 (train trên ViSEC), sửa cách giải mã, notebook seed 7, hướng tiếp

**Trạng thái:** `EXECUTED` (kiểm hợp lệ, đọc theo PREREG_P2, sửa code, notebook seed 7); `PROPOSED` (TP-vi, I2, MFA, lịch); `PENDING` (seed 7).

- 3 zip `p2_{T,TP,TPI3}_results.zip`: đủ 5/5 fold, loss giảm, mỗi notebook khoảng 2,5–3 giờ, 11–14 s/bước, GPU 11,9 GiB.
- **Kiểm hợp lệ 2 không đạt:** gen_check 70–71/80 (< 90%).
  - 27/28 câu lệch có dạng: chấm điểm ra `sad`, sinh chữ ra nhãn khác. Do `sad` = `>s` khác nhánh `>`; greedy chọn từng bước, chấm điểm chọn xác suất cả chuỗi.
  - Theo quy tắc, chấm lại như sinh chữ: dựng greedy từ điểm đã lưu (p(`>`) ≈ 1 − p(`>s`), vì tổng 4 nhãn ≥ 0,97). Khớp sinh chữ thật 239/240.
  - **Kết quả chính = greedy.** Đây là cách xử lý theo đúng quy tắc, không phải sửa sau khi xem số. Ghi lại vì sinh chữ được dựng từ điểm thay vì chạy lại thật.
- **Kết quả (greedy, macro-F1):**
  - T 35,20; TP 41,02; TPI3 41,73.
  - P2-a +5,82 [+1,71; +7,08] (bỏ speaker 0 +3,20 [+1,16; +5,10]): **giúp, vững**.
  - P2-b +12,54: dùng nội dung mô tả.
  - P2-c +0,71 [−0,26; +3,02]: **không khác** (bỏ speaker 0 +1,81 [+0,38; +3,27] là phụ).
  - P2-f +6,73.
  - Chấm điểm (phụ) cùng chiều, cao hơn 4–5 điểm. Ô đọc: "Giúp × Không khác" → benchmark + phân tích, thử mô tả mịn / theo âm tiết.
- Kiểm thêm: lời ViSEC gần như không lặp (4.917/4.999), trung vị 8 âm tiết. Vậy chỉ-lời yếu không phải do câu kịch bản.
- **Code:**
  - `sft_lora.py`: `greedy_pred`, cột `pred_greedy`, metrics `/greedy`, gen_check so cả hai cách.
  - `aggregate.py`: `--pred_col`, `greedy_from_scores` (cả khi gộp seed), F1 bằng ma trận nhầm lẫn (khớp sklearn tuyệt đối, khoảng 10 phút → 9 giây), assert khi thư mục run rỗng.
  - `make_notebook_train.py --seed N`; cell 7 gộp thêm `agg_greedy`.
  - Kiểm local bằng tiny model + gộp 2 seed. 6 notebook hợp lệ cú pháp.
- **Bẫy khi test:** trong Git Bash, đường dẫn `/d/...` đứng sau dấu `+` trong một tham số không được đổi sang dạng Windows. Dùng `D:/...` khi gộp seed ở máy.
- Kết quả ở `results/P2/`; đọc kết quả ở `docs/layers/KET_QUA_P2_2026-12-06.md`; hướng tiếp ở DINH_HUONG mục 9.

## 2026-12-06 khuya — Đợt 2: TP-vi, I2, căn chỉnh âm tiết CTC (code + PREREG + notebook)

**Trạng thái:** `EXECUTED` (code, kiểm local, PREREG_P2B, PREREG_ALIGN, notebook); `PENDING` (chạy trên Kaggle).

- **Builder:**
  - `--lang vi`: khuôn speechcue bằng tiếng Việt, mô tả tiếng Việt ("Người nói nói với cao độ …"), câu không có mô tả là "Không có mô tả giọng nói cho câu này.". Nhãn giữ `<happy, sad, neutral, angry>`.
  - `--desc rich`: thêm câu từ 4 đặc trưng mới: khoảng cao độ p90 − p10; độ dốc ở 30% khung hữu thanh cuối; tỉ lệ khung hữu thanh; HNR (cc). Chuẩn hoá như cũ.
  - `--syl_align`: hàm `syl_spans` dùng chung cho mốc PhoWhisper và mốc CTC.
  - Kiểm: bản mặc định ra examples **y hệt** `t_tr_inputs` cũ (`equals` = True). 4 biến thể dựng được 40 câu. `sft_lora` chạy được trên bản vi + rich (prompt trung vị 216 token).
- **I2, lý do chọn:** P0a + I3-c cho thấy chia mịn chính 5 đặc trưng gần như không thêm thông tin (37,6 so với 37,2). Vậy I2 thêm *chiều mới*, không thêm mức.
- **`v1d_ctc_align.py`:**
  - `nguyenvulebinh/wav2vec2-base-vietnamese-250h` (vocab 112, blank = `<pad>`, delim `|`; CC-BY-NC-SA).
  - Viterbi CTC chuẩn bằng numpy (lỗi đầu: tràn `int8` khi backtrack, đã sửa bằng `int()`).
  - 8 câu local: phủ vocab 100%, 0 câu lỗi, âm tiết trung vị 0,10 s (CTC chỉ bắt phần lõi), 92% âm tiết có ≥ 3 điểm hữu thanh.
  - V1c trên 8 câu: R²(thanh) độ dốc CTC 0,283, PhoWhisper −0,052. I3 với mốc CTC: R² khuôn thanh 0,276, PhoWhisper −0,038. **Chỉ là kiểm code**; ngưỡng ALIGN (≥ 0,10 + dấu sắc/huyền/nặng) đặt theo lý thuyết.
- **`feat_baseline.py`** (P2B-e) và **`v1c --syllables a b`** (so trên câu chung).
- **PREREG_P2B:**
  - P2B-a TPvi − TP; P2B-c TPI2 − TP (chính); P2B-e 9 so với 5 ngoài LLM; P2B-f TPI3ctc (có điều kiện).
  - Ghi rõ là thí nghiệm theo sau, thêm sau khi xem P2.
- **PREREG_ALIGN:** ALIGN-a R²(thanh) độ dốc ≥ 0,10; ALIGN-b sắc > 0, huyền < 0, nặng < 0. Không đạt thì thử `wav2vec2-large-vi-vlsp2020` một lần, rồi mới tới MFA.
- **Notebook:**
  - `make_notebook_train.py` thêm run TPvi, TPI2, TPI3ctc (`BEXTRA`; TPI3ctc tự tìm `syllables_ctc.parquet`, chỉ dựng khi gọi tên).
  - `make_notebook_align.py` → `align_ctc_visec_kaggle.ipynb`.
  - 15 notebook mới/cập nhật đều hợp lệ cú pháp.
- **Chia việc đợt 2:**

| Tài khoản | Chạy lần lượt (mỗi cái khoảng 3 giờ, trừ align) | Gửi lại |
|---|---|---|
| **1** | `train_T_s7` → `train_TPvi` → `train_TPvi_s7` | `p2_T_s7_results.zip`, `p2_TPvi_s42_results.zip`, `p2_TPvi_s7_results.zip` |
| **2** | `train_TP_s7` → `train_TPI2` → `train_TPI2_s7` | `p2_TP_s7_…`, `p2_TPI2_s42_…`, `p2_TPI2_s7_…` |
| **3** | `align_ctc` (GPU T4 x1, khoảng 30 phút) → `train_TPI3_s7` | `align_ctc.zip`, `p2_TPI3_s7_…` |

- Input của mọi notebook: dataset `kaggle-upload-l1`. Notebook `align_ctc` chỉ cần dataset này.
- `train_TPI3ctc` (+ `_s7`) **chỉ chạy khi Claude báo ALIGN đạt**. Notebook này cần thêm input là output của notebook `align_ctc`.

## 2026-12-07 rạng sáng — Kiểm lại hướng của Thực; thêm "LoRA ít" = TPinit (P2C)

**Trạng thái:** `EXECUTED` (trả lời, code, PREREG_P2C, notebook); `PENDING` (chạy).

- **Trí hỏi có làm đúng "lưu layer đầu/giữa/cuối + giữ nguyên adapter để chạy tiếng Việt" không. Đã kiểm code + kết quả:**
  - L1 dùng adapter fold_5 ở chế độ `eval()` + `inference_mode`, không train.
  - Lưu layer 0, 2, 4, 8, 12, 16, 20, 24, 28, 31, 32; cả adapter và base; T/TP/TPs/P (`results/L1/report.txt`).
  - P0, I1, I3 dùng cùng adapter.
  - **P2 khác hướng:** LoRA mới, không lưu layer. Lẽ ra phải báo rõ từ lúc làm.
  - Bước "LoRA ít" của Thực chưa làm.
- **P2C / TPinit:**
  - `sft_lora.py --init_adapter`: nâng tham số train lên fp32 nếu adapter lưu ở fp16/bf16; ghi `init_adapter_cfg` vào DONE.json; xoá bản sao `_init_adapter` sau khi nạp.
  - Kiểm local: tiny adapter (fp32 và fp16) chạy được, DONE.json có cấu hình. Adapter thật của Thực: F32, 448 tensor, peft 0.21.2.
  - `make_notebook_train.py`: run `TPinit` (`INIT=True`, tự tìm `adapter_fold_5` trong dataset, smoke DỪNG nếu r/α không phải 16/32). 14 notebook train hợp lệ cú pháp.
  - `PREREG_P2C.md`:
    - P2C-a `TPinit:TP − TP:TP` (chính); P2C-b voice; P2C-c so với zero-shot; P2C-d hiệu của hiệu;
    - kiểm hợp lệ: loss bước đầu của TPinit phải thấp hơn của TP.
  - Runbook: tài khoản 3 + `TPinit`, tài khoản 1 + `TPinit_s7`.
- **Còn mở:** (a) mổ layer trên adapter P2/TPinit (L1 trên adapter đã train), để so trước và sau khi học tiếng Việt.

## 2026-12-07 — Sơ đồ bài toán để trình bày với cô

**Trạng thái:** `EXECUTED`.

- `docs/pipeline_bai_toan.html`:
  - hình hệ thống (audio → ASR/Praat → prompt → LLaMA-3 + LoRA → nhãn; điểm khó thanh điệu; mổ layer);
  - 3 RQ;
  - 7 bước, mỗi bước có làm gì / vì sao / kết quả / dẫn tới, kèm cổng quyết định;
  - 4 điều kiện T/TP/TPs/P;
  - biểu đồ + bảng kết quả P2 seed 42 và bảng so với IEMOCAP;
  - kịch bản trình bày 5 phút + 3 việc xin cô quyết.
- Đã kiểm bằng ảnh chụp Chrome headless; sửa 2 khung chữ tràn.
- Sửa một chỗ nói quá: "giọng giúp gấp 4–5 lần" thành "WF1 +7,0, bỏ speaker 0 vẫn +3,6, so với +1,5".

## 2026-12-07 trưa — Kiểm ALIGN lần 1 + TPinit seed 42 (+ hợp lệ 5 zip đợt 2)

**Trạng thái:** `EXECUTED` (đọc ALIGN theo PREREG, kiểm hợp lệ, notebook thử lại); `PENDING` (align_ctc_large, seed 7 của TPvi/TPI2/TPinit).

- **ALIGN-a không đạt:** R²(thanh) độ dốc CTC base = 0,041 (PhoWhisper 0,007 trên cùng câu). **ALIGN-b đạt** (sắc +1,64; huyền −2,65; nặng −2,17; PhoWhisper nặng +0,58 sai dấu).
  - Hợp lệ: vocab 100%, 0 câu lỗi, 95,7% âm tiết ≥ 3 điểm hữu thanh.
  - Số thử 8 câu (0,28) quá lạc quan; ngưỡng không đổi.
  - Theo PREREG: thử 1 lần `wav2vec2-large-vi-vlsp2020` (đã kiểm: `Wav2Vec2ForCTC`, vocab 96 có `|`, đủ chữ tiếng Việt, pad = `<pad>`).
  - `make_notebook_align.py --model … --tag large` → `align_ctc_large_visec_kaggle.ipynb` (notebook gốc không đổi). TPI3ctc hoãn.
- **TPinit s42:** hợp lệ trừ fold 2 "loss cuối 0,126 > bước 1 0,111". Bước 1 là một batch 16 câu; từ bước 10 loss giảm đều 0,19 → 0,12; test fold 2 bình thường → ghi là sai lệch hình thức, không chạy lại.
  - Sơ bộ: TPinit − TP +2,24 [+0,10; +3,72]; bỏ speaker 0 +1,05 [−0,12; +2,29]; TPinit TP − T +6,28; TP − TPs +12,46.
- Hợp lệ: T_s7, TP_s7, TPI3_s7 (79/80 greedy), TPvi_s42, TPI2_s42 (80/80); loss giảm ở mọi fold.
- Kết quả: `docs/layers/KET_QUA_ALIGN_TPinit_2026-12-07.md`; file ở `results/ALIGN/base/`, `results/P2/runs_r2/`. Runbook cập nhật.

## 2026-12-07 trưa — align_ctc_large lỗi ở bước chạy thử (pyctcdecode), đã sửa

**Trạng thái:** `EXECUTED` (chẩn đoán, sửa, kiểm local); `PENDING` (Trí chạy lại align_ctc_large).

- Log `Downloads/align-ctc-large-visec.log`: cell 4 (chạy thử 8 câu) DỪNG ở giây 56, không tốn GPU.
  - Nguyên nhân: repo `wav2vec2-large-vi-vlsp2020` có thư mục `language_model/`, nên `AutoProcessor` chọn `Wav2Vec2ProcessorWithLM`, mà lớp này cần `pyctcdecode` (không có trên Kaggle).
  - Đã tái hiện ở máy (ImportError y hệt).
- Sửa `v1d_ctc_align.py`: dùng `Wav2Vec2Processor` (chỉ cần log-prob từng khung, không cần LM).
  - Model large: vocab 100, pad `<pad>` = 95, delim `|`, 16 kHz.
  - Model base sau khi sửa cho kết quả 8 câu **giống hệt** trước (equals = True).
- Dựng lại `align_ctc_large_visec_kaggle.ipynb` (và `align_ctc_visec_kaggle.ipynb`, chỉ đổi cell script).
- Kiểm local model large, 8 câu: chạy hết (vocab 100%, 0 câu lỗi, 77 âm tiết, trung vị 0,14 s, 77,9% có ≥ 3 điểm hữu thanh). Không tính R² trên 8 câu (tránh nhìn trước); notebook sẵn sàng chạy lại.

## 2026-12-07 chiều — align_ctc_large chạy xong nhưng model nạp sai → sửa, chạy lại

**Trạng thái:** `EXECUTED` (chẩn đoán, sửa, kiểm local, ghi sai lệch vào PREREG_ALIGN); `PENDING` (Trí chạy lại align_ctc_large).

- Kết quả lần đầu: R²(thanh) độ dốc 0,000; độ dốc theo thanh gần 0 hết; log-prob/khung −4,36 (base −0,21). Tâm âm tiết lệch base > 0,1 s ở 69% âm tiết.
- **Chẩn đoán:** greedy model large ra ký tự vô nghĩa. Checkpoint có `feature_transform` (3 × Linear-BN-LeakyReLU) cần `model_handling.py`; `Wav2Vec2ForCTC` chuẩn báo UNEXPECTED rồi bỏ qua.
  - Lỗi của Claude: lúc trước chỉ kiểm `architectures` trong config, không chạy thử model thật.
- **Sửa:** `load_ctc()` dựng lại khối (đã đọc `model_handling.py`, không chạy code tải về).
  - Nạp bằng `output_loading_info`; checkpoint không có khối này thì rơi về `AutoModelForCTC`.
  - Kiểm: large greedy đúng lời ("vậy mà anh không đủ can đảm"); 8 câu log-prob −0,25; base giống hệt trước (`equals` True).
  - Thêm chốt chặn log-prob/khung > −1,5.
- PREREG_ALIGN: ghi sai lệch; lần chạy hỏng **không tính**, ngưỡng không đổi.

## 2026-12-07 chiều — ALIGN lần thử lại (large, hợp lệ): KHÔNG ĐẠT → TPI3ctc không chạy

**Trạng thái:** `EXECUTED` (đọc theo PREREG_ALIGN); `PROPOSED` (MFA hay bỏ hướng âm tiết, chờ Trí/cô).

- Large hợp lệ: log-prob −0,207, 0 câu lỗi, 95% âm tiết có ≥ 3 điểm.
- R²(thanh) độ dốc: PhoWhisper 0,007 / base 0,041 / large 0,025. Dấu sắc/huyền/nặng đúng ở cả hai CTC.
- ALIGN-a không đạt ở cả hai → hết lượt thử theo quy tắc → **TPI3ctc không chạy**. Lựa chọn tiếp theo theo PREREG: MFA, hoặc bỏ hướng mức âm tiết + ghi vào hạn chế.
- File: `results/ALIGN/large/`; kết quả: `KET_QUA_ALIGN_TPinit_2026-12-07.md` mục 5.

## 2026-12-07 chiều muộn — Chốt P2 (2 seed), sơ bộ đợt 2, dừng nhánh âm tiết, bảng trạng thái + hạn chế + hướng tiếp

**Trạng thái:** `EXECUTED`; `PROPOSED` (hướng mục 10); `PENDING` (seed 7 của TPvi/TPI2/TPinit).

- Trí đồng ý dừng nhánh âm tiết → PREREG_ALIGN "Kết thúc nhánh"; `docs/HAN_CHE_BAI.md` (10 hạn chế, có câu gợi ý tiếng Anh).
- **P2 cuối** (`results/P2/agg_final_2seed_greedy/`):
  - T 35,84 / TP 41,87 / TPI3 42,24.
  - P2-a +6,03 [+0,79; +8,23], bỏ speaker 0 +2,34 [+0,30; +4,22] → giúp, vững.
  - P2-b +12,11. P2-c +0,37 [−0,55; +1,79] → không khác.
  - WF1 +7,21. Seed 7 riêng dao động: P2-a +4,96 (CI chạm 0), TPI3 − TP +1,74.
- **Sơ bộ s42** (`results/P2/agg_r2_s42_prelim_greedy/`):
  - TPvi 44,94 (+3,92 [+0,45; +6,62]; bỏ speaker 0 +1,29 [+0,17; +2,51]); TPvi TP − T +4,26 (CI chạm 0).
  - TPI2 42,85 (+1,83 [−0,53; +3,56]). TPinit 43,26 (+2,24).
- **P2B-e** (`feat_baseline.py`, `results/P2/prosody_TPI2.csv`): logistic 9 so với 5 đặc trưng +1,05 [+0,28; +2,64]; bỏ speaker 0 +1,59 [+0,21; +2,99] → có thông tin mới.
- **Bảng sống `docs/TRANG_THAI_PHUONG_PHAP.md`** + DINH_HUONG mục 10 (6 hướng, khuyên 1 + 3 ngay, 2 song song).
- Cập nhật roadmap.html, pipeline_bai_toan.html (số cuối 2 seed), README, ROADMAP, PIPELINE, harness lab.
- Lưu memory: Trí muốn Claude **tự cập nhật tiến độ** sau mỗi kết quả, không cần nhắc.

## 2026-12-07 tối — Đợt 3 (PREREG_P3): triển khai mọi hướng còn khả thi + cây trạng thái + lộ trình

**Trạng thái:** `EXECUTED` (code, kiểm local, PREREG_P3, 27 notebook, cây trạng thái, runbook); `PENDING` (chạy trên Kaggle).

- **Kiểm token (tokenizer thật):**
  - LLaMA-3 và Qwen2.5 đều tách `sad` thành `>s`; thêm dấu cách (`<answer> sad`) thì cả 4 nhãn đi `>` → `Ġ{nhãn}`.
  - `<|reserved_special_token_10|>` là 1 token (id 128015).
  - Qwen: eos `<|im_end|>`, pad `<|endoftext|>`, có system prompt mặc định.
- **`sft_lora.py`:** `--answer_space`; `--eot` (tự chọn `<|eot_id|>` hoặc eos); pad tự chọn; `--prosody_tokens/--prosody_mode/--proj_lr`.
  - `ProsodyProjector`: 9 → 256 → K × 4096, chuẩn RMS, scale học được, khởi tạo = RMS nhúng.
  - Hàm `prep`/`embed`/`fwd`; dùng `inputs_embeds` khi có vector (train, chấm điểm, gen_check); lưu `prosody_projector.pt`; nhóm lr riêng.
- **Kiểm local:**
  - mặc định / `answer_space` / `replace` / `add` đều chạy;
  - phép thử tổng hợp (vector = one-hot nhãn): test TP 38,5 / TPs 17,5 / chỉ lời 10,4 → vector được dùng;
  - generate qua `inputs_embeds` ra đúng khuôn `<answer>` như đường chữ;
  - Qwen2 tí hon (tokenizer thật): EOT `<|im_end|>`, khuôn Qwen, chấm điểm chạy.
- **`src/layers/l3_trained_layers.py`** (dump/probe). Kiểm local: 5 adapter tí hon + zs, bảng + hiệu + hình.
  - Lưu ý biết trước: fold 0 = speaker 0, nên probe của k = 4 học trên 1 người nói.
- **Notebook:**
  - `make_notebook_train.py` thêm TPviinit, TV, TPV, TPsp, TPqwen (cấu hình SFTX/BASE/OWN_TMPL; `TMPL_ARG`/`EXTRA`) → 24 notebook train (12 run × 2 seed);
  - `make_notebook_l3.py` → `l3_{TP,TPinit,TPvi}`;
  - 27 notebook hợp lệ cú pháp.
- **`docs/layers/PREREG_P3.md`:** P3-a (cộng dồn), P3-b (vector so với chữ), **P3-c (chính)**, P3-d (L32 hiệu của hiệu), P3-e (khoảng cách chấm điểm − greedy ≤ 1, F1 sad +10), P3-f (mô tả).
  - Kiểm loss giờ so trung bình 10 bước đầu với 10 bước cuối (rút kinh nghiệm TPinit fold 2).
- **Cây trạng thái** trong TRANG_THAI_PHUONG_PHAP; **lộ trình gần nhất** trong runbook (tk1 TPvi_s7 → l3_TPvi → TV…; tk2 TPI2_s7 → l3_TP → TPsp → TPV…; tk3 TPinit_s7 → l3_TPinit → TPviinit → TPqwen).

## 2026-12-07 tối — Chốt lượt 2 (seed 7 của TPvi, TPI2, TPinit) + quyết định lượt 3

**Trạng thái:** `EXECUTED` (kiểm hợp lệ, gộp 2 seed, đọc theo PREREG_P2B/P2C, quyết định lượt 3, cập nhật cây/runbook/harness); `PENDING` (lượt 3).

- Hợp lệ seed 7: 5/5 fold; greedy 78/80, 78/80, 79/80; loss (TB 10 đầu → 10 cuối) giảm ở mọi fold; TPinit adapter r16/α32.
- **Cuối** (`results/P2/agg_round2_final_2seed_greedy/`):
  - TPvi 44,48 (P2B-a +2,61 [+0,40; +3,76], bỏ speaker 0 +1,37 [+0,07; +2,59] → **tốt hơn, vững**).
  - TPI2 42,13 (P2B-c +0,26 → **không khác**).
  - TPinit 42,69 (P2C-a +0,82 → **không khác**).
  - Mô tả thêm: TPvi:T − TP:T +5,71 [+1,19; +7,94] → lợi chủ yếu nhờ prompt tiếng Việt, không riêng giọng.
- Seed 7 riêng: TPvi +0,94, TPI2 −0,68, TPinit +0,43 (seed 42: +3,92, +1,83, +2,24) → 1 seed thổi phồng.
- **Quyết định (dựa trên kết quả, ghi rõ):** hoãn TPviinit (P3-a) vì TPinit không giúp; hạ ưu tiên L3 TPinit. Giữ P3-b/c (TV/TPV, prompt tiếng Anh như đã khoá).
- Lộ trình lượt 3: tk1 l3_TPvi → TPV → TPV_s7; tk2 l3_TP → TV → TV_s7; tk3 TPsp → TPsp_s7 → (TPqwen).
- Ghi `docs/layers/KET_QUA_P2B_P2C_2026-12-07.md`; DINH_HUONG mục 11; cây trạng thái; runbook (bảng input từng notebook).

## 2026-12-07 18:15 — Bản tổng quan tiến độ để báo cáo cô Quý (+ đính chính so sánh với IEMOCAP)

**Trạng thái:** `EXECUTED` (báo cáo MD/HTML/PDF/slide, đính chính, harness); `PENDING` (lượt 3: điền khi có kết quả).

- Đọc lại từ nguồn: WORKLOG (toàn bộ), HANDOFF, README, PIPELINE, ROADMAP, TRANG_THAI, RUNBOOK, các PREREG_*/KET_QUA_*, `docs/vietnamese/`, `results/`, `git log`.
- Agent phụ (chỉ đọc) đọc `đề tài 2/` (decuong.tex, VAD_IEMOCAP, E8/E14, `per_fold_recomputed.csv`), `lab cô quý/notes/`, harness lab → dòng thời gian từ 25/10/2026.
- Đầu ra:
  - `BAO_CAO_TIEN_DO_2026-12-07.md` (10 mục theo yêu cầu: tóm tắt, dòng thời gian A–E, pipeline Mermaid + ASCII, dữ liệu, bảng phương pháp, cách điều tra + bẫy, kết quả chắc/yếu, đang làm + quyết định theo PREREG_P3, lộ trình tuần + rủi ro + 6 câu hỏi cho cô, phụ lục);
  - `docs/BAO_CAO_TIEN_DO_2026-12-07.html/.pdf` (dựng từ MD bằng `markdown` 3.11 trong `_local_test/pylib`; sơ đồ SVG inline; kiểm bằng Chrome headless);
  - `docs/SLIDE_BAO_CAO_2026-12-07.html/.pdf` (10 slide).
- **Đính chính phát hiện khi đối chiếu nguồn:**
  - "ViSEC +7,2 so với IEMOCAP +1,5" = WF1 gộp so với WF1 trung bình theo fold.
  - Cùng cách tính: trung bình theo fold +4,90 so với +1,51; gộp +7,21 so với +2,52 (đề tài 2) → khoảng gấp 3.
  - Đã sửa TRANG_THAI, `pipeline_bai_toan.html`, `roadmap.html`, README, DINH_HUONG mục 11; KET_QUA_P2 mục 8. Các mục cũ của WORKLOG/HANDOFF giữ nguyên (lịch sử).
- Ghi nhận: có 2 bộ số IEMOCAP (Drive 28/11 so với đề tài 2); "Text-SFT" = R1 (suy luận của agent, chưa có file xác nhận).
- Kaggle API: `train_TPsp` RUNNING (tk `ojanek`, từ 10:52 UTC); 2 tài khoản còn lại không xem được.

## 2026-12-08 — Script đẩy adapter + dữ liệu dẫn xuất lên Hugging Face

**Trạng thái:** `EXECUTED` (script), `PENDING` (Trí đẩy thật).

- Thêm `src/hf/push_hf.py`: chế độ `adapters` (gom `<run>/fold*/adapter` + metrics, sample_prompt → 1 model repo, mỗi run 1 thư mục) và `data` (file dẫn xuất → dataset repo). Mặc định **private**, có `--dry_run`; tự viết README (model card).
- Chặn sẵn: không đẩy audio/file ViSEC gốc (giấy phép chưa rõ); không đẩy run `*init*` (dẫn xuất từ adapter IEMOCAP của Thực) nếu chưa có `--allow_thuc`.
- Kiểm local bằng tiny adapter (dry run): đúng cấu trúc; 2 chốt chặn hoạt động. **Chưa đẩy thật.**
- README tự gộp các run đã có trên Hub → đẩy từ 3 tài khoản Kaggle vào cùng 1 repo được.
- Lưu ý: zip kết quả gửi Claude **không** có adapter; adapter chỉ nằm trong Output của version notebook Kaggle (đã Save Version).

## 2026-12-08 03:05 — Bàn giao cho session mới (session cũ đầy context)

**Trạng thái:** `EXECUTED` (bàn giao); `PENDING` (đọc lượt 3).

- Kiểm (Kaggle API, tk `ojanek`): `train_TPsp` COMPLETE; `train_TPqwen` RUNNING.
- Zip lượt 3 đã về Downloads (08/12 02:50–02:55), **chưa đọc**: TV s42/s7, TPV s42, TPsp s42/s7, l3_TP, l3_TPvi. Còn thiếu TPV_s7, TPqwen (+ s7).
- Phát hiện một phiên khác đã thêm `src/hf/push_hf.py`, `docs/HUONG_DAN_HUGGINGFACE.md`, mục WORKLOG 08/12 (cùng `.bak_20261208_hf`) → giữ nguyên.
- HANDOFF: thêm mục "▶ BẮT ĐẦU SESSION MỚI" (đọc gì, số đã chốt, zip đang chờ, 6 bước đầu tiên + lệnh gộp mẫu, bẫy, lệnh git). `.bak`: `HANDOFF.md.bak_20261208_session`.

## 2026-12-08 — Đọc lượt 3 (P3-b, P3-c, P3-d, P3-e) theo PREREG_P3

**Trạng thái:** `EXECUTED`; `PENDING` (TPqwen; báo cáo HTML/PDF; quyết TPspvi).

- Zip ở `results/results full/` (không còn ở Downloads); `TPV_s7` đã về (03:22) → P3-c đủ 2 seed. Giải nén vào `_local_test/unzip_p3/` (kiểm đường dẫn, `python -I`); chép runs → `results/P2/runs_r3/`, L3 → `results/L3/{TP,TPvi}/`.
- Kiểm hợp lệ: đạt hết. Ghi chú: `prosody_projector.pt` không kiểm được từ zip; TV_s42 fold 0 không đoán `sad` câu nào (gộp vẫn ≥ 1%).
- Kết quả (2 seed, greedy): TPV 39,08 (−2,79 [−4,32; −1,42]) → **không có lợi**; TV 35,62 (−6,24) → **vector kém hơn chữ**; TPsp 46,01 (+4,15; chấm điểm − greedy 0,00; sad +16,4) → **sửa được lệch**; L3 L32 hiệu của hiệu TP +0,34, TPvi +0,10 (CI chứa 0) → **không**.
- So thêm (chỉ mô tả, sau khi xem số): TPsp:T − TP:T +5,25 [+1,77; +6,98]; TPsp − TPvi +1,53 [+0,04; +2,64].
- Quyết định theo PREREG_P3: không TPVvi; bài benchmark + phân tích. Đề xuất (chờ Trí): TPspvi.
- Ghi: `docs/layers/KET_QUA_P3_2026-12-08.md`; cập nhật `docs/TRANG_THAI_PHUONG_PHAP.md`, HANDOFF, harness lab (`.bak_20261208_p3`).
- 08/12: Trí báo đang chạy `train_TPqwen` và `train_TPqwen_s7`; Kaggle API (tk `ojanek`): `train-tpqwen` RUNNING.

## 2026-12-08 tối — P3-f TPqwen + dọn workspace + ROADMAP mới

**Trạng thái:** `EXECUTED`; `PENDING` (Trí quyết TPspvi; mốc SSL chưa có code).

- TPqwen s42 + s7 (zip `results/results full/`): 5/5 fold, loss giảm, `<|im_end|>`. gen_check greedy chỉ 10–14/16: do `repetition_penalty 1.05` mặc định của Qwen2.5-Instruct trong `generate()` (phạt token `happy` có sẵn trong prompt). Không do pad trái (kiểm `tiny_qwen` fp32: lệch 3e-5). Số chính = greedy dựng lại từ điểm (quyết sau khi xem số; P3-f chỉ mô tả).
- Kết quả: TPqwen 43,82; − TP +1,95 [−0,84; +3,42]; chỉ lời +5,37 [+1,03; +7,47]; TP − T trong mô hình +4,16 (CI chạm 0), bỏ speaker 0 +0,11. Gộp: `results/P2/agg_round3_qwen_pred_greedy/`, `agg_round3_qwen_pred/`.
- Dọn workspace: HANDOFF viết lại ngắn (bản dài → `docs/history/HANDOFF_lich_su_den_2026-12-08.md`); ROADMAP mới (kế hoạch + đánh giá khả năng đăng; bản cũ + PIPELINE → `docs/history/`); README có bản đồ tài liệu; báo cáo 07/12 (md) → `docs/history/`; bỏ 4 file `.bak` (git giữ), `.gitignore` chặn `*.bak*`.
- Thêm notebook dùng chung cho 3 tài khoản: `notebooks/push_hf_kaggle.ipynb` (generator `make_notebook_push_hf.py`, nhúng sẵn `push_hf.py`). Chỉ cần secret `HF_TOKEN` + Add Input output notebook train → Run All. Tự tìm run, bỏ `*init*`/smoke, cảnh báo thiếu fold, đẩy 1 commit/run, kiểm lại trên Hub. Kiểm local bằng input giả (DRY_RUN): tìm đúng 3 run, bỏ TPinit, báo thiếu fold. **Chưa chạy trên Kaggle / chưa đẩy thật.** Hướng dẫn: `docs/HUONG_DAN_HUGGINGFACE.md` (mục ⚡).

## 2026-12-08 khuya — Kiểm repo HF sau khi Trí chạy `push_hf_kaggle` ở 3 tài khoản

**Trạng thái:** `EXECUTED` (kiểm), `PENDING` (đẩy nốt 4 run).

- Repo `janek230806/visec-speechcue-lora`: private, 15 commit, 13,15 GB, README liệt kê đủ 14 run.
- **14 run đủ 5/5 fold**, mỗi fold có `adapter_model.safetensors` + `metrics.json`; TV/TPV có `prosody_projector.pt`: T ×2, TPI2 ×2, TPI3 ×2, TPvi ×2, TPV ×2, TP_s42, TV_s42, TPsp_s7, TPqwen_s7.
- **Thiếu 4 run** (đã chạy, có zip, nhưng chưa Add Input vào notebook đẩy): `TP_s7`, `TV_s7`, `TPsp_s42` (notebook `train_TPsp`), `TPqwen_s42` (notebook `train_TPqwen`). TPinit ×2 cố ý không đẩy (adapter của Thực).
- Nhiều input không đẩy là đúng: l1/l3/align/i3/vnmese không có adapter.
- Kiểm lại sau khi Trí đẩy nốt: **đủ 18/18 run**, mỗi run 5/5 fold có safetensors + config + metrics (TV/TPV có projector); 19 commit, 16,87 GB, private, README liệt kê 18 run. TPinit ×2 vẫn chưa đẩy.
- Notebook đẩy thêm `REPO_OWNER` (điền tên organization nếu chuyển repo sang org để share với Thực).

## 2026-12-09 — Đóng lượt 3: phép so thêm, đánh giá tổng thể, ROADMAP/PIPELINE v2, tổng hợp, slide + báo cáo 10/12

**Trạng thái:** `EXECUTED`; `PENDING` (ý kiến cô 10/12; PREREG_P4 + code B1–B3, TPspvi).

- Kiểm lại `results/results full/`: đủ mọi zip lượt 3 (kể cả TPV_s7, TPqwen ×2).
- Phép so thêm (chỉ mô tả, `results/P2/agg_round3_vsT_greedy/`): TPV − TPvi −5,41 [−6,69; −2,67]; TPV − T +3,23 [−2,58; +5,47]; TV − T −0,22 [−3,79; +1,05]; TPsp − T +10,17 [+3,36; +13,59]. Ghi vào `KET_QUA_P3_2026-12-08.md` mục 7. `prosody_projector.pt` của TV/TPV xác nhận có trên HF.
- Kiểm rò rỉ fold (`v1_folds.csv`): 147 người nói, 145 nhóm, không ai ở hơn 1 fold.
- Mới: `docs/DANH_GIA_TONG_THE_2026-12-09.md`; `ROADMAP.md` v2 (B1–B4 mốc mạnh, P4-a TPspvi, P4-b seed 3; giờ GPU; lịch 3 tài khoản); `PIPELINE.md` v2; `docs/TONG_HOP_DE_TAI_3.md/.html/.pdf` (danh sách paper từ `đề tài 2/decuongnghiencu/refs.bib` + tài liệu; mục chưa kiểm ghi "cần kiểm"); `docs/SLIDE_BAO_CAO_2026-12-10.html/.pdf` (12 slide, biểu đồ hiệu + CI, đường probe L3) + `docs/KICH_BAN_SLIDE_2026-12-10.md`; `BAO_CAO_TIEN_DO_2026-12-10.md/.html/.pdf` (bản 08/12 → `docs/history/`).
- Cập nhật: TRANG_THAI (cây: mốc mạnh, lượt 4), HANDOFF (giữ mục HF của phiên khác), README (bản đồ tài liệu), runbook (lượt 4, chờ notebook).

## 2026-12-09 tối — Chẩn đoán lỗi trên preds sẵn có + bộ lọc rẻ + PREREG_P4 (đường lối mới)

**Trạng thái:** `EXECUTED`; `PENDING` (`ssl_visec` trên Kaggle → đọc P4).

- Phát hiện: `aggregate.py` gộp 2 seed bằng **trung bình xác suất** (đúng PREREG_P2 mục "Hạt giống") → mọi số "2 seed" là ensemble 2 mô hình, cao hơn mô hình đơn tới +1,1 (`results/DIAG/ensemble_vs_single.csv`).
- Khoá ngưỡng bộ lọc **trước** khi chạy: `docs/layers/NGUONG_LOC_P4_2026-12-09.md` (18:53).
- Script `src/analysis/diagnose_p4.py` → `results/DIAG/` (ma trận nhầm, F1 lớp, sửa/hỏng so với T, tập lời trung tính, theo nhóm độ dài/ASR/giọng/speaker 0, ổn định fold/seed, bộ lọc, đối chứng, đọc lại sau hiệu chỉnh, 3 hình). WER không tính được (không có lời chuẩn): dùng ASR ảo giác và độ lệch ASR khi làm phẳng F0.
- Bộ lọc (theo ngưỡng khoá): F-a ghép muộn T/TPvi + 9 z qua, TPsp không; F-b bias lớp TP qua; F-c TPvi + TPsp không qua.
- **Đối chứng (sửa sau khi xem số, chỉ để giải thích):** tách hiệu chỉnh khỏi thêm giọng. Ghép muộn 9 z so với TP đã hiệu chỉnh: +0,03 → lợi của F-a/F-b là **hiệu chỉnh**, không phải thông tin. Đọc lại mọi cấu hình sau hiệu chỉnh: TPvi +0,55, TPsp 0,00, TV −0,40 (không khác TP); TPV −1,60; **TPqwen +1,27 [+0,44; +3,02]**; giọng TP − T +6,76 (bỏ speaker 0 +4,29); trong Qwen +5,45 (bỏ speaker 0 +3,48).
- Giả thuyết (CHAN_DOAN mục 9): chọn **A = embedding SSL ghép muộn** + B (Qwen) + C (đánh giá sau hiệu chỉnh); bác bỏ D (viết lại mô tả, TPspvi), F (bền ASR).
- Viết `docs/layers/CHAN_DOAN_LOI_2026-12-09.md`, `docs/layers/PREREG_P4.md`, `docs/DUONG_LOI_MOI_2026-12-09.md`.
- Code: `src/baselines/ssl_embed.py` (Kaggle), `src/baselines/ssl_fusion.py` (CPU), `notebooks/make_notebook_ssl.py` → `ssl_visec_kaggle.ipynb`. Kiểm local: wav2vec2 tí hon + parquet giả 8 câu (EMBED OK); embedding giả 4.999 câu có tín hiệu ở 1 layer → chọn đúng layer (FUSION OK).
- Cập nhật: slide 10/12 (thêm slide 7 "Phát hiện mới", sửa thông điệp 2–3, kế hoạch; 13 slide), kịch bản, báo cáo 10/12, ROADMAP, TRANG_THAI (cây + bảng A3), runbook (P4), README, DANH_GIA/TONG_HOP (ghi chú cập nhật), HANDOFF.

## 2026-12-11 — Kiểm quyền truy cập HF cho Thực

**Trạng thái:** `EXECUTED` (kiểm); `PENDING` (Thực xin quyền; Trí quyết duyệt tay hay tự duyệt).

- `janek230806/visec-speechcue-lora`: public, `gated: auto`, 922 file, sửa lần cuối 08/12 16:55 UTC; chưa có org (user overview: không org công khai).
- `list_accepted/pending/rejected_access_requests`: 0 / 0 / 0 → Thực chưa bấm xin quyền.
- Lỗi 403 "read access but not the required permissions" là thao tác cần quyền ghi/quản trị (Settings, upload, sửa file) hoặc token fine-grained thiếu quyền repo gated. HANDOFF/hướng dẫn HF trước đó ghi "private" → đã sửa HANDOFF.
