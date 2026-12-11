# BÁO CÁO TIẾN ĐỘ NGHIÊN CỨU — FeelingVnmeseInvest

**LLM có dùng được thông tin giọng nói để nhận diện cảm xúc tiếng Việt không? — Mô tả giọng, thanh điệu và LLM trên ViSEC**

- **Người thực hiện:** Đào Minh Trí. **Giảng viên hướng dẫn:** cô Quý. **Cộng tác:** Thực (đề tài 2, baseline IEMOCAP).
- **Ngày lập:** 07/12/2026. **Bản này: 10/12/2026** — lượt 3 xong hết (kể cả TPqwen), thêm đánh giá tổng thể và kế hoạch mốc mạnh. Bản cũ: `docs/history/BAO_CAO_TIEN_DO_2026-12-07.md`, `docs/history/BAO_CAO_TIEN_DO_2026-12-08.md`. Tổng hợp cho người mới: `docs/TONG_HOP_DE_TAI_3.md`.
- **Repo:** `github.com/minhtridaoo/FeelingVnmeseInvest`, commit mới nhất `c0d189a` (08/12 20:50).
- **Quy ước trong báo cáo:**
  - Mọi con số có ghi file nguồn trong repo (đường dẫn tính từ gốc repo `đề tài 3/`, trừ khi ghi khác).
  - Phần chưa có kết quả ghi **"đang chờ"**.
  - Số thập phân dùng dấu phẩy. Macro-F1 / WF1 tính theo %. "[a; b]" là khoảng tin cậy 95%.

---

## Mục lục

1. Tóm tắt 1 trang
2. Dòng thời gian
3. Sơ đồ pipeline
4. Dữ liệu
5. Bảng các phương pháp / biến thể
6. Cách điều tra (investigation)
7. Kết quả hiện có
8. Đang làm gì lúc này
9. Bước tiếp theo đến lúc nộp + câu hỏi xin cô quyết
10. Phụ lục: thuật ngữ, tên mã, đường dẫn

---

## 1. Tóm tắt 1 trang

**Bài toán.** Nhận diện cảm xúc từ câu nói tiếng Việt (4 lớp: vui, buồn, trung tính, giận) bằng LLM.
- LLM nhận **lời** (từ ASR) và **mô tả giọng bằng chữ**, ví dụ "cao độ cao, âm lượng rất cao, nói nhanh". Đây là cách SpeechCueLLM / VowelPrompt làm cho tiếng Anh (đề tài 2 của Thực).
- Điểm mới: tiếng Việt có **thanh điệu**. Cao độ (F0) vừa mang nghĩa từ vừa mang cảm xúc, nên các cách mô tả giọng thiết kế cho tiếng Anh có thể không còn đúng.

**Câu hỏi nghiên cứu.**
- **RQ1:** Khi đã train trên tiếng Việt, mô tả giọng có giúp LLM không, và giúp bao nhiêu so với tiếng Anh (IEMOCAP, cùng công thức)?
- **RQ2:** Thanh điệu có cản trở không? Trừ phần thanh khỏi cao độ, mô tả mịn hơn, hoặc đưa thẳng vector giọng vào thì có giúp hơn không?
- **RQ3:** Thông tin giọng nằm ở layer nào của LLM, và nút thắt ở đâu (đầu vào, bên trong hay đầu ra)?

**Đã có, chắc chắn** (2 seed, CI bootstrap theo nhóm, kiểm cả khi bỏ speaker 0):
1. **Giọng giúp, và vững.** Train LoRA trên ViSEC, thêm mô tả giọng: macro-F1 35,8 → 41,9, tức **+6,0 [+0,8; +8,2]**; bỏ speaker 0 vẫn +2,3. Nguồn: `results/P2/agg_final_2seed_greedy/`.
2. **Giọng quan trọng ở tiếng Việt hơn tiếng Anh khoảng 3 lần.** Cùng công thức, cùng cách tính: WF1 trung bình theo fold **+4,9** (ViSEC) so với **+1,5** (IEMOCAP); WF1 gộp **+7,2** so với **+2,5**. *(07/12 sửa: con số "+7,2 so với +1,5" dùng trước đây là so hai cách tính khác nhau; xem mục 4.2.)*
3. **Prompt tiếng Việt tốt nhất: 44,5** macro-F1, +2,6 so với prompt tiếng Anh, vững. Nhưng chỉ có lời cũng tăng +5,7, nên cái lợi chủ yếu đến từ việc LLM hiểu hướng dẫn tiếng Việt.
4. **Phát hiện đặc thù tiếng Việt (G2):** làm phẳng F0, cách chuẩn để "tắt" kênh giọng ở tiếng Anh, **phá luôn lời** ở tiếng Việt. 14,8% lỗi ASR chỉ đổi thanh (đối chứng 0,13%), 62,8% bị đổi về thanh ngang.
5. **Chẩn đoán nút thắt:** đặc trưng giọng có thông tin, nhưng *viết thành chữ* thì LLM không dùng thêm được (mô tả mịn +0,3, không khác; ngoài LLM 9 đặc trưng hơn 5 đặc trưng +1,05 có ý nghĩa).
6. **(Lượt 3) Đưa thẳng vector giọng vào LLM là kết quả âm:** vector thay chữ (TV) **−6,2 [−8,3; −1,8]**; chữ + vector (TPV) **−2,8 [−4,3; −1,4]** so với TP. Mô hình vẫn dùng vector (tráo vector −12), nên LLM dùng mô tả chữ tốt hơn vector khi dữ liệu ít. Nguồn: `results/P2/agg_round3_final_2seed_greedy/`.
7. **(Lượt 3) Sửa lệch token nhãn:** đích `<answer> {nhãn}</answer>` (có dấu cách, TPsp) xoá khoảng cách giữa chấm điểm và sinh chữ (3,7 → 0,0), F1 `sad` 23,8 → 40,2; macro-F1 **46,0**, +4,2 [+1,6; +5,5] so với TP, vững. Lợi chủ yếu do giải mã (chỉ lời cũng +5,3).
8. **(Lượt 3) Mổ layer sau train (L3):** thông tin giọng trong biểu diễn ở L32 **không** mạnh hơn adapter chưa train (TP +0,3, TPvi +0,1; CI chứa 0) → lợi của train nằm ở cách ánh xạ ra nhãn.
9. **(Lượt 3) Đổi mô hình nền sang Qwen2.5-7B:** 43,8, không khác TP (+1,95 [−0,84; +3,42]); chỉ lời tăng +5,37 (vững), nhưng phần giọng thêm vào khi bỏ speaker 0 chỉ +0,11. Nguồn: `results/P2/agg_round3_qwen_pred_greedy/`.

**⚠️ Phát hiện mới 09/12 tối (chẩn đoán trên preds sẵn có, `docs/layers/CHAN_DOAN_LOI_2026-12-09.md`):**
- Mô hình dồn câu vui/buồn về "trung tính". Hiệu chỉnh 20 tham số học trên val: TP 41,87 → 46,25.
- **Sau hiệu chỉnh, TPvi − TP chỉ +0,55 và TPsp − TP 0,00 (không khác).** Lợi của hai "cải tiến" chủ yếu là sửa lệch giải mã.
- **Giọng giúp thật và vững:** TP − T +6,76 [+2,75; +8,44], bỏ speaker 0 +4,29. Qwen2.5 hơn TP +1,27 [+0,44; +3,02].
- 9 đặc trưng câu đã được dùng hết (trần khoảng 46–47). → Đường lối mới: `docs/DUONG_LOI_MOI_2026-12-09.md` (P4: embedding SSL ghép muộn, khoảng 1 giờ GPU).

**Không ra (đã chốt, sẽ ghi trung thực):**
- trừ thanh ở mức câu;
- căn chỉnh âm tiết để trừ thanh ở mức âm tiết (không đạt ngưỡng);
- mô tả mịn;
- train tiếp adapter tiếng Anh của Thực ("LoRA ít");
- đưa vector giọng vào thẳng LLM (TV, TPV: kém hơn mô tả chữ; TV còn chỉ ngang mô hình chỉ đọc lời, −0,22);
- đổi mô hình nền sang Qwen2.5 (không khác).

**Lỗ hổng lớn nhất (đánh giá 09/12, `docs/DANH_GIA_TONG_THE_2026-12-09.md`):** chưa có mốc mạnh ngoài LLM. Logistic trên 9 đặc trưng giọng đạt 38,7, đã hơn LLM chỉ lời (35,84) (`results/P2/runs_r3/TPV_s7/build_report.txt`). Kế hoạch bổ sung ở mục 9.

**Đóng góp dự kiến:**
- (i) Benchmark đầu tiên cho "LLM + mô tả giọng" trên tiếng Việt, đặt cạnh tiếng Anh cùng công thức.
- (ii) Bằng chứng thanh điệu làm sai lệch phép đo vai trò của giọng (G2).
- (iii) Chẩn đoán "chữ là nút thắt", kèm mổ layer.
- (iv) Hai cải tiến đơn giản, vững: prompt tiếng Việt (TPvi) và nhãn có dấu cách sửa lệch token (TPsp); cùng kết quả âm có kiểm soát cho vector giọng (TV/TPV). *(Lượt 3: TPV không có lợi, nên bài theo hướng benchmark + phân tích.)*

**Nơi nộp:** **Interspeech 2027, hạn 09/02/2027.** ISCA ghi Interspeech được index ở Scopus. Dự phòng: O-COCOSDA / SoICT / KSE / RIVF 2027, hoặc tạp chí Scopus. Nguồn: `docs/DINH_HUONG_PAPER_2026-12-05.md` mục 8.

---

## 2. Dòng thời gian (từ đầu đến nay)

Mốc lấy từ `WORKLOG.md`, `git log`, và harness chung của lab.

**Bối cảnh trước đề tài 3** (nguồn: `lab cô quý/WORKLOG.md`, `HANDOFF.md`, `đề tài 2/`, do agent phụ đọc lại ngày 07/12):

| Ngày | Sự kiện | Nguồn |
|---|---|---|
| 25–28/10/2026 | Rà 14 paper; nhận tài liệu VowelPrompt + mốc so của Thực | `đề tài 2/RUT_TRICH_PAPER_VA_DANH_GIA_2025_2026.md` |
| 29–30/10 | Trình bày cô; nhận dữ liệu IEMOCAP của Thực; chạy E0–E8 trên IEMOCAP (E8: "chữ đánh lừa", kết quả âm) | `lab cô quý/WORKLOG.md`, `đề tài 2/VAD_IEMOCAP/` |
| 05/11 | E14: mô tả giọng 5 mức có mất thông tin không (commit `79d6fa7`, `70c8dca`) | `đề tài 2/VAD_IEMOCAP/outputs/e14_log.txt` |
| 06/11 | Gặp cô; báo cáo phần của Trí trên IEMOCAP | `đề tài 2/VAD_IEMOCAP/BAO_CAO_PHAN_TRI_2026-11-06.md` |
| 13–14/11 | Thực đưa đề cương (`decuong.tex`); kiểm toán và xác nhận số 5 fold | `đề tài 2/decuongnghiencu/` |
| Trước 03/12 (không có biên bản) | Cô góp ý "invest trên tiếng Việt" sau buổi Thực trình bày | `lab cô quý/notes/huong_tieng_viet.md` |
| 03/12 | Soạn đề xuất hướng tiếng Việt (G1–G3, V0–V3) | như trên; `docs/vietnamese/00_DE_XUAT_HUONG_TIENG_VIET.md` |

**Đề tài 3 (repo này):**

| Ngày | Mốc | Commit |
|---|---|---|
| 04/12 | V0–V2 (G2 ủng hộ mạnh); L1 mổ layer; P0/I1 code; gom thành repo | `ddb8498` (18:02), `3f412ed` (18:19) |
| 05/12 | P0a–c; định hướng lại paper (cần bảng train); P0 + I3 xong; định hướng Scopus; code train | `54eacb6`, `dc5b82c` (06/12 17:52) |
| 06/12 | P2 seed 42 (giọng giúp); sửa cách giải mã (`sad`); đợt 2 (TPvi, I2, căn chỉnh CTC, TPinit) | `3fe5452`, `80eaa66` (07/12 00:27) |
| 07/12 | ALIGN không đạt → dừng nhánh âm tiết; P2 chốt 2 seed; đợt 3 (PREREG_P3); lượt 2 chốt 2 seed | `4b55c13`, `fd0b1c5`, `955c329` (17:30) |

**Đề tài 3 sinh ra từ đâu:** đề cương của Thực có RQ4/H4 ("thăm dò": ngôn ngữ thanh điệu) và thí nghiệm E4 trên ViSEC (`đề tài 2/decuongnghiencu/decuong.tex`). Sau góp ý của cô, phần này được tách thành một hướng riêng, đưa tiếng Việt thành trục chính.


### Giai đoạn A — Bằng chứng nền về tiếng Việt (03–04/12/2026)

| | |
|---|---|
| **Giả thuyết** | G1: phần F0 do thanh tạo ra có mang cảm xúc ("đếm trùng lời"). G2: làm phẳng F0 phá lời tiếng Việt theo đúng kiểu thanh điệu. G3: phương ngữ điều tiết hai hiệu ứng trên |
| **Đã làm** | V0 kiểm ViSEC; V1a chép lời bằng PhoWhisper-medium (Kaggle; hỏng 3 lần do lỗi code, lần 4 thành công); V1b phân tích thanh–F0 (G1); V2 làm phẳng F0 → ASR lại (G2) |
| **Kết quả** | **G2 được ủng hộ mạnh:** SylER 38,3%; 14,8% [12,9; 19,7] lỗi chỉ đổi thanh, so với 0,13% ở đối chứng xáo; 62,8% [57,2; 65,6] bị đổi về thanh ngang. **G1 không đạt** quy tắc khoá trước ((b) − dummy = +2,5 [−0,3; +4,8]). Nguồn: `docs/vietnamese/02_KET_QUA_V1_V2_2026-12-04.md` |
| **Chốt / bỏ** | Chốt G2 làm động cơ của bài. Bỏ G1 làm trục chính (là kết quả âm có kiểm soát) |

### Giai đoạn B — Mổ layer, giữ nguyên adapter tiếng Anh, chạy zero-shot trên tiếng Việt (04–05/12)

| | |
|---|---|
| **Giả thuyết** (PREREG_L1) | H1: giọng làm biểu diễn tốt hơn (TP > TPs). H2: thông tin giọng mất ở layer cuối. H3: mô hình đọc được dòng mô tả. H4: "biết mà không nói" (probe > đầu ra) |
| **Đã làm** | **L1:** LLaMA-3-8B + adapter SpeechCueLLM fold_5 của Thực (IEMOCAP), không train thêm; lưu 11 layer; probe theo layer. **P0:** 4 phép kiểm rẻ. **I1:** đặt mô tả trước lời. **I3:** trừ khuôn thanh khỏi cao độ |
| **Kết quả** | **L1:** H1 đạt (+3,05 / +3,14 / +2,82 ở L4/L16/L32), H2 không đạt (giọng không mất ở cuối), H3 đạt (R² 0,85), H4 đạt (+6,16). Chỉ có giọng thì probe 37,5 ≈ logistic trên 5 số (37,6), tức **nút thắt ở đầu vào** (`docs/layers/KET_QUA_L1_2026-12-04.md`). **P0:** LLM không hơn ghép thẳng lời + 5 số (P0a +1,18 @L32); hiệu chỉnh nhãn chỉ lấp 56% khoảng hở (P0b không đạt); **bỏ speaker 0 thì hiệu giọng không vững** (P0d). **I1:** −0,44, không đạt. **I3:** ngoài LLM +1,10 [+0,03; +2,24] đạt; trong LLM không đạt (`docs/layers/KET_QUA_P0_I1_I3_2026-12-05.md`) |
| **Chốt / bỏ** | Zero-shot không đủ cho bài → **phải train trên tiếng Việt**. Giữ L1/P0 làm phần phân tích |

### Giai đoạn C — Train LoRA trên ViSEC: bảng chính (05–07/12)

| | |
|---|---|
| **Giả thuyết** (PREREG_P2) | P2-a: giọng giúp khi đã train. P2-c: trừ thanh mức câu giúp hơn |
| **Đã làm** | QLoRA LLaMA-3-8B theo công thức của Thực, 5 fold, 3 cấu hình (T, TP, TPI3), 2 seed (42, 7), 3 tài khoản Kaggle |
| **Kết quả** | T 35,84 · TP 41,87 · TPI3 42,24. **P2-a +6,03 [+0,79; +8,23], vững** (bỏ speaker 0 +2,34 [+0,30; +4,22]). P2-b (tráo mô tả) +12,11. **P2-c +0,37, không khác**. Nguồn: `docs/layers/KET_QUA_P2_2026-12-06.md` mục 7 |
| **Chốt / bỏ** | Chốt bảng chính. Bỏ trừ thanh mức câu |

### Giai đoạn D — Đợt 2: cải tiến đầu vào (06–07/12)

| | |
|---|---|
| **Giả thuyết** (PREREG_P2B, P2C, ALIGN) | P2B-a: prompt tiếng Việt tốt hơn. P2B-c: mô tả mịn (9 đặc trưng) tốt hơn. P2C-a: train tiếp adapter của Thực ("LoRA ít") tốt hơn LoRA mới. ALIGN: căn chỉnh âm tiết đủ tốt để trừ thanh mức âm tiết |
| **Kết quả** | **TPvi 44,48, +2,61 [+0,40; +3,76], vững** (bỏ speaker 0 +1,37 [+0,07; +2,59]); chỉ lời cũng +5,71. **TPI2 +0,26, không khác** (dù ngoài LLM 9 đặc trưng hơn 5 đặc trưng +1,05 [+0,28; +2,64]). **TPinit +0,82, không khác**. **ALIGN không đạt:** R²(thanh) độ dốc F0 âm tiết PhoWhisper 0,007 / CTC base 0,041 / CTC large 0,025, so với ngưỡng 0,10. Nguồn: `docs/layers/KET_QUA_P2B_P2C_2026-12-07.md`, `docs/layers/KET_QUA_ALIGN_TPinit_2026-12-07.md` |
| **Chốt / bỏ** | Chốt TPvi là hàng tốt nhất. Bỏ: mô tả mịn, LoRA ít, nhánh âm tiết (ghi vào hạn chế: `docs/HAN_CHE_BAI.md`) |

### Giai đoạn E — Đợt 3 (PREREG_P3, 07/12 → nay)

| | |
|---|---|
| **Giả thuyết** | P3-c (chính): thêm **vector giọng** (9 đặc trưng → MLP → 4 token nhúng) cạnh mô tả chữ thì tốt hơn TP. P3-b: vector thay chữ. P3-d: sau train, thông tin giọng trong biểu diễn mạnh hơn zero-shot (L3). P3-e: nhãn có dấu cách sửa lệch "sad". P3-f: Qwen2.5 |
| **Đã làm** | Code + kiểm local (phép thử tổng hợp: vector được dùng: 38,5 so với 17,5 khi tráo); 27 notebook; lộ trình 3 tài khoản |
| **Kết quả** | TPV −2,79 (không có lợi), TV −6,24 (vector kém hơn chữ), L3 không khác, TPsp sửa được lệch (46,0), TPqwen không khác (43,8). Chi tiết `docs/layers/KET_QUA_P3_2026-12-08.md` |

---

## 3. Sơ đồ pipeline

### 3.1 Mermaid

```mermaid
flowchart LR
  A["Audio ViSEC<br/>4.999 câu, 16 kHz"] --> B["ASR PhoWhisper-medium<br/>→ lời"]
  A --> F["Praat: F0, cường độ, tốc độ<br/>+ khoảng F0, F0 cuối câu, HNR, tỉ lệ hữu thanh"]
  B --> C["Căn chỉnh âm tiết CTC<br/>wav2vec2 tiếng Việt<br/>(ALIGN: không đạt → dừng)"]
  C -. "chỉ cho I3/TPI3ctc" .-> F
  F --> Z["Chuẩn hoá z theo người nói<br/>→ 5 mức"]
  Z --> D1["Mô tả chữ<br/>5 đặc trưng (TP) / 9 đặc trưng (TPI2)<br/>EN hoặc VI (TPvi)"]
  Z --> D2["Vector giọng 9 z<br/>→ MLP → 4 token nhúng<br/>(TV, TPV)"]
  B --> P["Prompt builder<br/>T / TP / TPs / P / TPI3 / TPvi / TPI2 / TV / TPV"]
  D1 --> P
  D2 --> P
  P --> L["LLM: LLaMA-3-8B + LoRA r16 (QLoRA 4-bit)<br/>hoặc Qwen2.5-7B (TPqwen)"]
  L --> O["Nhãn: happy / sad / neutral / angry"]
  O --> S["Chấm điểm: greedy dựng lại từ điểm nhãn<br/>(+ answer_space ở TPsp)<br/>macro-F1, WF1, CI bootstrap theo nhóm"]
  L -. "mổ layer (L1, L3)" .-> R["Probe theo layer<br/>0 → 32"]
```

### 3.2 Bản ASCII (dự phòng)

```
 Audio ViSEC (4.999 câu)
   │
   ├──► PhoWhisper-medium ──► LỜI ───────────────────────────────┐
   │                            └──► CTC wav2vec2 (ALIGN) ✗ dừng  │
   │                                                              ▼
   └──► Praat: F0 · cường độ · tốc độ (+4 đặc trưng mới)      PROMPT BUILDER
          │                                                   T  : lời + "không có mô tả"
          ▼                                                   TP : lời + mô tả giọng của câu
        z theo người nói ─► 5 mức ─► MÔ TẢ CHỮ (EN/VI) ──────► TPs: lời + mô tả của câu khác
          │                                                   P  : "…" + mô tả
          └──► vector 9 z ─► MLP ─► 4 token nhúng ────────────► TV / TPV (đợt 3)
                                                                  │
                                                                  ▼
                                       LLaMA-3-8B + LoRA r16 (QLoRA) | Qwen2.5-7B
                                         │                         │
                                         │ (mổ 11 layer: L1, L3)   ▼
                                         ▼                   <answer> nhãn </answer>
                                  probe theo layer                 │
                                                                   ▼
                                         chấm điểm: greedy dựng từ điểm nhãn,
                                         macro-F1 / WF1, CI bootstrap theo nhóm, bỏ speaker 0
```

**Code tương ứng:**
- ASR: `src/visec/v1a_*`.
- Căn chỉnh: `src/visec/v1d_ctc_align.py`.
- Đặc trưng + prompt: `src/layers/l1_build_inputs.py`.
- Train + chấm điểm: `src/train/sft_lora.py`.
- Gộp 5 fold + CI: `src/train/aggregate.py`.
- Mổ layer: `src/layers/l1_dump_hidden.py`, `l1_probe.py`, `p0_checks.py`, `l3_trained_layers.py`.

---

## 4. Dữ liệu

### 4.1 ViSEC (dữ liệu chính)

| Mục | Giá trị | Nguồn |
|---|---|---|
| Nguồn | Bản sao HuggingFace `Vinh727/HusTep_ViSEC`, file parquet (kiểm sha256 trong mọi notebook) | `notebooks/make_notebook_train.py` |
| Kích thước gốc | 5.280 câu, 147 người nói, 16 kHz, trung bình 2,17 s (trung vị 1,94 s), tổng 3,18 giờ | `results/visec_v0_v2/v0_report.txt` |
| Nhãn gốc | neutral 1.507 · angry 1.466 · happy 1.228 · sad 1.079 | như trên |
| Vùng miền (gốc) | Nam 3.618 · Bắc 1.336 · **Trung 326** (angry 25, sad 15) | như trên |
| Giới (gốc) | nữ 3.675 · nam 1.605 | như trên |
| Sau làm sạch (V1) | **4.999 câu**, 145 nhóm, 147 người nói; neutral 1.505 · angry 1.465 · sad 1.056 · happy 973 | `results/visec_v0_v2/v1_folds.csv` |
| Chia fold | 5 fold StratifiedGroupKFold. Kích thước 2.217 / 693 / 694 / 700 / 695. **Fold 0 = toàn bộ speaker 0** | như trên |
| Train / val / test | Test fold k, val fold k+1, train 3 fold còn lại (giống Thực) | `docs/layers/PREREG_P2.md` |
| Lời | ASR PhoWhisper-medium, không có lời chuẩn; trung vị 8 âm tiết/câu; 4.917/4.999 lời khác nhau (không phải câu kịch bản) | `docs/vietnamese/02_KET_QUA_V1_V2_2026-12-04.md`, WORKLOG 06/12 |

**Bảy vấn đề của ViSEC** (V0, `docs/vietnamese/01_VISEC_7_DIEM_VA_TRIEN_KHAI.md`):
1. cột `index` không duy nhất (4.755 giá trị cho 5.280 dòng);
2. **speaker 0 có 2.217 câu, khoảng 42–44%**;
3. 555 dòng audio trùng hệt, thuộc 277 nhóm;
4. miền Trung rất ít;
5. 35/147 người nói chỉ có một cảm xúc;
6. 237 câu bị clip;
7. độ lệch chuẩn F0 miền Bắc cao hơn miền Nam (mô tả, chưa kiểm định).

**Tiền xử lý:**
- làm sạch lời (bỏ `unk`, đuôi ảo giác);
- 5 đặc trưng câu kiểu Praat theo notebook v3 của Thực (F0 trung bình/độ lệch, cường độ trung bình/độ lệch, tốc độ = âm tiết/khoảng hữu thanh);
- 4 đặc trưng mới cho I2 (khoảng F0 p90 − p10, độ dốc F0 cuối câu, tỉ lệ hữu thanh, HNR);
- chuẩn hoá z theo người nói, rồi chia 5 mức theo phân vị trên toàn bộ dữ liệu (không dùng nhãn).
- Nguồn: `src/layers/l1_build_inputs.py`.

**Các vấn đề kỹ thuật đã gặp với dữ liệu / nhãn:**
- **Nhãn `sad` bị LLaMA-3 tách thành `>s` + `ad`**, khác nhánh với 3 nhãn còn lại (đi qua `>`). Hệ quả:
  - sinh chữ greedy đoán `sad` quá ít;
  - F1 của `sad` khoảng 22 theo greedy, so với khoảng 42 khi chấm điểm (`docs/layers/KET_QUA_P2_2026-12-06.md` mục 5).
  - Cách xử lý: báo greedy làm số chính; thử `answer_space` (lượt 3).
- **Speaker 0 chiếm trọn fold 0:** bỏ speaker 0 làm fold 0 rỗng; từng làm hỏng P0d, đã sửa.
- **Mốc thời gian âm tiết của PhoWhisper không khớp âm tiết thật** (V1c: R²(thanh) độ dốc 0,007).

### 4.2 IEMOCAP (mốc tiếng Anh, của Thực)

| Mục | Giá trị | Nguồn |
|---|---|---|
| Dữ liệu | IEMOCAP, 5 lớp (happy, sad, neutral, angry, excited), 5 session; tổng 5.531 câu test qua 5 fold (S1 1.085, S2 1.023, S3 1.151, S4 1.031, S5 1.241), 151 hội thoại | `đề tài 2/decuongnghiencu/VA_DE_CUONG_5FOLD_2026-11-13.md` |
| Chia fold | Leave-one-session-out: test 1 session, val 1, train 3 | WORKLOG 05/12 chiều (Drive `NCKH]` của Thực) |
| Mô hình | LLaMA-3-8B-Instruct + LoRA r16, α32; 1 epoch; lr 2e-4; MAX_LEN 1.024; 12 lượt ngữ cảnh; seed 42 | `đề tài 2/VAD_IEMOCAP/BAO_CAO_PHAN_TRI_2026-11-06.md`; Drive `NCKH]` |
| Ngữ cảnh | IEMOCAP có hội thoại (12 lượt trước); ViSEC là câu đơn, không có ngữ cảnh | — |

**Hai bộ số IEMOCAP** (cùng công thức, khác lần chạy; **phải nói rõ là dùng bộ nào**):

| Bộ số | Cách tính | Text (R1) | SpeechCue | VowelPrompt | InstructERC | Giọng thêm (SpeechCue − Text) |
|---|---|---|---|---|---|---|
| (a) Drive `NCKH]`, chạy A100 ngày 28/11 | WF1 **trung bình theo fold** | 75,87 ± 3,91 | 77,38 ± 3,88 | 77,67 ± 3,03 | 76,88 ± 3,77 | **+1,51** |
| (b) Đề tài 2, `outputs/per_fold_recomputed.csv` | WF1 **gộp 5.531 câu** | 76,11 | 78,63 | 76,92 | 77,46 | **+2,52** (macro-F1 +2,64 [+1,46; +3,85]) |

Nguồn (a): WORKLOG 05/12 chiều. Nguồn (b): `đề tài 2/decuongnghiencu/outputs/per_fold_recomputed.csv`, `VA_DE_CUONG_5FOLD_2026-11-13.md`.

**Phải so cùng cách tính** (07/12 rà lại và sửa: trước đây "+7,2 so với +1,5" là so hai đại lượng khác loại):

| | Giọng thêm, WF1 trung bình theo fold | Giọng thêm, WF1 gộp |
|---|---|---|
| ViSEC (Trí, 2 seed) | **+4,90** (38,21 → 43,11) | **+7,21** (36,90 → 44,11) |
| IEMOCAP (Thực) | +1,51 (bộ a) | +2,52 (bộ b) |

Nguồn ViSEC: `results/P2/agg_final_2seed_greedy/main_table.csv`.

→ Giọng giúp ở tiếng Việt khoảng **gấp 3 lần** tiếng Anh, bất kể tính theo cách nào. Khác biệt về thiết lập phải ghi rõ trong bài: 5 so với 4 lớp, có so với không có ngữ cảnh hội thoại, A100 so với QLoRA trên T4.

**Các probe liên quan trên IEMOCAP (phần của Trí trong đề tài 2):**
- **E8** ("chữ đánh lừa"): ở 70 câu S5 trùng lời nhưng khác cảm xúc, R1 chỉ đúng 25,7%; bộ phân xử hậu xử lý không sửa được đầu ra. Kết quả âm (`đề tài 2/VAD_IEMOCAP/outputs/e8_log.txt`).
- **E14** (nút thắt mô tả 5 mức): trên S5, mô tả 25 chiều cho macro-F1 0,369, so với 17 đặc trưng liên tục 0,401. Kết luận lúc đó: "mô tả mang đủ thông tin, LLM là chỗ không khai thác" (`đề tài 2/VAD_IEMOCAP/outputs/e14_log.txt`).
- E14 là tiền thân của chẩn đoán "chữ là nút thắt" ở tiếng Việt (P0a, P2B-c/e).
- **S5** là Session 5 của IEMOCAP (fold test), không phải một probe. Commit `70c8dca` tách "S5 đầy đủ" (1.241 câu) với "phần S5 có đủ đặc trưng cho E8" (1.229 câu).


---

## 5. Bảng các phương pháp / biến thể

Số = greedy macro-F1 gộp 5 fold. "2s" là trung bình 2 seed (42, 7). Hiệu so với TP (2s) = 41,87 nếu không ghi khác.

| Mã | Ý tưởng | Input khác gì | Giả thuyết | Trạng thái | Kết quả chính | Nguồn |
|---|---|---|---|---|---|---|
| **V2 (G2)** | Làm phẳng F0 → ASR lại | audio đã làm phẳng | Bỏ cao độ phá lời theo thanh | XONG | 14,8% lỗi chỉ đổi thanh (đối chứng 0,13%); 62,8% về thanh ngang | `docs/vietnamese/02_…` |
| V1b (G1) | Phần F0 do thanh mang cảm xúc? | thống kê F0 | "đếm trùng lời" | XONG, không đạt | (b) − dummy +2,5 [−0,3; +4,8] | như trên |
| **L1** | Mổ 11 layer, adapter tiếng Anh giữ nguyên | T/TP/TPs/P, zero-shot | H1–H4 | XONG | H1 đạt (+2,8 đến +3,1), H2 không đạt, H3 R² 0,85, H4 +6,16 | `docs/layers/KET_QUA_L1_…` |
| P0a–d | Kiểm rẻ trên layer đã lưu | — | LLM tích hợp? lệch nhãn? hạng thấp? bỏ speaker 0? | XONG | không hơn ghép thẳng; lấp 56%; r64; không vững khi bỏ speaker 0 | `docs/layers/KET_QUA_P0_I1_I3_…` |
| I1 | Mô tả đặt trước lời | `--format desc_first` | Token lời "thấy" giọng | XONG, không đạt | −0,44 | như trên |
| I3 (zero-shot) | Trừ khuôn thanh khỏi pitch | `--pitch tone_residual` | Bớt nhiễu thanh | XONG | ngoài LLM +1,10 (đạt); trong LLM −0,07 | như trên |
| **T** | Chỉ lời (Text-SFT) | không mô tả | mốc | XONG (2s) | **35,84** | `results/P2/agg_final_2seed_greedy/` |
| **TP** | Lời + mô tả 5 mức (SpeechCue) | mô tả EN | P2-a | XONG (2s) | **41,87**; so với T **+6,03 [+0,79; +8,23]**, bỏ speaker 0 +2,34 | như trên |
| TPs | (đối chứng) tráo mô tả | mô tả của câu khác cảm xúc | mô hình dùng nội dung? | XONG (2s) | 29,76; TP − TPs +12,11 | như trên |
| TPI3 | Trừ thanh mức câu | pitch phần dư | P2-c | XONG (2s), không khác | 42,24; +0,37 [−0,55; +1,79] | như trên |
| **TPvi** | Prompt + mô tả tiếng Việt | `--lang vi` | P2B-a | XONG (2s), **tốt hơn** | **44,48**; **+2,61 [+0,40; +3,76]**, bỏ speaker 0 +1,37 | `results/P2/agg_round2_final_2seed_greedy/` |
| TPI2 | Mô tả mịn 9 đặc trưng | `--desc rich` | P2B-c | XONG (2s), không khác | 42,13; +0,26 [−0,82; +0,78] | như trên |
| TPinit | "LoRA ít": train tiếp adapter của Thực | `--init_adapter` | P2C-a | XONG (2s), không khác | 42,69; +0,82 [−0,25; +1,42] | như trên |
| ALIGN | Căn chỉnh âm tiết CTC | wav2vec2 base/large | R²(thanh) ≥ 0,10 | XONG, **không đạt** | 0,041 / 0,025 (PhoWhisper 0,007) | `docs/layers/KET_QUA_ALIGN_TPinit_…` |
| TPI3ctc | Trừ thanh mức âm tiết | mốc CTC | P2B-f | **BỎ** (ALIGN không đạt) | — | `docs/HAN_CHE_BAI.md` |
| **TPV** | Mô tả chữ + vector giọng | 9 z → MLP → 4 token | P3-c (chính) | XONG (2s), **kém hơn** | 39,08; **−2,79 [−4,32; −1,42]**, bỏ speaker 0 −2,95 | `results/P2/agg_round3_final_2seed_greedy/` |
| TV | Vector thay chữ | như trên, bỏ chữ | P3-b | XONG (2s), **kém hơn** | 35,62; −6,24 [−8,26; −1,75]; TV:TP − TV:TPs +11,97 | như trên |
| L3 | Mổ layer adapter đã train (TP, TPvi) | adapter P2 | P3-d | XONG, không đạt | L32 hiệu của hiệu: TP +0,34 [−2,34; +2,00]; TPvi +0,10 [−2,51; +1,22] | `results/L3/{TP,TPvi}/` |
| **TPsp** | Nhãn có dấu cách | `--answer_space` | P3-e | XONG (2s), **sửa được lệch** | **46,01**; chấm điểm − greedy 0,00 (TP 3,70); F1 sad 23,8 → 40,2; +4,15 [+1,57; +5,47] so với TP | `results/P2/agg_round3_final_2seed_greedy/` |
| TPqwen | Mô hình nền Qwen2.5-7B | `--base Qwen…` | P3-f | XONG (2s), không khác | 43,82; +1,95 [−0,84; +3,42]; chỉ lời +5,37 (vững) | `results/P2/agg_round3_qwen_pred_greedy/` |
| B1–B4 | Mốc mạnh ngoài LLM: ghép muộn, SSL âm thanh, PhoBERT | ngoài LLM | (ROADMAP) | KẾ HOẠCH | — | `ROADMAP.md` mục 2 |
| TPspvi | Nhãn có dấu cách + prompt tiếng Việt | `--lang vi --answer_space` | P4-a (cần PREREG_P4) | ĐỀ XUẤT, chờ quyết | — | như trên |
| TPviinit | TPvi + adapter Thực | `--lang vi` + init | P3-a | **HOÃN** (TPinit không giúp) | — | `docs/layers/KET_QUA_P2B_P2C_…` mục 4 |

---

## 6. Cách điều tra

### 6.1 Thiết kế đối chứng (ablation) dùng xuyên suốt
- **4 điều kiện** trên cùng mô hình, cùng câu, chỉ đổi phần giọng trong prompt:
  - **T** (không mô tả);
  - **TP** (mô tả đúng);
  - **TPs** (mô tả của câu khác cảm xúc, ưu tiên cùng người nói);
  - **P** (che lời).
- **TP − T** = giọng giúp bao nhiêu. **TP − TPs** = mô hình có dùng *nội dung* mô tả không, hay chỉ vì prompt dài thêm một dòng.
- Không đo vai trò của giọng bằng cách làm phẳng F0, vì G2 cho thấy ở tiếng Việt cách đó phá luôn lời.

### 6.2 Mổ layer và probe
- **L1:** lưu 11 layer (0 → 32) ở token quyết định, ở lời, và ở dòng mô tả; probe logistic cân lớp; logit lens; giải mã ngược 5 đặc trưng (H3). Nguồn: `results/L1/report.txt`.
- **P0:**
  - ghép thẳng [T ⊕ z] (LLM có tích hợp thêm gì không);
  - hiệu chỉnh lệch nhãn affine;
  - probe hạng thấp (PCA r4 → r64);
  - bỏ speaker 0.
- **L3 (lượt 3):** mổ layer trên adapter đã train. Mỗi fold k: probe học trên fold k+1, đoán fold k, cả hai đều chưa được adapter thấy. So với adapter chưa train.

### 6.3 Kiểm độ vững
- **2 seed** cho mọi hàng của bảng chính. Kết luận chỉ dựa trên trung bình 2 seed (quy tắc khoá trước).
- **Bỏ speaker 0** cho mọi phép so.
- **CI 95% bootstrap theo nhóm** (2.000 lần, 145 nhóm).
- **Quy tắc khoá trước (PREREG)** cho từng bước, viết **trước** khi chạy, có bảng "đọc kết quả". Các hàng thêm sau khi đã xem số được ghi rõ là thí nghiệm theo sau.

### 6.4 Lỗi / bẫy đã phát hiện và cách sửa

| Lỗi / bẫy | Phát hiện thế nào | Sửa / bài học | Nguồn |
|---|---|---|---|
| **Seed 42 thổi phồng hiệu ứng** | Seed 7: TPvi +0,94 (s42 +3,92), TPinit +0,43 (s42 +2,24), TPI2 −0,68 (s42 +1,83) | Chỉ kết luận trên 2 seed | `docs/layers/KET_QUA_P2B_P2C_2026-12-07.md` |
| Nhãn `sad` = `>s` | gen_check chỉ 88% < 90% | Greedy dựng lại từ điểm (khớp sinh chữ 239/240); thử `answer_space` | `docs/layers/KET_QUA_P2_2026-12-06.md` mục 1 |
| Fold 0 = speaker 0 → P0d hỏng (mảng rỗng) | Kaggle báo `ValueError: zero-size array` | Lặp trên các fold có mặt; kiểm tí hon cả khi không có `--quick` | WORKLOG 04/12 tối |
| Model căn chỉnh large nạp thiếu khối `feature_transform` | R² 0,000, log-prob/khung −4,36; greedy ra chữ vô nghĩa | Dựng lại khối; thêm chốt chặn log-prob > −1,5; lần hỏng không tính | `docs/layers/PREREG_ALIGN.md` (mục "Sai lệch") |
| `pyctcdecode` thiếu trên Kaggle | Bước chạy thử 8 câu DỪNG ở giây 56 | Dùng `Wav2Vec2Processor` | WORKLOG 07/12 trưa |
| Thử 8 câu quá lạc quan | ALIGN 8 câu 0,28 → toàn bộ 0,041 | Ngưỡng khoá trước, không hạ | như trên |
| IPython thay `$x` trong dòng `!` | Thư mục điểm nhãn trong zip rỗng | Chép bằng Python | WORKLOG 05/12 tối |
| PhoWhisper OOM, dict bị pipeline sửa, biến `gc` trùng tên | 3 lần Kaggle hỏng | Batch 1 (3,93 GiB/câu); chạy thử trên CPU trước | WORKLOG 03–04/12 |
| Kiểm "loss giảm" so với 1 batch nhiễu | TPinit fold 2 | Đổi sang so TB 10 bước đầu với 10 bước cuối (PREREG_P3) | WORKLOG 07/12 |
| Mô hình tí hon chỉ-LoRA không học được | Loss chỉ 11,76 → 11,34 | Chứng minh là giới hạn của mô hình; thêm cờ chỉ để kiểm | WORKLOG 05/12 tối |

---

## 7. Kết quả hiện có

### 7.1 Bảng chính (train trên ViSEC, greedy, trung bình 2 seed)

| Cấu hình | Test chỉ lời (T) | Test lời + giọng (TP) | Test tráo (TPs) | WF1 (TP) |
|---|---|---|---|---|
| T | 35,84 | — | — | 36,90 (T) |
| TP | 34,29 | **41,87** | 29,76 | 44,11 |
| TPI3 | 36,78 | 42,24 | 29,46 | 44,54 |
| TPI2 | 36,09 | 42,13 | 29,45 | 44,32 |
| TPinit | 36,87 | 42,69 | 30,82 | 44,98 |
| **TPvi** | **40,00** | **44,48** | 31,84 | **46,48** |
| TV (lượt 3) | 28,23 | 35,62 | 23,66 | 38,73 |
| TPV (lượt 3) | 32,74 | 39,08 | 26,93 | 41,95 |
| **TPsp** (lượt 3) | 39,54 | **46,01** | 33,79 | **47,47** |
| TPqwen (lượt 3) | 39,66 | 43,82 | 33,66 | 45,78 |

Nguồn: `results/P2/agg_final_2seed_greedy/main_table.csv`, `results/P2/agg_round2_final_2seed_greedy/main_table.csv`, `results/P2/agg_round3_final_2seed_greedy/main_table.csv`, `results/P2/agg_round3_qwen_pred_greedy/main_table.csv`. Với TV/TPV, "TPs" là tráo cả mô tả lẫn vector của câu khác.

**Lượt 3 theo PREREG_P3** (`docs/layers/KET_QUA_P3_2026-12-08.md`):

| Mã | Phép đo | Hiệu [CI 95%] | Bỏ speaker 0 | Kết luận |
|---|---|---|---|---|
| P3-c (chính) | TPV − TP | −2,79 [−4,32; −1,42] | −2,95 [−4,84; −1,00] | không có lợi (kém hơn) |
| P3-b | TV − TP | −6,24 [−8,26; −1,75] | −4,17 [−6,84; −1,29] | vector kém hơn chữ |
| P3-d | L32: (TP − TPs) sau train − chưa train | TP +0,34; TPvi +0,10 (CI chứa 0) | — | không mạnh hơn |
| P3-e | chấm điểm − greedy; F1 `sad` | 0,00 (TP 3,70); +16,4 | — | sửa được lệch |
| P3-f (chỉ mô tả) | TPqwen − TP | +1,95 [−0,84; +3,42] | +0,52 [−1,42; +2,46] | không khác |
| (mô tả) | TV − T (chỉ lời) | −0,22 [−3,79; +1,05] | −1,83 [−4,28; +0,75] | vector một mình ngang chỉ lời |
| (mô tả) | TPV − TPvi | −5,41 [−6,69; −2,67] | −4,31 [−6,30; −1,86] | kém xa hàng tốt nhất lượt 2 |
| (mô tả, chọn sau) | TPsp − TPvi | +1,53 [+0,04; +2,64] | +1,28 [−0,31; +3,00] | không vững khi bỏ speaker 0 |

**Đặt cạnh tiếng Anh (WF1, cùng cách tính, xem mục 4.2):**

| | IEMOCAP, trung bình theo fold | ViSEC, trung bình theo fold | IEMOCAP, gộp | ViSEC, gộp |
|---|---|---|---|---|
| Chỉ lời | 75,87 | 38,21 | 76,11 | 36,90 |
| Lời + giọng | 77,38 | 43,11 | 78,63 | 44,11 |
| **Giọng thêm** | **+1,51** | **+4,90** | **+2,52** | **+7,21** (bỏ speaker 0: +2,64) |

### 7.2 Đã chắc (2 seed, CI > 0, giữ khi bỏ speaker 0)
- Giọng giúp: P2-a +6,03 (bỏ speaker 0 +2,34). Mức giúp lớn hơn tiếng Anh khoảng 3 lần, so cùng cách tính.
- Mô hình dùng nội dung mô tả: TP − TPs +12,1.
- Prompt tiếng Việt tốt hơn: +2,61 (bỏ speaker 0 +1,37).
- G2: làm phẳng F0 phá lời theo thanh.
- Kết quả âm (chắc): trừ thanh mức câu, mô tả mịn, LoRA ít đều **không khác**; vector giọng (TV, TPV) **kém hơn** mô tả chữ.
- Nhãn có dấu cách (TPsp) sửa lệch `sad` khi sinh chữ: +4,15 (bỏ speaker 0 +2,64).
- Căn chỉnh âm tiết **không đạt** ngưỡng.

### 7.3 Còn yếu / cần thêm
- **Hiệu giọng khi bỏ speaker 0 nhỏ hơn nhiều** (+2,3 so với +6,0): một phần hiệu ứng dựa vào speaker 0.
- **Lợi của TPvi chủ yếu nhờ hướng dẫn tiếng Việt** (chỉ lời cũng +5,7), không riêng phần giọng; TPvi: TP − T +4,48, CI chạm 0.
- **Dao động theo seed khoảng ±1,7 điểm**; chỉ có 2 seed.
- **Mức tuyệt đối thấp:** macro-F1 khoảng 45 trên 4 lớp (lời ASR ngắn; ViSEC khó).
- So với tiếng Anh: công thức giống, nhưng phần cứng/độ chính xác khác (QLoRA 4-bit trên T4 so với A100), số lớp khác (4 so với 5), ngữ cảnh khác (câu đơn so với hội thoại 12 lượt); số tiếng Anh là của Thực, có 2 bộ khác nhau (mục 4.2).
- **Lợi của TPsp chủ yếu do giải mã**: chỉ lời cũng +5,25 [+1,77; +6,98]; trong mô hình TPsp, TP − T +6,47 có CI chạm 0. TPsp là hàng cao nhất nhưng được chọn sau khi xem số.
- **Đổi sang Qwen2.5** (mạnh tiếng Việt hơn) thì chỉ lời tăng +5,4, nhưng phần giọng thêm vào gần như mất khi bỏ speaker 0 (+0,1). Hiệu ứng giọng phụ thuộc mô hình nền và speaker 0 → phải nói rõ trong bài.
- **Chưa có mốc chỉ dùng âm thanh** (mô hình SSL như wav2vec2/emotion2vec trên cùng 5 fold): reviewer gần như chắc chắn hỏi.

---

## 8. Đang làm gì lúc này (10/12/2026)

**Lượt 3 xong hết** (TV, TPV, TPsp, TPqwen × 2 seed; L3 cho TP, TPvi). Mọi run hợp lệ theo PREREG_P3; `prosody_projector.pt` của TV/TPV có trên Hugging Face. Chi tiết: `docs/layers/KET_QUA_P3_2026-12-08.md` (mục 6: Qwen; mục 7: phép so thêm 09/12).

**Quyết định theo PREREG_P3:** P3-c không có lợi, P3-b kém hơn → "LLM dùng chữ tốt hơn vector khi dữ liệu ít; kết quả âm" → không làm TPVvi; bài theo hướng **benchmark + phân tích**.

**Đánh giá tổng thể (09/12):** 3 câu hỏi nghiên cứu đã có câu trả lời (RQ1 đạt, có cảnh báo speaker 0; RQ2 kết quả âm rõ; RQ3 nút thắt ở đầu ra). Chưa đủ chuẩn bài hội nghị vì thiếu mốc mạnh ngoài LLM. Không rò rỉ fold (đã kiểm `v1_folds.csv`). Chi tiết: `docs/DANH_GIA_TONG_THE_2026-12-09.md`.

**Chẩn đoán 09/12 tối** (`docs/layers/CHAN_DOAN_LOI_2026-12-09.md`): sau hiệu chỉnh trên val, mọi cấu hình có giọng ≈ 45–47; TPvi, TPsp ≈ TP; giọng +6,76 (bỏ speaker 0 +4,29); Qwen +1,27. **Không có job nào đang chạy.** Việc tiếp: notebook `ssl_visec` (P4, `docs/layers/PREREG_P4.md`); **bỏ TPspvi**.

---

## 9. Bước tiếp theo đến lúc nộp (09/02/2027)

### 9.1 Lộ trình theo tuần (chi tiết, giờ GPU, lịch theo tài khoản: `ROADMAP.md`)

| Tuần | Việc | Ai |
|---|---|---|
| 10/12 | Báo cáo cô (slide `docs/SLIDE_BAO_CAO_2026-12-10.pdf`) | Trí |
| 10/12 – 11/12 | ✅ PREREG_P4 + code + notebook `ssl_visec` (đã kiểm local). Trí chạy `ssl_visec` (1 tài khoản, khoảng 1 giờ); Claude đọc bằng `ssl_fusion.py` | Trí chạy, Claude đọc |
| 12/12 – 14/12 | Nếu P4 qua: emotion2vec (tùy chọn), hình vui/buồn; không qua: chốt khung bài phân tích. PhoBERT (mốc chữ) nếu còn thời gian | Claude, Trí |
| 15/12 – 21/12 | Đọc kết quả; chốt bảng chính; hình; related work (ICASSP 2024 pitch-fusion, arXiv 2604.01711) | Trí, Claude |
| 22/12 – 04/01 | Nháp đủ 4 trang | Claude nháp, Trí sửa |
| 05/01 – 18/01 | **Cô và Thực đọc, góp ý**; sửa | Cô, Thực, Trí |
| 19/01 – 08/02 | Định dạng ISCA, kiểm lại hạn nộp; bản cuối | Trí |
| **09/02/2027** | **Nộp Interspeech 2027**; trượt thì nộp SoICT / KSE / RIVF 2027 | Trí |

### 9.2 Rủi ro

| Rủi ro | Mức | Phương án |
|---|---|---|
| Không có mốc mạnh ngoài LLM | **Cao** | B1–B3 trong tuần 10–14/12 |
| Speaker 0 chiếm 44% → hiệu ứng giọng phụ thuộc người nói | Cao | Báo mọi số cả bản bỏ speaker 0; biến thành phát hiện |
| Mức tuyệt đối thấp (46) | Vừa | Định vị bài là phân tích; đặt cạnh số đã công bố trên ViSEC |
| Giấy phép ViSEC chưa rõ | Vừa | Hỏi cô / tác giả ViSEC trước khi nộp |
| Nhiễu seed (±1,7), 2 seed | Vừa | Seed 3 cho các hàng chính (khoảng 9 giờ GPU) |
| Trùng hướng (pitch-fusion ViSEC, arXiv 2604.01711) | Vừa | Đọc kỹ trước khi viết related work |

### 9.3 Câu hỏi xin cô góp ý / quyết định (10/12)

1. **Nơi nộp:** chốt Interspeech 2027 (09/02/2027), trượt thì SoICT / KSE / RIVF 2027?
2. **Khung bài:** "benchmark + phân tích" với 5 đóng góp (G2; bẫy giải mã; mổ layer; benchmark cạnh IEMOCAP; kết quả âm có kiểm soát) có đủ để nộp không?
3. **Phần của Thực:** Thực đồng tác giả? Có cần chạy lại IEMOCAP bằng QLoRA 4-bit trên T4 để so công bằng không?
4. **Giấy phép ViSEC:** cô biết điều kiện công bố không, hay em liên hệ tác giả?
5. **G2:** giữ trong bài này làm động cơ (đề xuất), bản mở rộng tách sau?
6. **Tài nguyên:** lab có GPU cho seed 3 / IEMOCAP chạy lại không?
7. **Cách đo và hướng mới:** cô đồng ý bài báo cả số greedy lẫn số đã hiệu chỉnh trên val, và thử kênh âm thanh SSL (P4, khoảng 1 giờ GPU) không? (TPspvi đã bỏ.)

Đối chiếu với 6 câu lần trước: `docs/DANH_GIA_TONG_THE_2026-12-09.md` mục 3.

---

## 10. Phụ lục

### 10.1 Thuật ngữ và tên mã

| Mã / thuật ngữ | Nghĩa |
|---|---|
| ViSEC | Bộ dữ liệu cảm xúc giọng nói tiếng Việt (5.280 câu, 4 cảm xúc) |
| IEMOCAP | Bộ dữ liệu cảm xúc tiếng Anh (đề tài 2 của Thực) |
| PhoWhisper | Mô hình ASR tiếng Việt (VinAI), dùng bản medium |
| SpeechCueLLM / VowelPrompt / Text-SFT / InstructERC | 4 phương pháp của Thực trên IEMOCAP (R2 / R3 / R1 / B1) |
| LoRA, QLoRA | Tinh chỉnh tham số thấp; QLoRA = mô hình nền lượng tử 4-bit |
| Adapter fold_5 | LoRA SpeechCueLLM của Thực, train trên IEMOCAP, dùng làm mốc zero-shot |
| **T / TP / TPs / P** | Điều kiện prompt: chỉ lời / lời + mô tả đúng / lời + mô tả của câu khác / chỉ mô tả |
| TPI3 | Mô tả có pitch đã trừ khuôn thanh (mức câu) |
| TPI2 (I2) | Mô tả mịn: 9 đặc trưng |
| TPvi | Prompt + mô tả bằng tiếng Việt |
| TPinit | "LoRA ít": train tiếp adapter fold_5 trên ViSEC |
| TV / TPV | Vector giọng thay chữ / chữ + vector giọng |
| TPsp | Nhãn có dấu cách (`<answer> sad`) |
| TPqwen | Mô hình nền Qwen2.5-7B-Instruct |
| TPI3ctc | Trừ thanh mức âm tiết bằng mốc CTC (đã bỏ) |
| G1 / G2 / G3 | Giả thuyết: F0 do thanh mang cảm xúc / làm phẳng F0 phá lời / phương ngữ điều tiết |
| V0 / V1a / V1b / V1c / V1d / V2 | Kiểm dữ liệu / ASR / thanh–F0 / độ dốc F0 âm tiết / căn chỉnh CTC / làm phẳng F0 |
| L1 / L3 | Mổ layer: adapter chưa train / adapter đã train |
| P0a–d | Kiểm rẻ: ghép thẳng / hiệu chỉnh nhãn / probe hạng thấp / bỏ speaker 0 |
| P2, P2B, P2C, P3 | Quy tắc train: bảng chính / đợt 2 (TPvi, TPI2) / LoRA ít / đợt 3 |
| ALIGN | Căn chỉnh âm tiết |
| PREREG | Quy tắc quyết định viết trước khi chạy |
| greedy | Nhãn như khi mô hình tự sinh chữ (số chính) |
| macro-F1 / WF1 | F1 trung bình đều các lớp / theo số câu mỗi lớp |
| bỏ speaker 0 | Tính lại trên câu không phải của speaker 0 (fold 1–4) |
| 2s | Trung bình 2 seed (42, 7) |
| R1 / R2 / R3 / B1 (đề tài 2) | Text-SFT (chỉ chữ) / SpeechCueLLM / VowelPrompt / InstructERC |
| E8 / E14 (đề tài 2) | Probe trên IEMOCAP: chữ đánh lừa / nút thắt của mô tả 5 mức |
| S5 | Session 5 của IEMOCAP (fold test), không phải probe |
| p*, β_A (đề cương của Thực) | Bộ ghép Bayes giữa kênh giọng và kênh lời; trọng số dành cho kênh giọng |

### 10.2 Đường dẫn code và kết quả

| Bước | Code | Kết quả / tài liệu |
|---|---|---|
| V0–V2 | `src/visec/` | `results/visec_v0_v2/`, `docs/vietnamese/02_KET_QUA_V1_V2_2026-12-04.md` |
| V1c / V1d (căn chỉnh) | `src/visec/v1c_syllable_tone_slope.py`, `src/visec/v1d_ctc_align.py`, `notebooks/align_ctc*_visec_kaggle.ipynb` | `results/ALIGN/`, `docs/layers/KET_QUA_ALIGN_TPinit_2026-12-07.md`, `docs/layers/PREREG_ALIGN.md` |
| L1 | `src/layers/l1_build_inputs.py`, `l1_dump_hidden.py`, `l1_probe.py`, `notebooks/l1_layers_visec_kaggle.ipynb` | `results/L1/`, `docs/layers/KET_QUA_L1_2026-12-04.md`, `PREREG_L1.md` |
| P0, I1, I3 | `src/layers/p0_checks.py`, `notebooks/p0_i1_*`, `i3_*` | `results/P0/`, `results/I3/`, `docs/layers/KET_QUA_P0_I1_I3_2026-12-05.md`, `PREREG_P0.md`, `PREREG_I3.md` |
| P2, P2B, P2C | `src/train/sft_lora.py`, `aggregate.py`, `feat_baseline.py`, `notebooks/make_notebook_train.py` | `results/P2/`, `docs/layers/KET_QUA_P2_2026-12-06.md`, `KET_QUA_P2B_P2C_2026-12-07.md`, `PREREG_P2*.md` |
| P3 (lượt 3) | `sft_lora.py` (`--prosody_tokens`, `--answer_space`, `--base`), `src/layers/l3_trained_layers.py`, `notebooks/train_*`, `notebooks/l3_*` | `docs/layers/PREREG_P3.md`; kết quả `docs/layers/KET_QUA_P3_2026-12-08.md`, `results/P2/agg_round3_final_2seed_greedy/`, `agg_round3_qwen_pred_greedy/`, `agg_round3_vsT_greedy/`, `results/L3/` |
| Trạng thái, lộ trình | — | `docs/TRANG_THAI_PHUONG_PHAP.md`, `docs/KAGGLE_RUNBOOK.md`, `docs/HAN_CHE_BAI.md`, `docs/DINH_HUONG_PAPER_2026-12-05.md` |
| Trang trực quan | — | `docs/pipeline_bai_toan.html`, `docs/roadmap.html`, `docs/BAO_CAO_TIEN_DO_2026-12-07.html`, `docs/SLIDE_BAO_CAO_2026-12-07.html` |
