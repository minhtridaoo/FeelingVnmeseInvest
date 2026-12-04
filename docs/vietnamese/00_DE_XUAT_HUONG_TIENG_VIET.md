# Đầu tư vào tiếng Việt — đánh giá và đề xuất cho nhóm

*Soạn ngày 03/12/2026, sau góp ý của cô ở buổi Thực trình bày tổng quan nghiên cứu.*

> **Lưu ý về nguồn.** Trong workspace không có biên bản buổi họp. Bản này hiểu góp ý của cô là "đưa tiếng Việt lên thành trọng tâm, không chỉ là phần thăm dò". Cách hiểu này suy ra từ hiện trạng của `đề tài 2/decuongnghiencu/decuong.tex` (Mục 1). Nếu cô muốn ý khác, ví dụ chỉ cần thêm một bộ dữ liệu tiếng Việt, thì dùng Mục 5 phương án B.
>
> Mọi số liệu dưới đây đều lấy từ nguồn ghi ở Mục 9. Những gì chưa kiểm được ghi **[CẦN KIỂM]**.

---

## 0. Tóm tắt 30 giây

1. **Hiện trạng.** Trong đề cương của Thực, tiếng Việt chỉ nằm ở RQ4, được gắn nhãn "thăm dò".
   - Phép thử loại bỏ E0b chỉ chạy trên ESD tiếng Anh và tiếng Trung. Nếu E0b âm tính thì **bỏ cả RQ4, tức là bỏ luôn tiếng Việt**, dù chưa chạm vào một câu tiếng Việt nào.
   - E4 xếp cuối lịch (06–09/2027).
   - Câu "chưa có công trình nào cho tiếng Việt" **không đúng**. Đã có Pitch-fusion (ICASSP 2024, dùng cao độ cho SER tiếng Việt, kèm bộ ViSEC) và 2604.01711 (LLM kết hợp đặc trưng âm học cho SER tiếng Việt).
2. **Insight chính.** Tiếng Việt không chỉ là "thêm một ngôn ngữ để kiểm tra". Nó **phá hai giả định nền** của khung lý thuyết trong đề cương. Lý do: thanh điệu được viết ngay trong chữ Quốc ngữ, nên một phần đường F0 dự đoán được từ lời.
   - **(G1) Giả định độc lập có điều kiện** $p(a,t\mid y)=p(a\mid y)\,p(t\mid y)$ (Giả định 1, dòng 117) bị vi phạm có hệ thống, không chỉ ở câu mỉa mai.
   - **(G2) Phép suy giảm "làm phẳng cao độ"** (dòng 137, 205) không còn chỉ đánh vào kênh giọng. Ở tiếng Việt nó phá cả thanh điệu, nên làm hỏng cả kênh lời (ASR và speech LLM nghe sai từ).
   - Đây là đóng góp **đặc thù tiếng Việt**, kiểm chứng được, và khó bị nhóm nước ngoài làm trước.
3. **Dữ liệu khả thi:** ViSEC (công khai, 5.280 câu, 147 người nói, 4 cảm xúc, có nhãn vùng phương ngữ) cộng với bản ghi lời tạo bằng PhoWhisper.
   - **Chưa có** bộ tiếng Việt nào có mâu thuẫn giọng–lời, hội thoại nhiều lượt, hay nhãn theo từng người chấm.
   - Tập mâu thuẫn "tự nhiên" có thể khai thác rẻ từ ViSEC (Mục 6, V3).
4. **Khuyến nghị: phương án A.** Đưa tiếng Việt thành trục chính của **đề tài 2**, chạy 4 phép thử nhanh (V0–V3), phần lớn chạy trên CPU. Phần chạy nặng đưa lên Kaggle T4.
   - **Đề tài 3** (hold/shift, AWM-JEPA) **chưa nên chuyển** sang tiếng Việt vì không có dữ liệu hội thoại cảm xúc tiếng Việt (Mục 7).

---

## 1. Tiếng Việt đang nằm ở đâu trong đề cương (đề tài 2)

| Vị trí trong `decuong.tex` | Nội dung hiện tại | Vấn đề |
|---|---|---|
| Tên đề tài, Tóm tắt (dòng 36, 47) | "…mở rộng sang ngôn ngữ có thanh điệu (tiếng Trung, tiếng Việt)" | Tiếng Việt chỉ xuất hiện như một ví dụ của "ngôn ngữ thanh điệu" |
| Motivation (dòng 89–90) | "chưa có công trình nào cho tiếng Việt" | Sai: Pitch-fusion (ICASSP 2024) và 2604.01711 (2026). Cần viết lại thành "chưa có công trình nào phân tích **tương tác thanh điệu–ngữ điệu cảm xúc** hoặc **cách cân giọng–lời** ở tiếng Việt" |
| RQ4 / H4 (dòng 105–106) | "(thăm dò)… loại bỏ không gian con thanh điệu" | H4 là giả thuyết về **biểu diễn**, chưa nối với RQ1–RQ3 (trọng số trọng tài $\beta_A$, đích $p^*$) |
| E0b (dòng 262) | WavLM trên ESD **Anh và Trung**; nếu không khác thì bỏ RQ4 | Tiếng Việt bị loại dựa trên bằng chứng không có câu tiếng Việt nào. Tiếng Việt có 6 thanh (Bắc), có thanh tắc thanh hầu (nặng, ngã), và khác tiếng Trung về cơ chế |
| E4 (dòng 274–275) | ViSEC + THAI-SER, chỉ lặp lại E0b | Không đo $\beta_A(\sigma)$ trên tiếng Việt, tức không trả lời được RQ1–RQ3 cho tiếng Việt |
| Lịch (dòng 309) | E4 ở 06–09/2027, cùng đợt sửa theo phản biện | Đây là phần dễ bị cắt nhất |
| Nguồn còn ghi CẦN TRA | "Michaud & Vũ 2004" | **Đã tra** (Mục 3.3): bài về **nhấn mạnh (emphasis)**, không phải cảm xúc; đồng tác giả là Vũ Ngọc **Tuấn** |

**Kết luận Mục 1.** Nếu giữ nguyên như hiện tại, xác suất tiếng Việt bị cắt khỏi bài báo là cao. Góp ý của cô nhắm đúng chỗ này.

---

## 2. Dữ liệu tiếng Việt hiện có (khảo sát 03/12/2026)

| Nguồn | Loại | Quy mô | Có lời / ngữ cảnh? | Truy cập | Dùng được cho |
|---|---|---|---|---|---|
| **ViSEC** (Pham et al., ICASSP 2024) | Giọng nói, lấy từ YouTube | 5.280 câu, 147 người nói, 3,18 giờ, 16 kHz; 4 lớp neutral/happy/sad/angry; có nhãn giới tính, **vùng phương ngữ (Bắc/Trung/Nam)**, người nói | **Đã kiểm 04/12: không có bản ghi lời**; câu đơn lẻ, không có hội thoại; speaker 0 chiếm 42%; 277 nhóm audio trùng (xem `vietnamese/README.md`) | Link Drive trên GitHub `thanhpv2102/ViSEC` **đã chết**; HF `hustep-lab/ViSEC` cần đăng nhập; đã dùng bản sao `Vinh727/HusTep_ViSEC` (thẻ cc-by-4.0 do người đăng bản sao gắn). Giấy phép gốc **chưa rõ** | **Bộ chính**: phân tích cao độ, phương ngữ, chuyên gia $p_A$ |
| Bộ của 2604.01711 (Nguyen et al., 2026) | Giọng nói tự nhiên từ 28 nguồn (5 phim, 10 chương trình giải trí, 13 chương trình phỏng vấn); 3 vùng | 2.764 câu; 3 lớp calm/angry/panic; Fleiss κ = 0,857 | Không nêu có bản ghi lời hay ngữ cảnh; baseline Audio→Text dùng Whisper | **Không thấy công bố** [CẦN KIỂM: hỏi tác giả] | Đối chứng nhãn lệch lớp (không cùng không gian nhãn) |
| VLSP 2023 / 2025 ASR–SER | Giọng nói kèm lời | Chưa rõ quy mô / lớp [CẦN KIỂM bài tổng quan 2025.vlsp-1.1] | Có lời ("audio + text + labels") | Đăng ký, chỉ dùng cho nghiên cứu | Có thể là bộ **có sẵn cả lời lẫn nhãn cảm xúc**. Cần đăng ký sớm |
| VNEMOS | Giọng nói (tự nhiên + diễn) | 250 đoạn, 5 lớp | — | Xin tác giả | Quá nhỏ, chỉ để thử |
| UIT-VSMEC | Chữ (mạng xã hội) | 6.927 câu, 7 nhãn | Chữ | Công khai | Huấn luyện chuyên gia **chỉ-chữ** $p_T$ tiếng Việt |
| ViGoEmotions (EACL 2026) | Chữ | 20.664 bình luận, 27 nhãn + neutral | Chữ | Công khai (GitHub) | Như trên; gộp nhãn về 4 lớp |
| ViDA (LREC 2018) | Bản ghi hội thoại nói, nhãn dialog act; có mục gắn nhãn cảm xúc/cảm thái | TB 81,2 lượt/hội thoại | Có hội thoại nhưng **không chắc có âm thanh** [CẦN KIỂM] | [CẦN KIỂM] | Ứng viên duy nhất cho hội thoại (đề tài 3) |

**Công cụ:**

| Công cụ | Mô tả | Dùng cho |
|---|---|---|
| **PhoWhisper** (VinAI, ICLR 2024 Tiny Papers) | 5 cỡ, huấn luyện trên 844 giờ nhiều giọng vùng miền | Tạo bản ghi lời cho ViSEC; đo WER dưới suy giảm (V1) |
| **MFA Vietnamese acoustic model v2.0.0** (CC BY 4.0) | Có G2P riêng cho giọng Hà Nội, Huế, TP.HCM | Căn chỉnh âm tiết → nhãn thanh theo thời gian. Lưu ý lỗi lệch bộ âm vị giữa G2P và acoustic model (issue #247): phải dùng cùng phiên bản |
| Nhãn thanh | Lấy trực tiếp từ dấu chữ Quốc ngữ (ngang, huyền, sắc, hỏi, ngã, nặng) | Không cần chuyên gia ngữ âm |

**Kết luận Mục 2:**

| Có | Không có |
|---|---|
| Đủ dữ liệu để làm **phân tích kênh giọng và tương tác thanh điệu** trên ViSEC | Bộ mâu thuẫn giọng–lời tiếng Việt (tương đương CREMA-ASIS, HumDial Task 4) |
| | Hội thoại cảm xúc đa phương thức tiếng Việt (tương đương IEMOCAP, MELD) |
| | Nhãn theo từng người chấm |

Chính khoảng trống ở cột phải vừa là rủi ro, vừa là cơ hội đóng góp tài nguyên.

---

## 3. Công trình liên quan cần đưa vào đề cương

### 3.1. Tiếng Việt

- **Pitch-fusion** (Pham, Ngo, Pham, Nguyen — HUST; ICASSP 2024, tr. 12386–12390, DOI 10.1109/ICASSP48485.2024.10448373).
  - Ghép đặc trưng cao độ vào wav2vec 2.0 cho SER "ở ngôn ngữ thanh điệu", đồng thời công bố ViSEC.
  - **Điều họ chưa làm:** không tách phần F0 do thanh điệu khỏi phần F0 do cảm xúc. Họ đưa F0 thô vào, nên mô hình có thể học cả hai.
  - [CẦN ĐỌC bản đầy đủ để lấy số liệu và cách họ biểu diễn pitch.]
- **2604.01711** (Nguyen, Tran, Truong, Nguyen; 04/2026). Pipeline gồm SVM trên pitch, energy và MFCC, cộng với bộ định tuyến theo độ tin cậy. Câu khó được chuyển cho LLM (Qwen2.5-7B/14B, LLaMA3.2-3B, Gemma3-4B) suy luận bằng luật rút ra từ cách người chấm gán nhãn.
  - Kết quả: acc tới 86,59%, macro-F1 khoảng 0,85–0,86. Baseline Audio→Text chỉ đạt 38,7–44,1% acc.
  - Bài **nêu thanh điệu là nguồn khó** nhưng không phân tích.
  - **Liên hệ trực tiếp với đề tài 2.** Đây chính là dạng "LLM đọc mô tả giọng" kiểu SpeechCueLLM, áp dụng cho tiếng Việt, và có **định tuyến theo độ tin cậy** (gần ý "cân theo độ tin cậy" của đề cương). Nhóm phải định vị rõ khác biệt:
    - Họ định tuyến cứng giữa hai mô hình.
    - Đề cương đo trọng số kênh $\beta_A(\sigma)$ của **một** mô hình khi độ tin cậy thay đổi có kiểm soát.
- **ViP-VL** (arXiv 2606.10360) báo UA 74,45% trên ViSEC (5-fold theo giao thức ViSEC), wav2vec2-Large-Vi đạt 73,00.
  - Dùng làm mốc mạnh cho chuyên gia chỉ-âm-thanh $p_A$ [CẦN KIỂM bảng gốc].
- **VLSP 2025 ASR/SER** (bài tổng quan 2025.vlsp-1.1): đội thắng đạt 82,21% acc SER. Các đội nhấn mạnh "thanh điệu và phương ngữ" là thách thức riêng.
  - [CẦN KIỂM: PDF có mật khẩu, chưa đọc được nội dung chi tiết.]

### 3.2. Thanh điệu và cảm xúc (chủ yếu tiếng Trung)

- **F0 gánh hai vai** (thanh điệu và ngữ điệu). Thanh điệu thu hẹp khoảng biến thiên F0 dành cho cảm xúc (Ross et al. 1986; Wang & Lee 2015; Zhu 2013). Người nói tiếng Trung có thể dựa nhiều hơn vào **phổ** để biểu đạt cảm xúc.
  - [CẦN KIỂM: các trích dẫn này mới thấy qua tài liệu thứ cấp.]
- **Phân tích Momel** (Hirst et al.): thanh điệu ràng buộc đáng kể việc biến đổi F0 trong lời nói cảm xúc; có hiệu ứng chính của cảm xúc, vị trí và thanh.
- **Chang et al., PLOS ONE 2023** (10.1371/journal.pone.0283635): **bất đối xứng**. Cảm xúc ảnh hưởng tới việc nhận ra thanh nhiều hơn là thanh ảnh hưởng tới việc nhận ra cảm xúc.
- **arXiv 2609.26054** (SER trong khám lâm sàng tiếng Trung): mô hình SER huấn luyện chủ yếu trên ngôn ngữ không thanh điệu thường **nhập nhằng đường cao độ bắt buộc của thanh với ngữ điệu cảm xúc**. Đây là câu trích tốt cho motivation.
- **Khoảng trống trong phần đã tra:** chưa tìm thấy công trình **tính toán** nào chuẩn hoá F0 theo thanh rồi đo ảnh hưởng tới SER hay tới cách speech LLM cân giọng–lời.

### 3.3. Ngữ âm tiếng Việt (đóng mục CẦN TRA của Thực)

- **Michaud, A. & Vũ Ngọc Tuấn (2004).** *Glottalized and Nonglottalized Tones under Emphasis: Open Quotient Curves Remain Stable, F0 Curve is Modified.* Speech Prosody 2004.
  - Nội dung: dưới **nhấn mạnh**, đường F0 của thanh (ví dụ thanh nặng nhận đường lên) bị biến đổi, còn đường **open quotient** (chất giọng, độ mở thanh môn) giữ ổn định. 4 người nói.
  - **Không phải bài về cảm xúc.** Nếu cite cho cảm xúc phải ghi rõ là suy rộng.
  - Hệ quả hữu ích: thông tin biểu cảm có thể nằm ở **độ lệch của F0 so với khuôn thanh**, còn chất giọng gắn với thanh tắc thanh hầu.
  - Lưu ý: Tjuka et al. (Frontiers in Education 2024) **không tái lập** được kết quả này cho từ "nhện" (thanh nặng). Nên trích kèm.
- **Mạc Đăng Khoa, Nguyễn Thị Lan, Michaud & Trần Đỗ Đạt.** *Influences of speaker attitudes on glottalized tones: a study of two Vietnamese sentence-final particles.* Thái độ (ví dụ ngạc nhiên) làm biến đổi cách hiện thực thanh tắc thanh hầu.
  - Đây là bằng chứng gần nhất về **thái độ/cảm xúc × thanh** ở tiếng Việt. [CẦN KIỂM nơi đăng, năm]
- **Michaud (2004)**, *Phonetica* 61(2–3): 119–146 (Hanoi Vietnamese): ngữ liệu đọc dưới các thái độ "sốt ruột" và "kính trọng".

---

## 4. Insight: tiếng Việt phá hai giả định nền của đề cương

### G1 — Độc lập có điều kiện bị vi phạm có hệ thống

- **Giả định 1:** $p(a,t\mid y)=p(a\mid y)\,p(t\mid y)$. Ở tiếng Anh, F0 của câu phần lớn là ngữ điệu (cảm xúc, câu hỏi, nhấn mạnh).
- **Ở tiếng Việt,** dãy thanh của câu **được viết trong $t$**. Một phần đường F0 là hàm của $t$, nên $a \not\perp t \mid y$. Đây là phụ thuộc cấu trúc, xảy ra ở **mọi câu**, không chỉ ở câu mỉa mai như dòng 163 thừa nhận.
- **Hệ quả cho $p^*$:**
  - Nếu chuyên gia âm thanh $p_A$ (emotion2vec, hoặc đặc trưng pitch như của SpeechCueLLM/Pitch-fusion) học được tương quan giữa đường cao độ do thanh tạo ra và cảm xúc, thì tích $p_A\,p_T$ **đếm trùng** bằng chứng lời.
  - Ví dụ: từ vựng của câu buồn hay giận có phân bố thanh khác nhau. Khi đó $p_A$ "biết" một phần lời qua thanh.
- **Đo được (H-V1):** tỉ lệ phương sai F0 trong câu giải thích được bởi dãy thanh lấy từ chữ. Câu hỏi là đường cao độ do thanh tạo ra có tự nó dự đoán được cảm xúc hay không.

### G2 — "Làm phẳng cao độ" không còn chỉ đánh vào kênh giọng

- **Đề cương** dùng $a_\sigma=g_\sigma(a,\varepsilon)$ gồm làm phẳng cao độ, và lập luận rằng chỉ kênh âm thanh mất thông tin (Mệnh đề, dòng 137–140).
- **Ở speech LLM**, lời cũng đến từ chính âm thanh đó. Ở tiếng Việt, làm phẳng F0 phá thanh, nên lời bị **nghe sai** (ví dụ "ma/má/mà/mả/mã/mạ" trùng nhau).
- **Hệ quả:** trọng số $\beta_A$ đo ra sẽ **lẫn** hai hiệu ứng: mất cảm xúc và mất nghĩa. So sánh tiếng Anh với tiếng Việt bằng cùng một phép suy giảm là **không công bằng**.
- **Cách sửa đặc thù tiếng Việt** (cũng là một đóng góp phương pháp) là một họ suy giảm mới:
  - **(i) Làm phẳng toàn phần:** phá cả thanh lẫn ngữ điệu.
  - **(ii) Thay F0 bằng khuôn thanh:** giữ đường nét thanh của từng âm tiết, xoá phần lệch do cảm xúc.
  - **(iii) Giữ phần lệch cảm xúc, chuẩn hoá thanh:** ngược lại với (ii).
  - Khuôn thanh lấy theo trung bình của người nói × thanh × vị trí, từ căn chỉnh MFA. Tổng hợp lại bằng WORLD hoặc PSOLA [CẦN KIỂM chất lượng resynthesis với thanh tắc thanh hầu].
  - Đề cương đã có ý tưởng (ii) cho tiếng Trung (E4.i). Ở đây đưa nó lên thành **công cụ trung tâm** và làm trước tiên cho tiếng Việt.

### G3 (phụ) — Phương ngữ là biến điều tiết tự nhiên

- Hệ thanh khác nhau theo vùng: miền Nam thường nhập hỏi/ngã. Thanh tắc thanh hầu khác nhau giữa Bắc, Trung và Nam [CẦN KIỂM tài liệu ngữ âm cho từng vùng].
- ViSEC **có nhãn vùng**. Nếu G1 và G2 đúng, độ mạnh của hiệu ứng phải khác nhau theo vùng một cách có hướng.
- Đây là phép thử mà tiếng Trung hay tiếng Anh không cho được, và là điểm khó bị làm trước.

---

## 5. Ba phương án

| | **A. Tiếng Việt là trục chính của đề tài 2** (khuyến nghị) | B. Giữ RQ4, làm sớm và sửa phép thử loại bỏ | C. Chuyển đề tài 3 (hold/shift) sang tiếng Việt |
|---|---|---|---|
| Thay đổi | RQ4 thành RQ chính: "G1, G2 có làm sai lệch phép đo trọng số trọng tài và đích $p^*$ ở tiếng Việt không, và khuôn thanh có sửa được không?" Thêm đóng góp: họ suy giảm giữ thanh + tập mâu thuẫn tiếng Việt | Thay E0b (ESD Anh/Trung) bằng V1–V2 trên ViSEC; dời E4 lên ngay sau E1 | Phải tự chú thích hội thoại tiếng Việt (phim, talkshow) có nhãn theo lượt |
| Dữ liệu | ViSEC + PhoWhisper + UIT-VSMEC/ViGoEmotions (đều có sẵn hoặc công khai) | Như A | **Không có**. Chú thích nhiều người chấm theo lượt cần hàng tháng công |
| Rủi ro | Hiệu ứng G1 có thể nhỏ (đó là một kết quả âm có kiểm soát, vẫn báo cáo được); giấy phép ViSEC chưa rõ | Tiếng Việt vẫn là phụ; dễ bị cắt khi trễ lịch | Rất cao; mất hướng ICLR/EMNLP đã chọn |
| Đúng ý cô? | Cao: tiếng Việt thành đóng góp | Trung bình | Cao về ngôn ngữ, thấp về khả thi |
| Chi phí | V0–V2 chạy CPU vài ngày; V3–V4 trên Kaggle T4 | Thấp | Rất cao |

**Khuyến nghị: A**, nhưng **khoá trước điều kiện lùi về B.**
- Nếu V1 cho thấy dãy thanh giải thích ít phương sai F0 **và** V2 cho thấy chuẩn hoá thanh không thay đổi kết quả SER, thì tiếng Việt chỉ là phép kiểm tổng quát hoá. Khi đó quay về B.
- Ngưỡng cụ thể ghi ở Mục 6. Các ngưỡng là **đề xuất**, nhóm cần chốt trước khi chạy.

---

## 6. Giả thuyết và phép thử nhanh (If–Then)

### V0 — Kiểm dữ liệu (CPU, khoảng 1 ngày)

- Tải ViSEC, sau đó kiểm:
  - Có bản ghi lời không.
  - Phân bố lớp × vùng × giới. Có báo cáo rằng split v1 thiếu mẫu Trung–Buồn ở test [CẦN KIỂM].
  - Độ dài câu, số âm tiết.
- Chạy PhoWhisper-small/medium để lấy lời. Đọc tay khoảng 100 câu để ước lượng tỉ lệ lỗi.
- Đăng ký dữ liệu VLSP SER (có lời sẵn), vì cần thời gian chờ duyệt.

| Nếu | Thì |
|---|---|
| Lời từ PhoWhisper sai nhiều ở câu cảm xúc mạnh (đọc tay thấy lỗi phổ biến) | Kênh lời phải dùng tập con đã sửa tay; báo cáo riêng |
| Câu quá ngắn (đa số dưới 3 âm tiết) | Phân tích thanh theo câu ít ý nghĩa; chuyển sang VLSP nếu duyệt được |

### V1 — H-V1: "Thanh giải thích bao nhiêu F0, và đường F0 do thanh tạo ra có mang cảm xúc không?" (CPU)

**Cách làm:**
1. Căn chỉnh MFA, gán thanh từ dấu chữ.
2. Trích F0 theo khung (parselmouth hoặc pyworld), chuẩn hoá theo người nói.
3. Hồi quy F0 theo thanh × vị trí trong âm tiết (+ người nói) để có $R^2_{\text{tone}}$ và **phần dư** $r$.
4. Ba bộ đặc trưng thống kê câu (mean, SD, range, slope, như mô tả của SpeechCueLLM):
   - (a) từ F0 thô;
   - (b) từ phần dự đoán bởi thanh $\hat f_{\text{tone}}$;
   - (c) từ phần dư $r$.
5. Logistic 4 lớp, CV theo người nói.

| Nếu | Thì |
|---|---|
| (b) phân loại cảm xúc **trên mức may rủi một cách tin cậy** (CI bootstrap theo người nói không chứa mức đa số) | **G1 có thật**: đặc trưng cao độ đang mang tín hiệu lời. $p^*$ thô sẽ đếm trùng. Đây là kết quả trung tâm của phương án A |
| (c) ≥ (a) | Chuẩn hoá thanh không làm mất thông tin cảm xúc mà còn bỏ nhiễu. Ủng hộ dùng phần dư làm mô tả giọng cho tiếng Việt |
| (b) ở mức may rủi **và** (a) ≈ (c) | G1 không đáng kể trên ViSEC. Báo cáo như kết quả âm có kiểm soát, rồi chuyển trọng tâm sang G2 |
| $R^2_{\text{tone}}$ khác nhau có hướng giữa Bắc, Trung và Nam (G3) | Phương ngữ là biến điều tiết. Thêm một trục phân tích riêng có của tiếng Việt |

> **Đối chứng:** chạy cùng quy trình trên IEMOCAP với "thanh giả", tức gán nhãn ngẫu nhiên theo âm tiết có cùng phân bố. Kỳ vọng (b) ở mức may rủi. Nếu không, có rò rỉ do quy trình (ví dụ độ dài câu).

### V2 — H-V2: "Làm phẳng cao độ phá lời ở tiếng Việt" (CPU hoặc Kaggle)

**Cách làm:**
- Áp ba phép suy giảm G2-(i)/(ii)/(iii) lên ViSEC.
- Đo: (1) WER/CER của PhoWhisper; (2) accuracy của bộ dò cảm xúc emotion2vec đóng băng (hoặc wav2vec2-Vi).
- Đối chứng tiếng Anh: làm phẳng toàn phần trên IEMOCAP và đo WER của Whisper.

| Nếu | Thì |
|---|---|
| Làm phẳng toàn phần làm WER tiếng Việt tăng **rõ rệt hơn** tiếng Anh, còn (ii) giữ WER gần bản gốc | **G2 có thật.** Phép suy giảm của E1 phải thay bằng (ii)/(iii) cho tiếng Việt; khuôn thanh trở thành đóng góp phương pháp |
| (ii) làm giảm accuracy cảm xúc gần bằng làm phẳng toàn phần | Thông tin cảm xúc ở F0 nằm trong phần lệch khỏi khuôn thanh, khớp với hướng của Michaud & Vũ 2004 |
| WER không đổi ở cả ba phép | ASR dựa vào phổ, không dựa vào F0. G2 yếu; giữ phép suy giảm cũ nhưng ghi rõ đã kiểm |

### V3 — Tập mâu thuẫn giọng–lời "tự nhiên" tiếng Việt (CPU + Kaggle)

**Cách làm:**
1. Huấn luyện chuyên gia chỉ-chữ $p_T$ tiếng Việt: PhoBERT trên UIT-VSMEC + ViGoEmotions, gộp về 4 lớp.
2. Chạy $p_T$ trên lời PhoWhisper của ViSEC.
3. Tập mâu thuẫn: câu mà $p_T$ tự tin cao vào một lớp **khác** nhãn gốc (do người nghe gán theo giọng).
4. Tập đồng thuận: câu mà $p_T$ tự tin cao vào đúng nhãn gốc.

- Đây là bản tiếng Việt của tập "trùng lời–khác cảm xúc" (330/81) trên IEMOCAP, và của tập mâu thuẫn trong CREMA-ASIS.
- Ngưỡng tin cậy cần chốt trước khi nhìn kết quả.
- **Kiểm chất lượng:** 2–3 người trong nhóm nghe và gán nhãn mù khoảng 100 câu của tập mâu thuẫn. Ghi lại **nhãn theo từng người**, vì hiện không bộ tiếng Việt nào có loại nhãn này.

| Nếu | Thì |
|---|---|
| Thu được đủ câu mâu thuẫn mà người nghe xác nhận (số tối thiểu do nhóm chốt theo MDE) | Có **tập đánh giá mâu thuẫn tiếng Việt đầu tiên** (đóng góp tài nguyên). Chạy E1 ($\beta_A$) trên đó |
| Quá ít câu | Lùi về phương án thu âm diễn: tình nguyện viên 3 vùng đọc câu có lời tích cực bằng giọng giận và ngược lại. Cần phiếu đồng ý; danh sách câu cân bằng thanh |

### V4 — Chạy E1 trên tiếng Việt (Kaggle T4 × 2)

**Cách làm:**
- Speech LLM có hỗ trợ tiếng Việt: Qwen2-Audio / Qwen2.5-Omni [CẦN KIỂM chất lượng tiếng Việt].
- Hoặc dạng LLM đọc mô tả: Qwen2.5-7B nhận lời PhoWhisper + mô tả giọng, theo đúng thiết lập của 2604.01711 để so được.
- So sánh hai loại mô tả giọng: (a) F0 thô; (c) phần dư sau chuẩn hoá thanh.
- Đo $\beta_A(\sigma)$ với họ suy giảm G2.
- Áp phép đo Δ (tráo hoặc trung tính hoá mô tả lúc suy luận) đã dùng trên IEMOCAP.

| Nếu | Thì |
|---|---|
| Mô tả (c) cho $\beta_A$ cao hơn hoặc Δ lớn hơn (a) | Chuẩn hoá thanh giúp LLM "nghe" giọng hơn. Phương pháp đề xuất có phần riêng cho tiếng Việt |
| Δ ở tiếng Việt ≈ Δ ở IEMOCAP (1,6–1,9 điểm) và (a) ≈ (c) | Hiện tượng "dựa vào lời" không phụ thuộc ngôn ngữ. Đây là kết quả tổng quát hoá, vẫn có giá trị |

**Thứ tự chạy:** V0 → V1 + V2 (song song, CPU) → điểm quyết định A/B → V3 → V4.

---

## 7. Còn đề tài 3 (hold/shift, AWM-JEPA)?

- **Chưa nên chuyển.** Giao thức của đề tài 3 cần ba thứ: hội thoại nhiều lượt có nhãn cảm xúc **theo từng lượt**, thời điểm bắt đầu/kết thúc lời (để cắt $a_t^{pre}$ và xử lý nói chồng), và lý tưởng là nhãn theo từng người chấm. Theo khảo sát, **không có** bộ tiếng Việt nào đáp ứng.
- **Điều có thể làm sau, nếu cô muốn có tiếng Việt cả ở đề tài 3:**
  - (i) Kiểm ViDA có âm thanh và nhãn cảm xúc theo lượt không.
  - (ii) Thử chú thích nhỏ: khoảng 20 hội thoại talkshow/phim, 3 người chấm, chỉ chú thích hold/shift. Dùng để kiểm "departure blindness" có xuất hiện ở tiếng Việt không.
  - Đây là việc của năm sau, không nên đưa vào đề cương EMNLP 2027.
- **Mối nối giữa hai đề tài:** tập mâu thuẫn và nhãn theo từng người ở V3 dùng lại được cho trục "bất đồng chú thích" của đề tài 3.

---

## 8. Đoạn LaTeX gợi ý cho `decuong.tex` (để Thực tự quyết; chưa sửa file của Thực)

**(a) Thay đoạn "Ngôn ngữ thanh điệu chưa được xét" (dòng 89–90):**

```latex
\paragraph{Tiếng Việt phá hai giả định của khung ghép theo độ tin cậy.}
Ở tiếng Việt, thanh điệu được ghi ngay trong chữ Quốc ngữ, nên một phần đường cao độ của câu là hàm của lời. Điều này vi phạm có hệ thống giả định độc lập có điều kiện giữa giọng và lời (Giả định~\ref{ass:ci}) ở mọi câu, không chỉ ở câu mỉa mai, và khiến phép làm phẳng cao độ đồng thời phá cả thông tin từ vựng. Các công trình SER tiếng Việt hiện có đưa cao độ thô vào mô hình \cite{pitchfusion} hoặc giao cho LLM suy luận trên đặc trưng cao độ \cite{vnserllm}, và nêu thanh điệu là nguồn khó, nhưng chưa tách phần cao độ do thanh khỏi phần do cảm xúc. Ở tiếng Trung, thanh điệu được biết là thu hẹp khoảng biến thiên cao độ dành cho cảm xúc, và các mô hình SER học trên ngôn ngữ không thanh điệu có xu hướng nhập nhằng hai thành phần này \cite{mandarinclinicalser}. Trong phạm vi khảo sát của nhóm, chưa có công trình nào đo ảnh hưởng của thanh điệu tới cách mô hình cân giọng--lời.
```

**(b) RQ4 mới (bỏ chữ "thăm dò"):**

```latex
\item[RQ4] Ở tiếng Việt, phần cao độ do thanh điệu quyết định có làm sai lệch phép đo trọng số trọng tài và đích $p^{*}$ không, và việc chuẩn hoá cao độ theo khuôn thanh có khôi phục được phép đo đó không?\\
\emph{H4a:} Đặc trưng cao độ chỉ dựng từ dãy thanh của lời dự đoán được cảm xúc trên mức may rủi (đếm trùng bằng chứng lời).\\
\emph{H4b:} Làm phẳng cao độ toàn phần làm tăng lỗi nhận dạng lời ở tiếng Việt nhiều hơn tiếng Anh, trong khi thay cao độ bằng khuôn thanh giữ được lời nhưng xoá được thông tin cảm xúc.
```

**(c) Thay E0b:** "…trên ViSEC, hồi quy F0 theo dãy thanh lấy từ chữ; nếu đặc trưng dựng từ dãy thanh không dự đoán được cảm xúc **và** chuẩn hoá thanh không đổi accuracy SER, thì RQ4 thu về kiểm tra tổng quát hoá."

**Bib cần thêm:**
- `pitchfusion`: Pham et al., ICASSP 2024, DOI 10.1109/ICASSP48485.2024.10448373.
- `vnserllm`: arXiv 2604.01711.
- `mandarinclinicalser`: arXiv 2609.26054.
- `michaud2004`: Speech Prosody 2004; tác giả Vũ Ngọc Tuấn.
- `phowhisper`: arXiv 2406.02555.
- `visec`: chính là bài Pitch-fusion.
- [Tất cả CẦN KIỂM thông tin trang và tên tác giả đầy đủ trước khi nộp.]

---

## 9. Việc cần hỏi hoặc chốt

1. **Hỏi cô:** "invest trên tiếng Việt" là đưa tiếng Việt thành đóng góp chính (A), hay chỉ cần có kết quả tiếng Việt (B)? Có cần đóng góp **tài nguyên** (tập mâu thuẫn, nhãn theo từng người chấm) không?
2. **Hỏi Thực:** có đồng ý thay E0b bằng V1–V2 không? Ai đăng ký dữ liệu VLSP?
3. **Giấy phép ViSEC** (chưa rõ): hỏi nhóm HUST trước khi công bố tập con dẫn xuất (tập mâu thuẫn V3).
4. **Chốt trước khi chạy:** ngưỡng tin cậy của $p_T$ ở V3, số câu tối thiểu theo MDE, và tiêu chí "trên mức may rủi" ở V1.

## 10. Nguồn

- ViSEC / Pitch-fusion: https://github.com/thanhpv2102/ViSEC · https://huggingface.co/datasets/hustep-lab/ViSEC · https://www.semanticscholar.org/paper/1d6b2cd300a8df972738044c55322a420edfce7e · https://cmsworkshops.com/ICASSP2024/view_paper.php?PaperNum=8800
- Human-Guided Reasoning with LLMs for Vietnamese SER: https://arxiv.org/abs/2604.01711 (HTML: https://arxiv.org/html/2604.01711)
- ViP-VL: https://arxiv.org/pdf/2606.10360
- VLSP 2025 ASR/SER: https://aclanthology.org/2025.vlsp-1.1.pdf · https://aclanthology.org/2025.vlsp-1.2.pdf · https://aclanthology.org/2025.vlsp-1.5.pdf · https://vlsp.org.vn/vlsp2025/eval/asr-ser
- Danh mục dữ liệu tiếng nói tiếng Việt: https://github.com/lienlt10/awesome-vietnamese-speech-datasets
- VNEMOS: https://www.researchgate.net/publication/382622286 · Pipeline dịch vụ: https://arxiv.org/pdf/2412.09829
- UIT-VSMEC: https://www.researchgate.net/publication/342618463 · ViGoEmotions: https://arxiv.org/abs/2602.08371 · ViDA: http://www.lrec-conf.org/proceedings/lrec2018/pdf/942.pdf
- PhoWhisper: https://arxiv.org/abs/2406.02555 · MFA Vietnamese: https://mfa-models.readthedocs.io/en/latest/acoustic/Vietnamese/Vietnamese%20MFA%20acoustic%20model%20v2_0_0.html · issue #247: https://github.com/MontrealCorpusTools/Montreal-Forced-Aligner/issues/247
- Michaud & Vũ 2004: https://www.researchgate.net/publication/228765221 · Mạc et al.: https://www.researchgate.net/publication/280924616 · Tjuka et al. 2024: https://www.frontiersin.org/journals/education/articles/10.3389/feduc.2024.1411660/full
- Thanh điệu–cảm xúc (tiếng Trung): https://journals.plos.org/plosone/article?id=10.1371%2Fjournal.pone.0283635 · Momel: https://www.researchgate.net/profile/Daniel-Hirst/publication/281705923 · https://arxiv.org/pdf/2609.26054 · https://doi.org/10.3390/bs16091605
- Speech LLM đa ngôn ngữ: VoxEmo https://arxiv.org/abs/2603.08936 (chưa rõ có tiếng Việt) · SEABED https://arxiv.org/abs/2609.22586 (chưa rõ có tiếng Việt)
