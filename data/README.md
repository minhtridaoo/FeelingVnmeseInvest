# Dữ liệu (không đưa vào git)

| Thứ | Ở đâu | Ghi chú |
|---|---|---|
| ViSEC (audio + nhãn) | HF `Vinh727/HusTep_ViSEC`, file `data/train-00000-of-00001.parquet` (367 MB, sha256 `6300d01d81596c98a7eeeb468a713b905fc6071e953467fc3cb2a3c82f97b223`) | Notebook tự tải về. Bản trên máy: `lab cô quý/đề tài 2/ViSEC_VN/data_raw/`. Giấy phép chưa rõ |
| Lời ASR, fold V1 | `results/visec_v0_v2/asr_orig.jsonl`, `asr_flat.jsonl`, `v1_folds.csv` | Có trong repo |
| Gói input Kaggle | `lab cô quý/đề tài 2/ViSEC_VN/kaggle_upload_L1/` (180 MB) | `asr_orig.jsonl` + `v1_folds.csv` + `adapter_fold_5/`. Đã upload lên Kaggle thành dataset riêng (private) |
| Adapter SpeechCueLLM (5 fold) | Drive của Thực, chia sẻ cho Trí: `H:\My Drive\SpeechCueLLM.lnk` | Của Thực, không đưa lên repo công khai |
| Hidden state L1 (~7 GB) | Output trên Kaggle (nếu đã Save Version) | |
| F0 khung 10 ms (`v0_f0.npz`) | `lab cô quý/đề tài 2/ViSEC_VN/outputs/` | Tạo lại được bằng `src/visec/v0_audit_visec.py` |
