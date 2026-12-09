"""Đưa adapter LoRA (trọng số) và dữ liệu dẫn xuất của đề tài 3 lên Hugging Face Hub. Mặc định repo PRIVATE.

Hai chế độ:
  adapters : gom <run>/fold*/adapter (+ metrics.json, sample_prompt.json, DONE.json, train_log.csv) của 1 hay nhiều run
             -> 1 model repo, mỗi run 1 thư mục con: <run>/fold0/adapter/...
  data     : file dẫn xuất (lời ASR, chia fold, đặc trưng giọng, mô tả) -> 1 dataset repo.
             KHÔNG đẩy audio ViSEC (giấy phép chưa rõ); README trỏ về bản gốc Vinh727/HusTep_ViSEC.

Token: biến môi trường HF_TOKEN, hoặc Kaggle Secrets tên HF_TOKEN, hoặc đã `hf auth login`.
Luôn chạy --dry_run trước để xem danh sách file.

Kaggle (input = output của notebook train đã Save Version):
  python push_hf.py adapters --repo <user>/visec-speechcue-lora --runs /kaggle/input/<output>/runs/TPvi_s42 --dry_run
Máy local (dữ liệu dẫn xuất):
  python src/hf/push_hf.py data --repo <user>/visec-speechcue-derived \
      --files results/visec_v0_v2/asr_orig.jsonl results/visec_v0_v2/v1_folds.csv <giải nén>/prosody.csv --dry_run
"""
import argparse
import os
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["adapters", "data"])
ap.add_argument("--repo", required=True, help="<user hoặc org>/<tên repo>")
ap.add_argument("--runs", nargs="*", default=[], help="(adapters) thư mục run chứa fold0..fold4")
ap.add_argument("--files", nargs="*", default=[], help="(data) file hoặc thư mục")
ap.add_argument("--public", action="store_true", help="repo công khai (mặc định private)")
ap.add_argument("--allow_thuc", action="store_true",
                help="cho đẩy run train tiếp từ adapter IEMOCAP của Thực (TPinit...); chỉ khi Thực đã đồng ý")
ap.add_argument("--message", default="")
ap.add_argument("--dry_run", action="store_true")
args = ap.parse_args()
if hasattr(sys.stdout, "reconfigure"):  # console Windows (cp1252) không in được tiếng Việt
    sys.stdout.reconfigure(encoding="utf-8"); sys.stderr.reconfigure(encoding="utf-8")

ADAPTER_EXTRA = ["metrics.json", "sample_prompt.json", "DONE.json", "train_log.csv"]
SKIP_DIRS = {"_init_adapter", "__pycache__", ".ipynb_checkpoints"}
AUDIO = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}


def get_token():
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    try:  # Kaggle: Add-ons -> Secrets -> HF_TOKEN
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:
        return None  # huggingface_hub tự dùng token đã login


def collect_adapters():
    items, info = [], []
    for r in map(Path, args.runs):
        name = r.name
        if "init" in name.lower() and not args.allow_thuc:
            sys.exit(f"DỪNG: {name} train tiếp từ adapter của Thực -> hỏi Thực rồi thêm --allow_thuc")
        folds = sorted(p for p in r.glob("fold*") if p.is_dir())
        if not folds:
            sys.exit(f"DỪNG: không thấy fold* trong {r}")
        got = []
        for f in folds:
            ad = f / "adapter"
            if not (ad / "adapter_config.json").exists():
                print(f"  ! {name}/{f.name}: không có adapter/ (--no_save_adapter hoặc version chưa Save) -> bỏ qua")
                continue
            for p in ad.rglob("*"):
                if p.is_file() and not (SKIP_DIRS & set(p.relative_to(ad).parts)):
                    items.append((p, f"{name}/{f.name}/adapter/{p.relative_to(ad).as_posix()}"))
            items += [(f / e, f"{name}/{f.name}/{e}") for e in ADAPTER_EXTRA if (f / e).exists()]
            got.append(f.name)
        info.append((name, got))
    return items, info


def collect_data():
    items = []
    for x in map(Path, args.files):
        if not x.exists():
            sys.exit(f"DỪNG: không có {x}")
        if x.is_dir():
            items += [(p, f"{x.name}/{p.relative_to(x).as_posix()}") for p in x.rglob("*")
                      if p.is_file() and not (SKIP_DIRS & set(p.parts))]
        else:
            items.append((x, x.name))
    bad = [str(p) for p, _ in items if p.suffix.lower() in AUDIO or p.name.startswith("train-0000")]
    if bad:
        sys.exit(f"DỪNG: có audio / file ViSEC gốc {bad[:3]}. Giấy phép ViSEC chưa rõ -> không đẩy lại")
    return items


def card_adapters(info):
    rows = "\n".join(f"| `{n}` | {', '.join(g) or '(không có)'} |" for n, g in info)
    return f"""---
library_name: peft
base_model: unsloth/llama-3-8b-Instruct
language: [vi]
tags: [speech-emotion-recognition, lora, qlora, vietnamese, prosody]
---
# LoRA adapters: LLM + mô tả giọng cho nhận diện cảm xúc tiếng Việt (ViSEC)

LoRA r16 / alpha 32 / dropout 0.05 (q,k,v,o,gate,up,down), QLoRA 4-bit, 1 epoch, 5 fold (test k, val k+1).
Mỗi fold 1 adapter riêng: adapter fold k chỉ dùng để đánh giá trên fold test k.

| Run | Fold có adapter |
|---|---|
{rows}

Mỗi `<run>/fold<k>/`: `adapter/` (kèm `tokenizer/` + chat template), `metrics.json`, `sample_prompt.json` (prompt đúng định dạng lúc train).

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
base = AutoModelForCausalLM.from_pretrained("unsloth/llama-3-8b-Instruct", device_map="auto")
model = PeftModel.from_pretrained(base, "{args.repo}", subfolder="<run>/fold0/adapter")
tok = AutoTokenizer.from_pretrained("{args.repo}", subfolder="<run>/fold0/adapter/tokenizer")
```
Run có `qwen` trong tên dùng base `Qwen/Qwen2.5-7B-Instruct` (thay cho LLaMA ở ví dụ trên). Run `TV`/`TPV` có thêm
`adapter/prosody_projector.pt` (MLP chiếu vector giọng thành 4 token).

Dữ liệu gốc: ViSEC (`Vinh727/HusTep_ViSEC`), giấy phép chưa rõ. Kết quả chưa công bố.
"""


def card_data(items):
    rows = "\n".join(f"- `{d}`" for _, d in items)
    return f"""---
language: [vi]
tags: [speech-emotion-recognition, vietnamese, prosody]
---
# Dữ liệu dẫn xuất từ ViSEC (lời ASR, chia fold, đặc trưng giọng, mô tả)

KHÔNG chứa audio. Audio + nhãn gốc: `Vinh727/HusTep_ViSEC` (giấy phép chưa rõ). Nối với dữ liệu gốc bằng cột `uid`.

{rows}
"""


items, info = collect_adapters() if args.mode == "adapters" else (collect_data(), None)
if not items:
    sys.exit("DỪNG: không có file nào để đẩy")
card = card_adapters(info) if info is not None else card_data(items)
rtype = "dataset" if args.mode == "data" else "model"
print(f"repo: {args.repo} ({rtype}, {'PUBLIC' if args.public else 'private'})")
print(f"{len(items)} file, {sum(p.stat().st_size for p, _ in items) / 1e6:.1f} MB (+ README.md)")
for p, d in items[:40]:
    print(f"  {d}  <-  {p}")
if len(items) > 40:
    print(f"  ... và {len(items) - 40} file nữa")
if args.dry_run:
    print("\n--dry_run: chưa đẩy gì. Bỏ --dry_run để đẩy thật.")
    sys.exit(0)

from huggingface_hub import CommitOperationAdd, HfApi

api = HfApi(token=get_token())
api.create_repo(args.repo, repo_type=rtype, private=not args.public, exist_ok=True)
if info is not None:  # đẩy từ nhiều tài khoản Kaggle vào cùng repo: README phải liệt kê cả run đã có trên Hub
    have = {}
    for f in api.list_repo_files(args.repo, repo_type=rtype):
        parts = f.split("/")
        if len(parts) == 4 and parts[2:] == ["adapter", "adapter_config.json"]:
            have.setdefault(parts[0], set()).add(parts[1])
    for n, g in info:
        have.setdefault(n, set()).update(g)
    card = card_adapters([(n, sorted(g)) for n, g in sorted(have.items())])
ops = [CommitOperationAdd(path_in_repo=d, path_or_fileobj=str(p)) for p, d in items]
ops.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=card.encode("utf-8")))
msg = args.message or (f"add adapters: {', '.join(n for n, _ in info)}" if info else "add derived data")
print("XONG:", api.create_commit(args.repo, operations=ops, commit_message=msg, repo_type=rtype).commit_url)
