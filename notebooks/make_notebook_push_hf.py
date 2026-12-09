"""Đóng notebook Kaggle `push_hf_kaggle.ipynb`: đẩy MỌI adapter LoRA có trong input lên 1 repo Hugging Face.
Chạy: python make_notebook_push_hf.py  -> notebooks/push_hf_kaggle.ipynb

Cùng 1 notebook dùng cho cả 3 tài khoản Kaggle. Mỗi tài khoản chỉ cần:
  - Secret HF_TOKEN (token Write của HF) gắn vào notebook;
  - Add Input = output các notebook train của tài khoản đó.
Notebook tự tìm run, tự lấy tên user HF từ token, đẩy từng run (1 commit / run), kiểm lại trên Hub.
"""
import json
from pathlib import Path

HERE = Path(__file__).parent
SCRIPT = HERE.parent / "src" / "hf" / "push_hf.py"


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)}


cells = [
    md("""
# Đẩy adapter LoRA (trọng số) lên Hugging Face — dùng chung cho cả 3 tài khoản Kaggle

Mọi tài khoản đẩy vào **cùng 1 repo private** `<user_HF>/visec-speechcue-lora`. README trên repo tự gộp run của cả 3 tài khoản.

## Chuẩn bị (mỗi tài khoản 1 lần, khoảng 3 phút)
1. **Token:** huggingface.co → Settings → Access Tokens → Create new token → loại **Write**. Dùng **cùng 1 token** cho cả 3 tài khoản.
2. **Secret:** menu **Add-ons → Secrets → Add Secret**: Label `HF_TOKEN`, Value = token. **Tích ô** cạnh `HF_TOKEN` để gắn vào notebook này.
3. **Session options:** Accelerator **None** (CPU, không tốn GPU), **Internet On**.
4. **Input:** panel phải → **+ Add Input → Your Work → Notebooks** → bấm **+** ở MỌI notebook train của tài khoản này
   (`train_TPvi`, `train_TPvi_s7`, `train_TP`, ...). Notebook tự tìm run, không cần gõ đường dẫn.

## Chạy
Bấm **Run All** (hoặc **Save Version**). Cuối log phải có `ALL OK`.

Không đẩy: run `*init*` (train tiếp từ adapter IEMOCAP của Thực) trừ khi Thực đồng ý → đặt `INCLUDE_INIT = True`.
Muốn xem trước mà chưa đẩy: đặt `DRY_RUN = True`.
"""),
    code("""
# ===== CẤU HÌNH (thường không cần sửa) =====
REPO_NAME    = "visec-speechcue-lora"   # repo sẽ là <user_HF>/<REPO_NAME>; cả 3 tài khoản phải GIỐNG nhau
REPO_OWNER   = ""                        # trống = user của token; nếu đã chuyển repo sang organization thì điền tên org
DRY_RUN      = False                     # True = chỉ liệt kê, không đẩy
INCLUDE_INIT = False                     # True chỉ khi Thực đã đồng ý cho đẩy run *init*
PUBLIC       = False                     # mặc định private
INPUT_ROOT   = "/kaggle/input"
"""),
    code("%%writefile push_hf.py\n" + SCRIPT.read_text(encoding="utf-8")),
    code("""
!pip -q install -U huggingface_hub
"""),
    md("## 1. Kiểm token, lấy tên user HF"),
    code("""
import os, sys, glob, subprocess
from pathlib import Path
TOKEN = os.environ.get("HF_TOKEN")
if not TOKEN:
    try:
        from kaggle_secrets import UserSecretsClient
        TOKEN = UserSecretsClient().get_secret("HF_TOKEN")
    except Exception as e:
        print("Không đọc được secret HF_TOKEN:", repr(e)[:200])
if TOKEN:
    from huggingface_hub import HfApi
    me = HfApi(token=TOKEN).whoami()
    HF_USER = me["name"]
    print("Token OK, user HF:", HF_USER)
    os.environ["HF_TOKEN"] = TOKEN
elif DRY_RUN:
    HF_USER = "<chua_co_token>"
    print("Chưa có token -> chỉ chạy DRY_RUN")
else:
    raise SystemExit("DỪNG: chưa có HF_TOKEN. Add-ons -> Secrets -> thêm HF_TOKEN và TÍCH ô gắn vào notebook, rồi chạy lại")
REPO = f"{REPO_OWNER or HF_USER}/{REPO_NAME}"
print("Repo đích:", REPO, "(PUBLIC)" if PUBLIC else "(private)")
"""),
    md("## 2. Tự tìm mọi run có adapter trong input"),
    code("""
found = {}   # tên run -> (thư mục run, số fold có adapter)
for cfg in glob.glob(f"{INPUT_ROOT}/**/runs/*/fold*/adapter/adapter_config.json", recursive=True):
    run_dir = Path(cfg).parents[2]
    found.setdefault(run_dir, set()).add(Path(cfg).parents[1].name)
RUNS = {}
for run_dir, folds in sorted(found.items()):
    name = run_dir.name
    if "smoke" in name:
        continue
    if "init" in name.lower() and not INCLUDE_INIT:
        print(f"  bỏ qua {name}: train tiếp từ adapter của Thực (INCLUDE_INIT = False)")
        continue
    if name in RUNS and len(RUNS[name][1]) >= len(folds):   # cùng run ở 2 input -> giữ bản nhiều fold hơn
        print(f"  trùng {name}: giữ {RUNS[name][0]}, bỏ {run_dir}")
        continue
    RUNS[name] = (run_dir, sorted(folds))
if not RUNS:
    raise SystemExit("DỪNG: không thấy adapter nào. Kiểm: đã Add Input output notebook train chưa? "
                     "Version train có Save Version và không dùng --no_save_adapter không?")
print(f"Tìm thấy {len(RUNS)} run:")
for n, (d, f) in RUNS.items():
    print(f"  {n:<14} {len(f)}/5 fold  ({', '.join(f)})  <- {d}" + ("" if len(f) == 5 else "   ⚠ THIẾU FOLD"))
"""),
    md("## 3. Đẩy (mỗi run 1 commit; lỗi giữa chừng thì chạy lại, file đã có sẽ không tải lại)"),
    code("""
failed = []
for n, (d, f) in RUNS.items():
    cmd = [sys.executable, "push_hf.py", "adapters", "--repo", REPO, "--runs", str(d),
           "--message", f"add {n} ({len(f)} fold)"]
    if INCLUDE_INIT: cmd.append("--allow_thuc")
    if PUBLIC: cmd.append("--public")
    if DRY_RUN: cmd.append("--dry_run")
    print("=" * 80); print(">>", n)
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    print(r.stdout[-3000:], r.stderr[-2000:])
    if r.returncode != 0:
        failed.append(n)
print("Lỗi:", failed or "không")
"""),
    md("## 4. Kiểm lại trên Hugging Face"),
    code("""
if DRY_RUN:
    print("DRY_RUN = True: chưa đẩy gì. Đặt DRY_RUN = False rồi chạy lại.")
else:
    from huggingface_hub import HfApi
    files = HfApi(token=TOKEN).list_repo_files(REPO)
    hub = {}
    for p in files:
        s = p.split("/")
        if len(s) == 4 and s[2:] == ["adapter", "adapter_model.safetensors"]:
            hub.setdefault(s[0], set()).add(s[1])
    print(f"Trên Hub ({REPO}) hiện có {len(hub)} run (gồm cả run của tài khoản khác):")
    for n in sorted(hub):
        print(f"  {n:<14} {len(hub[n])}/5 fold" + ("   <- vừa đẩy" if n in RUNS else ""))
    miss = [n for n in RUNS if len(hub.get(n, ())) < len(RUNS[n][1])]
    print("ALL OK -> https://huggingface.co/" + REPO if not failed and not miss else f"CHƯA ĐỦ: lỗi {failed}, thiếu {miss} -> chạy lại notebook")
"""),
]
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
out = HERE / "push_hf_kaggle.ipynb"
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("->", out.name)
