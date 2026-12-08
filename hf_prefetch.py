# -*- coding: utf-8 -*-
"""hf_prefetch.py —— 用 curl 断点续传，把 HuggingFace 仓库的文件直接塞进本地缓存快照目录。

为什么需要它？
    本机（Windows + 本地代理 + 镜像站）环境下，huggingface_hub 会把文件下载到
    blobs/（大小正确），但往 snapshots/ 落地时写出的是 **0 字节文件**。
    结果是 load_dataset 报 `ArrowInvalid: Parquet file size is 0 bytes`。

    这个脚本绕过 huggingface_hub 的落盘环节，自己把文件按快照目录的路径放好。
    放好之后 load_dataset(..., local_files_only 不强求) 就能直接读缓存。

用法：
    python hf_prefetch.py ailsntua/QEvasion dataset
    python hf_prefetch.py nyu-mll/glue dataset --prefix qnli/
    python hf_prefetch.py sentence-transformers/all-MiniLM-L6-v2 model

    --prefix 只取路径以该前缀开头的文件；不给就取全部。
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import config      # 必须最先导入：它设置 HF_ENDPOINT / NO_PROXY / HF_HOME


def api_files(repo_id: str, repo_type: str, endpoint: str) -> list[str]:
    """通过 HF API 列出仓库全部文件路径。"""
    kind = "datasets" if repo_type == "dataset" else "models"
    url = f"{endpoint}/api/{kind}/{repo_id}"
    out = subprocess.run(["curl", "-sS", "--max-time", "40", url],
                         capture_output=True, text=True)
    import json
    data = json.loads(out.stdout)
    return [s["rfilename"] for s in data.get("siblings", [])]


def curl_to(url: str, dest: Path, label: str) -> bool:
    """断点续传下载；返回是否成功。"""
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, 9):
        subprocess.run(["curl", "-sSL", "-C", "-", "--max-time", "180",
                        "-o", str(dest), url],
                       capture_output=True)
        size = dest.stat().st_size if dest.exists() else 0
        if size > 0:
            print(f"    {label}: {size:,} 字节")
            return True
        time.sleep(2)
    print(f"    {label}: 下载失败")
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo_id")
    ap.add_argument("repo_type", choices=["dataset", "model"])
    ap.add_argument("--prefix", default=None,
                    help="只下路径以该前缀开头的文件，例如 qnli/")
    args = ap.parse_args()

    endpoint = os.environ["HF_ENDPOINT"]
    kind = "datasets" if args.repo_type == "dataset" else "models"
    slug = args.repo_id.replace("/", "--")
    hub = Path(os.environ["HF_HOME"]) / "hub" / f"{kind}--{slug}"

    ref = hub / "refs" / "main"
    if not ref.exists():
        print(f"找不到 {ref}。先让 load_dataset / from_pretrained 跑一次，"
              f"让它建出缓存骨架再回来。")
        sys.exit(1)
    commit = ref.read_text(encoding="utf-8").strip()
    snap = hub / "snapshots" / commit
    print(f"仓库 {args.repo_id}  版本 {commit[:12]}")

    files = api_files(args.repo_id, args.repo_type, endpoint)
    if args.prefix:
        files = [f for f in files if f.startswith(args.prefix)]
    files = [f for f in files if not f.endswith((".gitattributes",))]
    print(f"待处理 {len(files)} 个文件")

    # ⚠️ URL 路径：只有数据集带 /datasets/ 前缀；模型是直接 /<repo>/resolve/，
    #    写成 /models/<repo>/resolve/... 会 404（返回一张 HTML 错误页，约 57 KB）。
    base = (f"{endpoint}/datasets/{args.repo_id}/resolve/{commit}"
            if args.repo_type == "dataset"
            else f"{endpoint}/{args.repo_id}/resolve/{commit}")

    ok = 0
    for f in files:
        dest = snap / f
        if dest.exists() and dest.stat().st_size > 0 and not _is_html(dest):
            print(f"    {f}: 已存在，跳过")
            ok += 1
            continue
        url = f"{base}/{f}"
        if curl_to(url, dest, f) and not _is_html(dest):
            ok += 1

    print(f"\n完成 {ok}/{len(files)}。现在可以重新运行你的脚本了。")


def _is_html(p: Path) -> bool:
    """识别下载回来的 HTML 错误页（镜像站 404 时会返回一张 ~57 KB 的网页）。"""
    try:
        with open(p, "rb") as f:
            head = f.read(64).lstrip().lower()
        return head.startswith(b"<!doctype") or head.startswith(b"<html")
    except Exception:
        return False


if __name__ == "__main__":
    main()
