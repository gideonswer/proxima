"""Deploy Proxima to a Hugging Face Space (Docker).

Collects exactly what the live demo needs into a temporary folder and uploads
it as one commit. Large files (the index vectors) are handled automatically.

Usage:
    pip install huggingface_hub
    python scripts/deploy_space.py --space gideonzionswer/proxima

The script asks for your Hugging Face *write* token (input is hidden and the
token is not saved). You can also set it in the HF_TOKEN environment variable.
Add --dry-run to list the files without uploading.
"""

from __future__ import annotations

import argparse
import getpass
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# (source in this repo, destination in the Space)
FILES = [
    ("deploy/space/Dockerfile", "Dockerfile"),
    ("deploy/space/README.md", "README.md"),
    ("deploy/space/requirements.txt", "requirements.txt"),
    ("pyproject.toml", "pyproject.toml"),
    ("LICENSE", "LICENSE"),
    ("results/benchmark.json", "results/benchmark.json"),
]
FOLDERS = [
    ("proxima", "proxima"),
    ("server", "server"),
    ("web/dist", "web/dist"),
    ("indexes/agnews", "indexes/agnews"),
]
REQUIRED = ["indexes/agnews/meta.json", "web/dist/index.html", "results/benchmark.json"]


def stage(dest: Path) -> list[Path]:
    missing = [p for p in REQUIRED if not (ROOT / p).exists()]
    if missing:
        hints = {
            "indexes/agnews/meta.json": "run: python scripts\\build_index.py --out indexes\\agnews",
            "web/dist/index.html": "the built website is missing; copy web\\dist from the update zip",
            "results/benchmark.json": "run: python benchmarks\\run_benchmark.py --data data\\embeddings.npy --n 19500",
        }
        for m in missing:
            print(f"Missing {m}: {hints[m]}")
        sys.exit(1)

    for src, dst in FILES:
        target = dest / dst
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / src, target)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", "*.tmp")
    for src, dst in FOLDERS:
        shutil.copytree(ROOT / src, dest / dst, ignore=ignore)
    return sorted(p for p in dest.rglob("*") if p.is_file())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--space", required=True, help="your-username/space-name, e.g. gideonzionswer/proxima")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        staged = stage(Path(tmp))
        total = sum(p.stat().st_size for p in staged)
        print(f"Prepared {len(staged)} files, {total / 1e6:.1f} MB:")
        for p in staged:
            if p.parent.name not in ("assets",):
                print(f"  {p.relative_to(tmp).as_posix():45s} {p.stat().st_size / 1e6:7.2f} MB")
        if args.dry_run:
            print("\nDry run: nothing uploaded.")
            return

        from huggingface_hub import HfApi

        token = os.getenv("HF_TOKEN") or getpass.getpass("\nPaste your Hugging Face write token (hidden), then press Enter: ").strip()
        api = HfApi(token=token)
        user = api.whoami()["name"]
        print(f"Signed in as {user}")

        api.create_repo(args.space, repo_type="space", space_sdk="docker", exist_ok=True)
        print(f"Uploading to https://huggingface.co/spaces/{args.space} ...")
        api.upload_folder(
            folder_path=tmp,
            repo_id=args.space,
            repo_type="space",
            commit_message="Deploy Proxima",
            delete_patterns=["*"],  # make the Space match exactly what was staged
        )
        print("\nUploaded. The Space is now building; the first build takes about 5-10 minutes.")
        print(f"Watch it here: https://huggingface.co/spaces/{args.space}")


if __name__ == "__main__":
    main()
