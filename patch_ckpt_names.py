#!/usr/bin/env python3
import os
from pathlib import Path

# old -> new
REPLACEMENTS = {
    "ulcnn_pat20_clean_snr.pt": "ulcnn_pat20_clean_snr.pt",
    # add more mappings if needed:
    # "cspmnet_faithful_best.pt": "cspmnet_pat20_clean_snr.pt",
}

ROOT = Path(".")
TARGET_EXTS = {".py", ".ipynb", ".txt", ".md"}

changed_files = []

for p in ROOT.rglob("*"):
    if not p.is_file():
        continue
    if p.suffix.lower() not in TARGET_EXTS:
        continue
    # skip virtual env / git / build dirs
    if any(part in {".git", ".venv", "venv", "__pycache__", "build", "dist"} for part in p.parts):
        continue

    try:
        text = p.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        # skip binary or non-utf8
        continue

    original = text
    for old, new in REPLACEMENTS.items():
        text = text.replace(old, new)

    if text != original:
        p.write_text(text, encoding="utf-8")
        changed_files.append(str(p))

print(f"Updated {len(changed_files)} files.")
for f in changed_files:
    print(" -", f)

print("\nDone.")