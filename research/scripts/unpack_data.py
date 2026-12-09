"""Extract the original recordings from ../data/recordings/*.zip into research/data/raw/ where the loader expects them.

Every CSV is verified against the SHA-256 in data/original_inventory/recordings_manifest.csv. Existing files are kept.
Usage: python scripts/unpack_data.py [--recordings ../data/recordings]
"""
from __future__ import annotations

import argparse
import hashlib
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ZIP_ALIASES = {"caldulation hr live.zip": "live_session_2026-12-07.zip"}      # original name -> name in data/recordings


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--recordings", type=Path, default=ROOT.parent / "data" / "recordings")
    a = ap.parse_args(argv)
    man = pd.read_csv(ROOT / "data/original_inventory/recordings_manifest.csv")
    for _, r in man.iterrows():
        zip_name, member = r.original_path.split("!/")
        zp = a.recordings / ZIP_ALIASES.get(zip_name, zip_name)
        dst = ROOT / r.canonical_path
        if dst.exists():
            print(f"{r.recording_id}: present")
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zp) as z:
            data = z.read(member)
        sha = hashlib.sha256(data).hexdigest()
        if sha != r.sha256:
            raise SystemExit(f"{r.recording_id}: checksum mismatch for {member} in {zp.name}")
        dst.write_bytes(data)
        print(f"{r.recording_id}: extracted {dst.relative_to(ROOT)} ({len(data) / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
