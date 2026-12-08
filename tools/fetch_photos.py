"""Download the photos listed in tools/photos.json and check each against its recorded SHA-256.

    python tools/fetch_photos.py --out /path/to/photos

The photos are not in this repo. They come from Wikimedia Commons under the licences in the list. The
script waits between downloads and stops at the first refusal, because Commons limits how fast it may be asked.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--wait", type=float, default=20.0, help="seconds between downloads")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    photos = json.loads((HERE / "photos.json").read_text(encoding="utf-8"))
    bad = 0
    for n, p in enumerate(photos):
        dest = out / p["file"]
        if not dest.exists():
            req = urllib.request.Request(p["download"], headers={"User-Agent": "inpaint-compositor-fetch/0.1 (python-urllib)"})
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    dest.write_bytes(r.read())
            except urllib.error.HTTPError as e:
                print(f"{p['file']}: refused with HTTP {e.code}. Wait a while and run the script again; it skips what it has.")
                return 1
            if n + 1 < len(photos):
                time.sleep(args.wait)
        ok = hashlib.sha256(dest.read_bytes()).hexdigest() == p["sha256"]
        bad += not ok
        print(f"{p['file']}: {'ok' if ok else 'DIFFERENT FILE from the one the results were made with'}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
