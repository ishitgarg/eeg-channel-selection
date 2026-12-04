"""Download the remaining THINGS-EEG2 subjects into official/.

Source: OSF component "Preprocessed EEG data" (anp5v) of https://osf.io/3jk45/
The *__63_channels.zip* files are the 63-electrode preprocessing already in use
for sub-01 and sub-02; the plain sub-NN.zip files are a different preprocessing
and are deliberately not used.

Each subject is ~3.76 GB zipped and ~4.2 GB extracted. The zip is deleted after
a successful extraction so peak disk use stays around 8 GB rather than 8x that.

Resumable: a subject whose extracted .npy files already exist is skipped, and a
partially downloaded zip continues from where it stopped.

    python download_subjects.py                 # sub-03 .. sub-10
    python download_subjects.py --subs 3 4 5    # just those
"""
from __future__ import annotations

import argparse
import shutil
import time
import urllib.request
import zipfile
from pathlib import Path

from config import RAW_DIR

# OSF file ids for the 63-channel preprocessed archives
LINKS = {
    "sub-01": "7gxvj", "sub-02": "ycfq3", "sub-03": "eqjbv", "sub-04": "y3ghr",
    "sub-05": "2we8r", "sub-06": "3c7hm", "sub-07": "k3xm7", "sub-08": "hr3p5",
    "sub-09": "jgh8q", "sub-10": "d6pmy",
}
URL = "https://osf.io/download/{}/"
EXPECTED = ("preprocessed_eeg_training.npy", "preprocessed_eeg_test.npy")


def already_done(sub: str) -> bool:
    d = RAW_DIR / f"{sub}__63_channels"
    return d.is_dir() and all((d / f).exists() for f in EXPECTED)


def download(sub: str, dest: Path, retries: int = 4):
    url = URL.format(LINKS[sub])
    for attempt in range(1, retries + 1):
        start = dest.stat().st_size if dest.exists() else 0
        req = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
        if start:
            req.add_header("Range", f"bytes={start}-")
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                total = int(r.headers.get("Content-Length", 0)) + start
                mode = "ab" if start and r.status == 206 else "wb"
                if mode == "wb":
                    start = 0
                done, t0, last = start, time.time(), time.time()
                with open(dest, mode) as f:
                    while True:
                        chunk = r.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
                        done += len(chunk)
                        if time.time() - last > 20:
                            mb = done / 2**20
                            rate = (done - start) / 2**20 / max(time.time() - t0, 1)
                            pct = f"{done/total*100:5.1f}%" if total else "  ?  "
                            print(f"    {sub} {pct} {mb:8.0f} MB  {rate:5.1f} MB/s",
                                  flush=True)
                            last = time.time()
            return True
        except Exception as e:
            print(f"    {sub} attempt {attempt}/{retries} failed: "
                  f"{type(e).__name__}: {e}", flush=True)
            time.sleep(5 * attempt)
    return False


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--subs", type=int, nargs="*",
                   default=list(range(3, 11)))
    p.add_argument("--keep-zip", action="store_true")
    a = p.parse_args()

    subs = [f"sub-{n:02d}" for n in a.subs]
    print(f"target: {', '.join(subs)}  ->  {RAW_DIR}\n")

    ok, failed = [], []
    for i, sub in enumerate(subs, 1):
        if already_done(sub):
            print(f"[{i}/{len(subs)}] {sub}: already extracted, skipping")
            ok.append(sub)
            continue

        zpath = RAW_DIR / f"{sub}__63_channels.zip"
        print(f"[{i}/{len(subs)}] {sub}: downloading (~3.8 GB)", flush=True)
        t0 = time.time()
        if not download(sub, zpath):
            print(f"    {sub}: FAILED after retries")
            failed.append(sub)
            continue
        print(f"    downloaded in {(time.time()-t0)/60:.1f} min, extracting", flush=True)

        try:
            with zipfile.ZipFile(zpath) as z:
                z.extractall(RAW_DIR)
        except zipfile.BadZipFile:
            print(f"    {sub}: corrupt zip, deleting so it re-downloads next run")
            zpath.unlink(missing_ok=True)
            failed.append(sub)
            continue

        # some archives nest the folder one level deep
        d = RAW_DIR / f"{sub}__63_channels"
        if not d.is_dir():
            for cand in RAW_DIR.rglob(f"{sub}__63_channels"):
                if cand.is_dir():
                    shutil.move(str(cand), str(d))
                    break
        if not already_done(sub):
            print(f"    {sub}: extracted but expected files missing")
            failed.append(sub)
            continue

        if not a.keep_zip:
            zpath.unlink(missing_ok=True)
        free = shutil.disk_usage(RAW_DIR).free / 2**30
        print(f"    {sub}: done ({free:.0f} GB free)\n", flush=True)
        ok.append(sub)

    print(f"\ncomplete: {len(ok)}  failed: {len(failed)}")
    if failed:
        print("failed:", ", ".join(failed), "-- re-run to retry")
    print("\nnext:  python data_prep.py     (rebuilds arrays for every subject present)")


if __name__ == "__main__":
    main()
