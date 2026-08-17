"""Download 3GPP specifications from the ETSI mirror.

3gpp.org blocks automated downloads (403). ETSI publishes the identical 3GPP
specs and serves them to a normal browser user-agent. This module downloads a
curated set of Rel-17 NR/RAN specs into data/3gpp_docs/ so the FAISS index can
be rebuilt over a broader knowledge base.

Usage:
    PYTHONPATH=src python -m teleagent_rag.ingestion.spec_downloader
    PYTHONPATH=src python -m teleagent_rag.ingestion.spec_downloader --only 38.211 38.321
"""

import os
import time
import argparse
import urllib.request

_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
       "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")

# (3GPP number, ETSI number, group, version) — versions verified on ETSI (Rel-17).
SPECS = [
    ("38.211", "138211", "138200_138299", "17.9.0"),   # NR PHY: channels & modulation
    ("38.212", "138212", "138200_138299", "17.9.0"),   # NR PHY: multiplexing & coding
    ("38.213", "138213", "138200_138299", "17.9.0"),   # NR PHY procedures (control)
    ("38.214", "138214", "138200_138299", "17.9.0"),   # NR PHY procedures (data)
    ("38.321", "138321", "138300_138399", "17.9.0"),   # NR MAC
    ("38.322", "138322", "138300_138399", "17.4.0"),   # NR RLC
    ("38.323", "138323", "138300_138399", "17.5.0"),   # NR PDCP
    ("38.401", "138401", "138400_138499", "17.9.0"),   # NG-RAN architecture
    ("38.413", "138413", "138400_138499", "17.9.0"),   # NGAP
    ("38.423", "138423", "138400_138499", "17.9.0"),   # XnAP
]


def _url(num, group, version):
    maj, mid, minr = (int(x) for x in version.split("."))
    vf = f"{maj}.{mid:02d}.{minr:02d}_60"
    vflat = f"{maj}{mid:02d}{minr:02d}"
    return (f"https://www.etsi.org/deliver/etsi_ts/{group}/{num}/{vf}/"
            f"ts_{num}v{vflat}p.pdf")


def download(out_dir="data/3gpp_docs", only=None, probe=True):
    os.makedirs(out_dir, exist_ok=True)
    targets = [s for s in SPECS if not only or s[0] in only]
    print(f"[*] Downloading {len(targets)} specs from ETSI -> {out_dir}")
    ok = 0
    for tg, num, group, version in targets:
        dest = os.path.join(out_dir, f"ts_{num}_rel17.pdf")
        if os.path.exists(dest) and os.path.getsize(dest) > 50_000:
            print(f"  [skip] {tg} already present")
            ok += 1
            continue
        url = _url(num, group, version)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": _UA})
            with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
                f.write(r.read())
            size = os.path.getsize(dest) / 1e6
            if size < 0.05:
                raise IOError("file too small")
            print(f"  [ok]   {tg} v{version}  ({size:.1f} MB)")
            ok += 1
        except Exception as e:
            print(f"  [FAIL] {tg}: {e}")
        time.sleep(1)  # be polite to the server
    print(f"[*] Done: {ok}/{len(targets)} specs available in {out_dir}")
    return ok


def main():
    ap = argparse.ArgumentParser(description="Download 3GPP specs from ETSI")
    ap.add_argument("--out", default="data/3gpp_docs")
    ap.add_argument("--only", nargs="*", default=None,
                    help="subset of 3GPP numbers, e.g. 38.211 38.321")
    args = ap.parse_args()
    download(out_dir=args.out, only=args.only)


if __name__ == "__main__":
    main()
