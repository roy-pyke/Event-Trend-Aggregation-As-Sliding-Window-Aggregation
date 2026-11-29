"""Build the event streams used in the paper from the SuSe repository's real-world datasets.

    scripts/setup_suse.sh --fetch      # once: clones the SuSe repository into third_party/SuSe
    python3 scripts/prepare_data.py    # writes data/*.stream, data/*.probs and checks them against data/SHA256SUMS

The SuSe authors ship the NASDAQ and Citi Bike streams as UTF-16 text ("TYPE TIMESTAMP TYPE TIMESTAMP ..."); the
Citi Bike stream is split into two parts.  This script only re-encodes them (UTF-8, single spaces) so that every
tool reads the same bytes; the event sequence is unchanged.  data/nasdaq_keyed.stream (per-ticker, real minute
timestamps) is derived from the raw NASDAQ quotes by experiments/make_keyed_nasdaq.py.
"""
import hashlib
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUSE = os.environ.get("SUSE_DIR", os.path.join(ROOT, "third_party", "SuSe"))
DATA = os.path.join(ROOT, "data")
RW = os.path.join(SUSE, "real-world_datasets")


def decode(path):
    raw = open(path, "rb").read()
    return raw.decode("utf-16") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else raw.decode("utf-8")


def tokens(*paths):
    return " ".join("".join(decode(p) for p in paths).split())


def write(name, text):
    with open(os.path.join(DATA, name), "w", newline="\n") as f:
        f.write(text)
    print(f"wrote data/{name}")


def main():
    if not os.path.isdir(RW):
        sys.exit(f"{RW} not found: run scripts/setup_suse.sh --fetch first (or set SUSE_DIR)")
    os.makedirs(DATA, exist_ok=True)
    write("nasdaq.stream", tokens(os.path.join(RW, "NASDAQ", "NASDAQ_data_stream.txt")) + " \n")
    write("nasdaq.probs", tokens(os.path.join(RW, "NASDAQ", "NASDAQ_alphabet_probabilities.txt")) + " \n")
    write("citibike.stream", tokens(os.path.join(RW, "citi_bike", "citi_bike_data_stream_pt1.txt"),
                                    os.path.join(RW, "citi_bike", "citi_bike_data_stream_pt2.txt")))
    write("citibike.probs", tokens(os.path.join(RW, "citi_bike", "citi_bike_alphabet_probabilities.txt")) + " \n")
    subprocess.run([sys.executable, os.path.join(ROOT, "experiments", "make_keyed_nasdaq.py")], check=True)

    ok = True
    for line in open(os.path.join(DATA, "SHA256SUMS")):
        digest, name = line.split()
        got = hashlib.sha256(open(os.path.join(DATA, name), "rb").read()).hexdigest()
        ok &= got == digest
        print(f"{'ok      ' if got == digest else 'MISMATCH'} {name}")
    sys.exit(0 if ok else "some files differ from the versions used in the paper")


if __name__ == "__main__":
    main()
