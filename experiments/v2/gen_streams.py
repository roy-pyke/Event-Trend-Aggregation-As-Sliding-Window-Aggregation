"""Synthetic streams for the v2 experiments (ABXS format, see abxs.py).

  mmpp  out.bin N lam_low lam_high mean_low mean_high [alphabet] [seed]
        two-state Markov-modulated Poisson process: rates lam_low / lam_high events per time unit, exponential
        sojourn times with means mean_low / mean_high time units; i.i.d. uniform types.  ts in integer time units.
  keyed out.bin N K rate zipf_s [alphabet] [seed]
        N events at Poisson rate `rate` per time unit, keys 0..K-1 drawn uniformly (zipf_s = 0) or with Zipf(s)
        popularity (ranks shuffled), i.i.d. uniform types.
  uniform out.bin N rate [alphabet] [seed]
        N events at Poisson rate `rate`, i.i.d. uniform types (no keys).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402

import abxs  # noqa: E402


def types_of(rng, n, alphabet):
    codes = np.frombuffer(alphabet.encode(), dtype=np.uint8)
    return codes[rng.integers(0, len(codes), size=n)]


def poisson_ts(rng, n, rate):
    return np.floor(np.cumsum(rng.exponential(1.0 / rate, size=n))).astype(np.uint64)


def main():
    kind, out = sys.argv[1], sys.argv[2]
    a = sys.argv[3:]
    if kind == "mmpp":
        n, lam_lo, lam_hi, m_lo, m_hi = int(a[0]), float(a[1]), float(a[2]), float(a[3]), float(a[4])
        alphabet = a[5] if len(a) > 5 else "ABCD"
        rng = np.random.default_rng(int(a[6]) if len(a) > 6 else 1)
        ts = np.empty(n, dtype=np.float64)
        t, i, high = 0.0, 0, False
        while i < n:
            dur = rng.exponential(m_hi if high else m_lo)
            lam = lam_hi if high else lam_lo
            k = rng.poisson(lam * dur)
            k = min(k, n - i)
            ts[i:i + k] = np.sort(t + rng.random(k) * dur)
            i += k
            t += dur
            high = not high
        ts = np.floor(ts).astype(np.uint64)
        abxs.write(out, ts, types_of(rng, n, alphabet),
                   meta={"dataset": "MMPP", "lam_low": lam_lo, "lam_high": lam_hi, "mean_low": m_lo, "mean_high": m_hi, "alphabet": alphabet})
    elif kind == "keyed":
        n, K, rate, s = int(a[0]), int(a[1]), float(a[2]), float(a[3])
        alphabet = a[4] if len(a) > 4 else "ABCD"
        rng = np.random.default_rng(int(a[5]) if len(a) > 5 else 1)
        if s == 0:
            keys = rng.integers(0, K, size=n, dtype=np.uint32)
        else:
            p = 1.0 / np.arange(1, K + 1, dtype=np.float64) ** s
            p /= p.sum()
            ranks = rng.choice(K, size=n, p=p)
            perm = rng.permutation(K).astype(np.uint32)
            keys = perm[ranks]
        abxs.write(out, poisson_ts(rng, n, rate), types_of(rng, n, alphabet), keys,
                   meta={"dataset": "keyed synthetic", "K": K, "rate": rate, "zipf_s": s, "alphabet": alphabet})
    elif kind == "uniform":
        n, rate = int(a[0]), float(a[1])
        alphabet = a[2] if len(a) > 2 else "ABCD"
        rng = np.random.default_rng(int(a[3]) if len(a) > 3 else 1)
        abxs.write(out, poisson_ts(rng, n, rate), types_of(rng, n, alphabet), meta={"dataset": "uniform synthetic", "rate": rate, "alphabet": alphabet})
    else:
        raise SystemExit(__doc__)
    print("wrote", out)


if __name__ == "__main__":
    main()
