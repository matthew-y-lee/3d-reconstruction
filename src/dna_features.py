"""Per-bin DNA sequence features for one chromosome (bins = floor(pos / res), as tflamingo_prep).
  python dna_features.py chr21.fa.gz --res 300000 --n_bins 161 --out chr21_300kb_dna.npy
Features per bin (standardised over bins with sequence; all-N bins = 0 plus an N-fraction flag):
  N fraction, GC fraction, CpG observed/expected, soft-masked (repeat) fraction,
  32 canonical 3-mer frequencies   -> 36 columns. A .json with the column names is written alongside.
"""
import argparse
import gzip
import itertools
import json

import numpy as np


def read_fasta(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as f:
        return "".join(l.strip() for l in f if not l.startswith(">"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("fasta")
    p.add_argument("--res", type=int, required=True)
    p.add_argument("--n_bins", type=int, required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    seq = read_fasta(a.fasta)
    comp = str.maketrans("ACGT", "TGCA")
    kmers = sorted({min(k, k.translate(comp)[::-1]) for k in map("".join, itertools.product("ACGT", repeat=3))})
    kidx = {k: i for i, k in enumerate(kmers)}
    for k in list(kidx):
        kidx[k.translate(comp)[::-1]] = kidx[k]
    F = np.zeros((a.n_bins, 4 + len(kmers)), np.float64)
    for b in range(a.n_bins):
        s = seq[b * a.res:(b + 1) * a.res]
        if not s:
            F[b, 0] = 1.0
            continue
        soft = sum(c.islower() for c in s) / len(s)
        s = s.upper()
        n = s.count("N"); L = len(s) - n
        F[b, 0] = n / len(s)
        if L == 0:
            continue
        g, c = s.count("G"), s.count("C")
        F[b, 1] = (g + c) / L
        F[b, 2] = s.count("CG") * L / max(1, c * g)
        F[b, 3] = soft
        cnt = np.zeros(len(kmers))
        for i in range(len(s) - 2):
            j = kidx.get(s[i:i + 3])
            if j is not None:
                cnt[j] += 1
        F[b, 4:] = cnt / max(1, cnt.sum())
    ok = F[:, 0] < 1
    mu, sd = F[ok, 1:].mean(0), F[ok, 1:].std(0) + 1e-9
    F[:, 1:] = np.where(ok[:, None], (F[:, 1:] - mu) / sd, 0.0)
    np.save(a.out, F.astype(np.float32))
    json.dump(["N_frac", "GC", "CpG_oe", "repeat_frac"] + [f"kmer_{k}" for k in kmers],
              open(a.out.replace(".npy", ".json"), "w"))
    print(a.out, F.shape, f"{ok.sum()} bins with sequence")


if __name__ == "__main__":
    main()
