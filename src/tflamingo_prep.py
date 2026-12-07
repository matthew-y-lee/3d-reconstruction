"""Pure-Python (numpy) port of the tFlamingorLite preprocessing used before tensor completion:

    tflamingo.generate_matrix  -> bin_contacts()        (per-cell contact counts for one chromosome)
    tflamingo.linear_transformation -> linear_transform()  (band-wise log-linear scaling)

It works on sparse coordinates (no dense N x N per cell), so it scales to large chromosomes and
hundreds of cells, and needs no R / Bioconductor (chromosome sizes are embedded below).

Faithfulness notes (deliberately reproduced from the R code):
  * bins are floor(pos / res) (0-based here; R uses +1), N = floor(chrom_size / res) + 1
  * each cis contact adds 1 to (i, j) and (j, i) (once on the diagonal)
  * every cell is rescaled to the mean total count over cells; missing_rate = 1 - nnz / N^2
  * only off-diagonal entries are transformed; the diagonal of the output is 0
  * the 'ifxy' covariate uses the diagonal of the FIRST cell (in R's numeric Cell_1..Cell_n
    order) for every cell, as in the R code
  * band = floor(dist / 5e6) + 1, model = lm_list[min(band, 8)]; NA coefficient -> 0
  * output value = exp(prediction) - 1
  * a cell with no off-diagonal contacts gives an all-zero map (the R code errors there)
"""
import gzip
import io
import numpy as np

CHROM_SIZES = {
    "hg19": dict(chr1=249250621, chr2=243199373, chr3=198022430, chr4=191154276, chr5=180915260,
                 chr6=171115067, chr7=159138663, chr8=146364022, chr9=141213431, chr10=135534747,
                 chr11=135006516, chr12=133851895, chr13=115169878, chr14=107349540,
                 chr15=102531392, chr16=90354753, chr17=81195210, chr18=78077248, chr19=59128983,
                 chr20=63025520, chr21=48129895, chr22=51304566, chrX=155270560),
    "mm10": dict(chr1=195471971, chr2=182113224, chr3=160039680, chr4=156508116, chr5=151834684,
                 chr6=149736546, chr7=145441459, chr8=129401213, chr9=124595110, chr10=130694993,
                 chr11=122082543, chr12=120129022, chr13=120421639, chr14=124902244,
                 chr15=104043685, chr16=98207768, chr17=94987271, chr18=90702639, chr19=61431566,
                 chrX=171031299),
}

# coefficients of tFlamingorLite/R/sysdata.rda lm_list: y ~ IF + dist + missing_rate + ifxy
# columns: intercept, log IF, log dist, missing_rate, ifxy   (band 8 ifxy is NA in R -> 0)
LM_COEF = np.array([
    [22.3305713357, 0.1848604230, -1.1115234764, 0.0254441283, 0.0003013505],
    [23.1179901750, 0.1780364160, -1.1173718138, -0.7802973953, 0.0004285149],
    [21.412915562, 0.204794877, -1.080716226, 0.478406731, 0.000354109],
    [20.7807595863, 0.1756788599, -1.0863901922, 1.3698405600, 0.0003067624],
    [25.007494120, 0.158669436, -1.121240875, -2.771289389, 0.000352143],
    [23.2054997886, 0.1844541506, -1.1163006907, -0.9279154114, 0.0003702052],
    [22.8408812593, 0.2959305716, -0.9955003923, -2.9501004293, 0.0005718147],
    [10.47904982, -0.01915125, -0.91089387, 10.47773328, 0.0],
])


def n_bins(assembly, chrom, res):
    return CHROM_SIZES[assembly][chrom] // int(res) + 1


# ----------------------------------------------------------------------------- reading
def _norm_chr(c):
    c = c.strip()
    return c if c.startswith("chr") else "chr" + c


def read_cis_contacts(path, chrom, fmt):
    """Return int64 array (n, 2) of (pos1, pos2) for cis contacts on `chrom`.

    fmt: 'tsv4'   chr pos chr pos (whitespace; '#' comment lines skipped)   [K562 inputs, Stevens,
                  snm3C]
         'dipc'   Dip-C .con:  'chr,pos,hap<TAB>chr,pos,hap' (haplotypes merged)
         'geocsv' Flyamer GEO csv: header 'chr1,chr2,pos1,pos2,...' with numeric chromosomes
    """
    op = gzip.open if str(path).endswith(".gz") else open
    target = _norm_chr(chrom)
    out = []
    with op(path, "rt") as f:
        if fmt == "geocsv":
            next(f)
        for line in f:
            if not line.strip() or line[0] == "#":
                continue
            if fmt == "dipc":
                a, b = line.split()[:2]
                a = a.split(","); b = b.split(",")
                c1, p1, c2, p2 = a[0], a[1], b[0], b[1]
            elif fmt == "geocsv":
                t = line.split(",")
                c1, c2, p1, p2 = t[0], t[1], t[2], t[3]
            else:
                t = line.split()
                c1, p1, c2, p2 = t[0], t[1], t[2], t[3]
            if c1 == c2 and _norm_chr(c1) == target:
                out.append((int(p1), int(p2)))
    return np.array(out, dtype=np.int64).reshape(-1, 2)


# ----------------------------------------------------------------------------- binning
class SparseSym:
    """Symmetric count matrix stored as full (both triangles) COO, sorted column-major
    (the order of Matrix::summary / which(arr.ind=TRUE) in R)."""

    def __init__(self, i, j, v, N):
        order = np.lexsort((i, j))          # by column, then row
        self.i, self.j, self.v, self.N = i[order], j[order], v[order], N

    def total(self):
        return float(self.v.sum())

    def diag(self):
        d = np.zeros(self.N)
        m = self.i == self.j
        d[self.i[m]] = self.v[m]
        return d

    def dense(self):
        M = np.zeros((self.N, self.N))
        M[self.i, self.j] = self.v
        return M


def bin_contacts(contacts, res, N):
    """Port of tflamingo generate_matrix: symmetric counts, diagonal counted once."""
    b = contacts // int(res)
    b = b[(b[:, 0] < N) & (b[:, 1] < N)]
    lo, hi = np.minimum(b[:, 0], b[:, 1]), np.maximum(b[:, 0], b[:, 1])
    key = lo * N + hi
    u, cnt = np.unique(key, return_counts=True)
    lo, hi = u // N, u % N
    off = lo != hi
    i = np.concatenate([lo, hi[off]]); j = np.concatenate([hi, lo[off]])
    v = np.concatenate([cnt, cnt[off]]).astype(np.float64)
    return SparseSym(i, j, v, N)


# ----------------------------------------------------------------------------- transform
def linear_transform(cells, res):
    """Port of tflamingo.linear_transformation. `cells` are SparseSym in R's Cell_1..Cell_n order.
    Returns list of (i, j, value) COO triplets (both triangles, off-diagonal) per cell."""
    totals = np.array([c.total() for c in cells])
    avg = totals.mean()
    N = cells[0].N
    scale = np.where(totals > 0, avg / np.where(totals > 0, totals, 1), 0.0)
    d1 = cells[0].diag() * scale[0]      # 'ifxy' uses cell 1's normalized diagonal (R quirk)
    out = []
    for c, s in zip(cells, scale):
        v = c.v * s
        miss = 1.0 - np.count_nonzero(v > 0) / float(N) / float(N)
        keep = (c.i != c.j) & (v > 0)
        i, j, v = c.i[keep], c.j[keep], v[keep]
        if len(v) == 0:
            out.append((i, j, v.astype(np.float64)))
            continue
        dist = np.abs(j - i).astype(np.float64) * res
        # R computes the band from exp(log(dist)), which rounds just below exact multiples of 5 Mb
        band = np.minimum(np.floor(np.exp(np.log(dist)) / 5e6).astype(int) + 1, len(LM_COEF)) - 1
        B = LM_COEF[band]
        ifxy = d1[i] * d1[j]
        pred = B[:, 0] + B[:, 1] * np.log(v) + B[:, 2] * np.log(dist) + B[:, 3] * miss + B[:, 4] * ifxy
        out.append((i, j, np.exp(pred) - 1.0))
    return out


def to_dense(triplet, N, lo=0, hi=None):
    """Dense block [lo:hi, lo:hi] of a transformed (or raw) COO map."""
    hi = N if hi is None else hi
    i, j, v = triplet
    m = (i >= lo) & (i < hi) & (j >= lo) & (j < hi)
    W = hi - lo
    D = np.zeros((W, W))
    D[i[m] - lo, j[m] - lo] = v[m]
    return D


def lrtc_order(n):
    """Tensor order used by the original pipeline: files RawCount_Cell_1..n sorted as strings."""
    names = sorted(f"RawCount_Cell_{k}.txt" for k in range(1, n + 1))
    return [int(s.split("_")[2].split(".")[0]) - 1 for s in names]   # 0-based R cell index
