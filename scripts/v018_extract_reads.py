"""v018: barcode extraction for raw Spatial-ATAC-Hi-C reads (Wang et al. 2026 layout), reading an interleaved FASTQ
stream (fastq-dump --split-spot -Z: read 1 then read 2 of each spot) on stdin.
Read 2 = 22 nt + barcode B (8) + linker 1 (30, ATCCACGTGCTTGAGAGGCCAGAGCATTCG) + barcode A (8) + linker 2 (30,
GTGGCCGATGTTTCGCATCGGCGTACGACT) + Tn5 ME (AGATGTGTATAAGAGACAG) + genomic (~34 nt). Read 1 = genomic (151 nt).
Kept: spots whose read 2 has both linkers (first 15 nt, exact; linker 1 start within 26..34) and the ME after linker 2,
with barcode A+B in the 2,500-barcode whitelist and >= 20 nt genomic after the ME (the paper's bbduk step keeps reads
with both linkers). Read 1 is cut at the first Tn5 ME reverse complement (CTGTCTCTTATACACATCT), if any, and kept if
>= 20 nt. Written: two FASTQs (genomic read 1, genomic read-2 part) whose names end in ':<barcode A+B>', so the barcode
survives alignment and pairtools (--readid-transform). Barcode order A+B vs B+A is resolved later against the GEO
per-pixel counts (both orders are in the whitelist).
Usage: fastq-dump ... -Z | python v018_extract_reads.py --whitelist wl.txt --out prefix
"""
import sys, gzip, argparse, collections
p = argparse.ArgumentParser(); p.add_argument('--whitelist', required=True); p.add_argument('--out', required=True)
a = p.parse_args()
wl = set(open(a.whitelist).read().split())
L1, L2, ME, MERC = 'ATCCACGTGCTTGAG', 'GTGGCCGATGTTTCG', 'AGATGTGTATAAGAGACAG', 'CTGTCTCTTATACACATCT'
o1 = gzip.open(a.out + '_R1.fastq.gz', 'wt', compresslevel=1); o2 = gzip.open(a.out + '_R2.fastq.gz', 'wt', compresslevel=1)
n = collections.Counter(); inp = sys.stdin
while True:
    h1 = inp.readline()
    if not h1: break
    s1 = inp.readline().rstrip(); inp.readline(); q1 = inp.readline().rstrip()
    h2 = inp.readline(); s2 = inp.readline().rstrip(); inp.readline(); q2 = inp.readline().rstrip()
    n['spots'] += 1
    i = s2.find(L1, 26, 50)
    if i < 0 or i > 34: continue
    j = s2.find(L2, i + 36, i + 60)       # linker 2 expected at i + 38
    if j < 0: n['no_linker2'] += 1; continue
    n['linkers'] += 1
    bc = s2[j - 8:j] + s2[i - 8:i]
    if bc not in wl: continue
    n['barcode_ok'] += 1
    k = s2.find(ME, j + 28, j + 55)        # ME expected at j + 30
    if k < 0: continue
    g2, g2q = s2[k + 19:], q2[k + 19:]
    c = s1.find(MERC)
    if c >= 0: s1, q1 = s1[:c], q1[:c]
    if len(g2) < 20 or len(s1) < 20: n['too_short'] += 1; continue
    rid = h1[1:].split()[0].rsplit('/', 1)[0] + ':' + bc
    o1.write(f'@{rid}\n{s1}\n+\n{q1}\n'); o2.write(f'@{rid}\n{g2}\n+\n{g2q}\n'); n['kept'] += 1
o1.close(); o2.close()
sys.stderr.write('\t'.join(f'{k}={v}' for k, v in n.items()) + '\n')
with open(a.out + '_extract_stats.tsv', 'w') as f:
    for k, v in n.items(): f.write(f'{k}\t{v}\n')
