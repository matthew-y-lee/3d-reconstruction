"""v018: per-pixel contact counts from the merged R6 pairs (readID column = barcode as A+B from read 2), and which
barcode order matches the GEO pixels: counts under the A+B labelling and under the swapped (B+A) labelling are each
correlated with the GEO per-pixel Hi-C contact-end counts (v014 pixel_qc.tsv, hic_n_fragment); the better order is
written as 'barcode'. Contacts = unique pairs that are trans or cis >= 1 kb.
Usage: python v018_pixel_stats.py <nodups.pairs.gz> <pixel_qc.tsv> <out dir>
"""
import sys, gzip, collections, numpy as np, pandas as pd
from scipy.stats import spearmanr
pf, qcf, out = sys.argv[1:4]
allp = collections.Counter(); con = collections.Counter(); cols = None
with gzip.open(pf, 'rt') as f:
    for line in f:
        if line[0] == '#':
            if line.startswith('#columns:'): cols = line.split()[1:]
            continue
        if cols is not None and not isinstance(cols, dict): cols = {c: i for i, c in enumerate(cols)}
        x = line.split('\t'); bc = x[cols['readID']]; allp[bc] += 1
        c1, p1, c2, p2 = x[cols['chrom1']], int(x[cols['pos1']]), x[cols['chrom2']], int(x[cols['pos2']])
        if c1 != c2 or abs(p2 - p1) >= 1000: con[bc] += 1
qc = pd.read_csv(qcf, sep='\t', index_col=0)
swap = lambda b: b[8:] + b[:8]
d = pd.DataFrame({'pairs_AB': pd.Series(allp), 'contacts_AB': pd.Series(con)}).fillna(0)
r_ab = spearmanr(qc.loc[qc.index.intersection(d.index), 'hic_n_fragment'], d.loc[qc.index.intersection(d.index), 'contacts_AB'])[0]
ds = d.copy(); ds.index = [swap(b) for b in d.index]
r_ba = spearmanr(qc.loc[qc.index.intersection(ds.index), 'hic_n_fragment'], ds.loc[qc.index.intersection(ds.index), 'contacts_AB'])[0]
order = 'A+B' if r_ab >= r_ba else 'B+A'
res = (d if order == 'A+B' else ds).rename(columns={'pairs_AB': 'unique_pairs', 'contacts_AB': 'contacts'})
res = qc.join(res, how='left').fillna({'unique_pairs': 0, 'contacts': 0})
res.index.name = 'barcode'; res.to_csv(f'{out}/v018_r6_pixel_contacts.tsv', sep='\t')
it = res[res.in_tissue == 1]
with open(f'{out}/v018_r6_pixel_contacts_summary.txt', 'w') as f:
    f.write(f'Spearman vs GEO hic_n_fragment: A+B {r_ab:.3f}, B+A {r_ba:.3f} -> barcode order {order}\n')
    f.write(f'in-tissue pixels {len(it)}: contacts median {it.contacts.median():.0f}, IQR {it.contacts.quantile(.25):.0f}-{it.contacts.quantile(.75):.0f}, total {it.contacts.sum():.0f}\n')
    f.write(f'unique pairs (all) in tissue: {it.unique_pairs.sum():.0f}; outside tissue: {res[res.in_tissue == 0].unique_pairs.sum():.0f}\n')
print(open(f'{out}/v018_r6_pixel_contacts_summary.txt').read())
