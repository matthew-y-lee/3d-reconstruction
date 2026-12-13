"""v043: chr22 TAD list and the text slides appended to the editable K562 deck.

TADs: from the v035 boundary calls on the 30 kb imputed chr22 maps (insulation score, Crane et al. 2015; window 10 bins
= 300 kb, local minima within +-3 bins, strength >= 0.1). A TAD is the span between two consecutive boundaries of a map;
spans that are mostly unmappable (> 50% of bins with no read in any cell) are dropped. ADMM-150 and network TADs are
paired when both ends agree within 1 bin (30 kb). Active-promoter genes (ENCODE K562 ChromHMM active TSS, hg19) are
listed per TAD.
Writes <out>/v043_chr22_tads_population.tsv (every TAD of the population maps), v043_chr22_tads_per_cell.tsv (counts
per map) and v043_extra_slides.json (slides for v043_build_pptx.py --extra).
    python v043_extra_slides.py --tads_dir output --genes ACTIVE_TSS.bed --out D
"""
import argparse
import csv
import json
import os

import numpy as np

BIN = 30000


def tads(bounds, valid):
    b = sorted(bounds)
    out = []
    for s, e in zip(b[:-1], b[1:]):
        if e - s >= 2 and valid[s:e].mean() >= 0.5:
            out.append((s, e))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--tads_dir', required=True); p.add_argument('--genes', required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    valid = np.load(os.path.join(a.tads_dir, 'v035_tads_chr22.npz'))['valid']
    B = {}
    for r in csv.DictReader(open(os.path.join(a.tads_dir, 'v035_tads_chr22_boundaries.tsv')), delimiter='\t'):
        B.setdefault((r['map'], r['source']), []).append(int(r['bin0']))
    summ = [r for r in csv.DictReader((l for l in open(os.path.join(a.tads_dir, 'v035_tads_chr22.tsv'))
                                       if not l.startswith('#')), delimiter='\t')]
    genes = [(int(l.split()[1]), l.split()[3]) for l in open(a.genes) if l.strip()]

    # ---- population TAD list (ADMM and network, paired)
    ta, tn = tads(B[('pop', 'admm')], valid), tads(B[('pop', 'net')], valid)
    rows, used = [], set()
    for s, e in ta:
        m = next((j for j, (s2, e2) in enumerate(tn) if abs(s2 - s) <= 1 and abs(e2 - e) <= 1 and j not in used), None)
        if m is not None:
            used.add(m)
        rows.append((s, e, True, m is not None))
    rows += [(s, e, False, True) for j, (s, e) in enumerate(tn) if j not in used]
    rows.sort()
    tsv = os.path.join(a.out, 'v043_chr22_tads_population.tsv')
    with open(tsv, 'w') as fh:
        fh.write('# chr22 TADs on the population (mean of 19 cells) 30 kb imputed maps, hg19. Boundaries: v035 insulation '
                 'caller. in_admm / in_network: the TAD (both ends within 1 bin) is found on the ADMM-150 / network map.\n')
        fh.write('tad\tstart_bp\tend_bp\tsize_kb\tbin_start\tbin_end\tin_admm\tin_network\tn_active_tss\tactive_tss_genes\n')
        table = []
        for k, (s, e, ia, inet) in enumerate(rows, 1):
            g = sorted({n for x, n in genes if s * BIN <= x < e * BIN})
            fh.write(f'TAD{k}\t{s * BIN}\t{e * BIN}\t{(e - s) * 30}\t{s}\t{e}\t{int(ia)}\t{int(inet)}\t{len(g)}\t{",".join(g)}\n')
            gs = ', '.join(g[:4]) + (f' +{len(g) - 4}' if len(g) > 4 else '')
            table.append([f'TAD{k}', f'{s * BIN / 1e6:.2f}–{e * BIN / 1e6:.2f}', (e - s) * 30,
                          'yes' if ia else '—', 'yes' if inet else '—', gs])
    n_both = sum(1 for r in rows if r[2] and r[3])
    with open(os.path.join(a.out, 'v043_chr22_tads_per_cell.tsv'), 'w') as fh:
        fh.write('map\tboundaries_admm\tboundaries_network\tshared\tfrac_network_shared\tfrac_shared_by_chance\t'
                 'insulation_corr\ttads_admm\ttads_network\n')
        for r in summ:
            fh.write(f"{r['map']}\t{r['n_admm']}\t{r['n_net']}\t{r['n_shared']}\t{r['frac_net_shared']}\t"
                     f"{r['frac_shared_chance']}\t{r['corr_insulation']}\t{len(tads(B[(r['map'], 'admm')], valid))}\t"
                     f"{len(tads(B[(r['map'], 'net')], valid))}\n")
    cells = [r for r in summ if r['map'].startswith('cell')]
    fr = np.array([float(r['frac_net_shared']) for r in cells]); ch = np.array([float(r['frac_shared_chance']) for r in cells])
    nb = np.array([int(r['n_admm']) for r in cells])
    pop = next(r for r in summ if r['map'] == 'pop')

    slides = []
    slides.append(dict(title='Part G. TADs, the STORM imaging data, and why the network matches ADMM',
                       body='Supplementary slides: the chr22 TAD calls behind Figure 31, how the STORM chromatin-tracing '
                            'data used in Figure 33 were generated, and why the unrolled network recovers the imaging '
                            'and Hi-C data as well as ADMM-150.', size=16))
    slides.append(dict(
        title='chr22 TADs identified (test chromosome, 30 kb, hg19)',
        body='\n'.join([
            '**How they were called**',
            '- Imputed 30 kb maps of chr22 (held-out test chromosome) from ADMM-150 and from the full network, for each of the 19 cells and for the population (mean of the 19 cells).',
            '- Insulation score (Crane et al. 2015): mean log10(1 + IF) in a 300 kb sliding square; boundaries = local minima within ±3 bins with strength ≥ 0.1; 1,089 of 1,711 bins are mappable.',
            '- A TAD is the span between two consecutive boundaries; a network boundary is "shared" if it lies within 1 bin (30 kb) of an ADMM boundary.',
            '**What was found**',
            f"- Population maps: {pop['n_admm']} ADMM-150 boundaries and {pop['n_net']} network boundaries, {pop['n_shared']} shared ({float(pop['frac_net_shared']) * 100:.0f}% of network boundaries; {float(pop['frac_shared_chance']) * 100:.0f}% expected by chance); insulation tracks correlate {float(pop['corr_insulation']):.3f}.",
            f'- {len(rows)} population TADs in total: {n_both} found on both maps, {sum(1 for r in rows if r[2] and not r[3])} only on ADMM, {sum(1 for r in rows if r[3] and not r[2])} only on the network (full list on the next slides and in v043_chr22_tads_population.tsv).',
            f'- Single cells: {nb.min()}–{nb.max()} ADMM boundaries per cell; {fr.min() * 100:.0f}–{fr.max() * 100:.0f}% of network boundaries shared (chance {ch.mean() * 100:.0f}%).',
            '- Figure 31 shows the 4.4 Mb window chr22:35.58–40.02 Mb (bins 1186–1334) with active genes.']),
        size=12))
    per = 23
    for k in range(0, len(table), per):
        part = table[k:k + per]
        slides.append(dict(
            title=f'chr22 population TADs ({k + 1}–{k + len(part)} of {len(table)}), hg19',
            table=[['TAD', 'chr22 Mb', 'kb', 'ADMM-150', 'network', 'active-promoter genes (ENCODE K562)']] + part,
            col_w=[0.8, 1.6, 0.7, 1.1, 1.0, 6.9], size=10,
            notes='Both ends within 1 bin = same TAD. Genes: K562 ChromHMM active TSS (Broad), hg19 refGene names.'))

    slides.append(dict(
        title='How the STORM optical data were generated (Bintu et al., Science 2018)',
        body='\n'.join([
            '**Chromatin tracing by multiplexed sequential FISH**',
            '- Target: a 2 Mb region of chromosome 21 (chr21:28–30 Mb, hg38; chr21:29.37–31.32 Mb in hg19) in K562 cells, divided into 65 consecutive 30 kb segments — the same 30 kb bins as the Tensor-FLAMINGO structures.',
            '- Oligopaint probe library: every segment is covered by its own pool of primary oligo probes, each carrying a segment-specific readout sequence.',
            '- Sequential imaging: in each hybridisation round one fluorescent readout probe lights up one segment; the cells are imaged in 3D, the signal is removed, and the next segment is imaged — 65 rounds trace the whole region in each cell.',
            '- Each spot is fitted to a 3D position with nanometre-scale precision, giving x, y, z for every 30 kb segment of every traced chromosome (one trace per chromosome copy). Super-resolution STORM images of the same region were taken to show the fine structure; the Tensor-FLAMINGO paper calls this dataset "STORM".',
            '- Segments that were not detected are missing. The public table (github.com/BogdanBintu/ChromatinImaging) has 13,997 K562 traces.',
            '**How it is used as a benchmark here**',
            '- QC as in the Tensor-FLAMINGO paper: traces with > 50% missing segments are dropped (12,119 kept). Each trace gives a 65 × 65 matrix of 3D distances.',
            '- STORM cells are different cells from the snHi-C cells, so each snHi-C structure is matched to the 20 traces whose distance matrices correlate best with that cell\'s input contacts (Spearman, contact count vs −distance), and scored by Spearman against those 20.',
            '- Only 9 of the 19 snHi-C cells have contacts in this region (the paper used 16), so the benchmark has 9 × 20 = 180 matched pairs.']),
        size=12))
    slides.append(dict(
        title='Why the network recovers the imaging and Hi-C data as well as ADMM',
        body='\n'.join([
            '**The network is ADMM with a learned threshold, not a black box**',
            '- Each of its 9–10 layers repeats one ADMM step exactly: FFT across the cells, an eigendecomposition per frequency slice, shrinkage of the eigenvalues, inverse FFT, and the dual update on the observed contacts. Only the shrinkage rule is learned (a threshold and a 16-unit MLP per layer, about 800 parameters in all).',
            '- Layer k is trained to reproduce ADMM\'s own iterate at a chosen iteration, so 9–10 layers reach what ADMM reaches in about 22 iterations, and the output stays close to the ADMM-150 tensor: Spearman 0.93 (near pairs) / 0.84 (all pairs) on chr21 for the 4-chromosome network.',
            '- Because the operations are those of ADMM, the network carries over to chromosomes and cells it never saw: the network trained without chr21 scores the same on chr21.',
            '**FLAMINGO then limits what can differ**',
            '- The 3D structure uses a shared 300 kb backbone, so distances between domains are fixed; the 30 kb tensor shapes only the inside of each domain. Network and ADMM structures agree at 0.80–0.81, close to ADMM against itself with another random seed (0.85).',
            '**Result on chr21 (Figure 33)**',
            '- STORM, paper protocol (median of 9 cells): ADMM-150 0.42; network 4-chrom 0.40; full 0.38; chr21 held out 0.38 (no difference, paired Wilcoxon p ≥ 0.13).',
            '- Bulk K562 Hi-C, Accuracy (global): 0.57 for every method; measured subset: network 0.76–0.78 vs ADMM 0.75.',
            '- At about 3–4 min per chromosome instead of about 2 h for ADMM-150.',
            '**Limits**',
            '- No method is cell-specific: each structure fits its own 20 matched traces only 0.01–0.03 better than other cells\' sets.',
            '- Genomic distance alone scores higher (STORM 0.60, Hi-C 0.68).',
            '- Fine-tuning on the STORM data raised held-out correlation (0.19 → 0.30) mainly by smoothing toward the population map.']),
        size=11))
    json.dump(slides, open(os.path.join(a.out, 'v043_extra_slides.json'), 'w'), indent=1, ensure_ascii=False)
    print('wrote', tsv, len(rows), 'TADs;', len(slides), 'slides')


if __name__ == '__main__':
    main()
