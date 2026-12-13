"""v030: one review PDF of the R6 Spatial-ATAC-Hi-C figures (v014-v017 reproduction of the paper's Fig. 2 and the
GAS/GAD diagnostics, v024 LSI, v026 scATAC embeddings, v029 tensor groups), one page per figure with its caption,
plus a title page.

    python v030_figure_review_pdf.py <figure dir> <out.pdf>
(figure dir holds the PNGs named in FIGS, from output/)
"""
import os
import sys
import textwrap

import matplotlib
matplotlib.use('Agg')
import matplotlib.image as mpimg  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

FIGS = [
    ('v014_r6_clusters.png', 'Figure 1. Reproduction of the paper\'s Fig. 2a,b: GAD and GAS pixel clusters (v014)',
     'Mouse brain R6, Spatial-ATAC-Hi-C (Wang et al. 2026, GEO GSE307620), 1,966 in-tissue pixels. Per-pixel Hi-C '
     'gene-associating domain (GAD) scores and ATAC gene activity scores (GAS) computed with SnapATAC2 make_gene_matrix, '
     'then Seurat LogNormalize + PCA + Louvain with the resolution scanned to the paper\'s 8 (GAD, a) and 7 (GAS, b) '
     'clusters. Left: clusters on the tissue; right: UMAP. GAS vs GAD cluster agreement ARI = 0.23. The tissue maps are '
     'salt-and-pepper with vertical/horizontal stripes rather than the paper\'s compact regions (diagnosed in Figures 3-5).'),
    ('v031_fig2_v015_projection.png', 'Figure 2. Reproduction of the paper\'s Fig. 2e,f: projection onto BICCN snATAC (v015)',
     'Cell identities for the R6 pixels by label transfer, following the paper\'s three steps (PCA, Seurat CCA transfer '
     'anchors, MapQuery). Reference: BICCN snATAC of brain slice 6 (Zu et al. 2023, GSE246791, 10% of labelled nuclei '
     'per sample), gene activity from gene body + 2 kb; labels = a 16-group coarsening of the reference subclasses made '
     'here. Each pixel gets the reference label its ATAC gene-activity profile most resembles. Top: label on the tissue '
     '(the 8 largest groups coloured, the other 8 grouped as "other labels") and the pixels on the reference UMAP. '
     'Bottom: one map per coloured group. STR D2 fills the striatum, L2/3 IT, L4/5 IT and L6 CT/L6b/NP follow the '
     'cortical layers, Oligo marks white-matter tracts (plus the low-depth barcode column 42). Recoloured for '
     'contrast (v031); the original ggplot version, with the prediction-score map and the grey reference nuclei, is '
     'figures/v015_r6_celltypes.png. Superseded by Figure 7, which uses the paper\'s Allen class labels.'),

    ('v016_r6_depth_markers.png', 'Figure 3. Why the Fig. 2a,b clusters are salt-and-pepper: depth stripes (v016)',
     'Rows 1-2: per-pixel log10 total counts and marker scores (Mbp, oligodendrocytes; Ppp1r1b, striatum; Satb2, '
     'cortex; Gfap, astrocytes; Neurod6, excitatory neurons) for GAS (ATAC) and GAD (Hi-C) on the tissue (axes = barcode '
     'array column and row). Row 3: ATAC fragments and Hi-C ends per pixel on the tissue, and ATAC vs Hi-C per pixel '
     '(log10). Sequencing depth varies in whole barcode rows and columns '
     'and the same stripes appear in the marker maps, so depth dominates LogNormalize + PCA.'),
    ('v016_r6_variants.png', 'Figure 4. Normalisation variants of the GAS/GAD clustering (v016)',
     'Clusters on the tissue for GAS (top) and GAD (bottom) with five normalisations: LogNormalize (the default), depth '
     'regressed out, SCTransform, TF-IDF/LSI, and LSI with barcode row/column means removed. Titles: spatial coherence '
     '(fraction of 4-neighbour pixel pairs in the same cluster) vs chance. SCTransform is best (0.74 / 0.65 vs 0.38 / '
     '0.34 for LogNormalize) and its clusters agree best with the projected cell types (ARI 0.24 / 0.25 vs 0.03 / 0.04). '
     'Row/column removal turns the clusters into stripes, because the tissue regions also run along rows/columns.'),
    ('v031_fig5_v016_sct_vs_projection.png', 'Figure 5. Unsupervised SCTransform clusters next to the projected labels (v016)',
     'Left: clusters of the ATAC gene activity scores (GAS) after SCTransform normalisation, PCA and Louvain; middle: '
     'the same for the Hi-C gene-associating domain scores (GAD). No reference or labels are used, and cluster colours '
     'are arbitrary IDs (ordered by size). Right: the v015 label transfer of Figure 2 for comparison. The unsupervised '
     'clusters recover the striatum block, the cortical band and the lower white-matter / other region, which is where '
     'the transferred striatal, cortical and other labels fall (ARI vs the projection 0.24 for GAS, 0.25 for GAD). '
     'Recoloured for contrast (v031).'),

    ('v017_r6_clusters.png', 'Figure 6. Fig. 2a,b following the paper\'s Methods literally, Seurat 5.1.0 (v017)',
     'Same as Figure 1 but with the Seurat version the paper used (5.1.0, own library) and its defaults, resolution '
     'scanned to 8 (GAD, a) and 7 (GAS, b) clusters; Seurat 5.1.0 requires NormalizeData before ScaleData, so the default '
     'LogNormalize is used. The result is still salt-and-pepper: spatial coherence 0.29 (GAD) and 0.34 (GAS), ARI vs the '
     'projected cell types 0.02 / 0.03. These clusters are not used downstream.'),
    ('v031_fig7_v017_classes.png', 'Figure 7. Fig. 2e,f at the paper\'s label level: Allen classes (v017)',
     'The v015 label transfer redone with Seurat 5.1.0 and labelled with Allen Brain Cell atlas class names, the level '
     'used in the paper (BICCN subclasses mapped to classes with the ABC atlas WMB-taxonomy 20231215 membership table). '
     'Top: class on the tissue (8 largest coloured, 10 small classes as "other labels") and pixels on the reference '
     'UMAP. Bottom: one map per coloured class. These are the cell-type labels used for every later grouping (Figures '
     '8-11), with the same colour per class throughout. Recoloured for contrast (v031); the original, with the '
     'prediction-score map, is figures/v017_r6_celltypes.png.'),

    ('v017_r6_class_map.png', 'Figure 8. Each Allen class on the tissue (v017)',
     'Top left: all in-tissue pixels coloured by predicted Allen class (counts in the legend). Other panels: one class '
     'each, coloured by prediction score (dark blue low, yellow high). CNU-LGE GABA fills the striatum with high '
     'confidence; IT-ET Glut and NP-CT-L6b Glut follow the cortical layers; OPC-Oligo marks white-matter tracts plus a '
     'low-depth vertical stripe (barcode column 42) that is excluded later.'),
    ('v024_r6_lsi_embedding.png', 'Figure 9. The ATAC LSI embedding behind the v023 metapixels (v024)',
     '1,501 QC pixels. Embedding: 30 LSI components (TF-IDF + SVD) of per-pixel Tn5 insertions in 30 kb bins, with '
     'each component\'s barcode row and column means removed (the "lsi_rc" variant used for the v023 metapixels). '
     'Colours are the Allen classes of Figure 7. Top row: LSI1 vs LSI2 and LSI2 vs LSI3 by class; the 7 classes on the '
     'tissue. Bottom row: LSI1-3 as red/green/blue (rank-scaled) on the tissue; the 32 IT-ET Glut metapixels (balanced '
     'k-means within the class), one colour per metapixel; per class, the fraction of each pixel\'s 15 nearest '
     'neighbours (cosine, 30 components) that share its class (coloured) vs chance = the class\'s share of pixels '
     '(grey). Overall agreement 0.33 vs chance 0.20: the LSI separates cell types only weakly, and the metapixels are '
     'spread across the cortex rather than forming compact patches.'),
    ('v026_r6_atac_embeddings.png', 'Figure 10. Published scATAC embeddings compared on the R6 pixels (v026)',
     'Columns: the v023 LSI; SnapATAC2 spectral embedding (500 bp tiles, 100k features); scOpen regularised NMF (30 '
     'factors); MAGIC diffusion (t = 3) of the scOpen-imputed top 5,000 tiles; PCA of gene-activity scores; the '
     'SnapATAC2 embedding averaged with its 8 grid neighbours. "_nodepth": components whose |Spearman| with log '
     'insertions is >= 0.5 were dropped. Rows: UMAP coloured by Allen class (title: 15-NN class agreement vs chance); '
     'UMAP coloured by Leiden cluster (resolution giving ~8 clusters; ARI vs class); the Leiden clusters on the tissue '
     '(spatial coherence vs chance). The v023 LSI clusters are horizontal barcode-row stripes. SnapATAC2 with depth '
     'components dropped separates a striatum block, cortex and a lower-left (white matter / other) region (agreement '
     '0.45, ARI 0.29, coherence 0.65 vs 0.22). scOpen scores 0.51 before depth removal but 0.28 after it, so its gain '
     'was depth-driven. MAGIC produces artificial strings. Gene-activity PCA is circular (the class labels were '
     'projected from gene activity) and spatial smoothing uses position. The groups built from SnapATAC2 were later '
     'set aside: the ADMM run keeps the v023 cell-type groups.'),
    ('v031_fig10_snap_spatial.png', 'Figure 10b. The snap_spatial clusters of Figure 10 against the Allen classes (v031)',
     'snap_spatial = the SnapATAC2 spectral embedding of 500 bp ATAC tiles, averaged over each pixel\'s 8 grid '
     'neighbours, then Leiden clustering (8 clusters); no labels are used to make it, but tissue position is (through '
     'the neighbour averaging). Top: UMAP coloured by Allen class (Figure 7 colours) and by Leiden cluster; Leiden '
     'clusters on the tissue. Bottom: Allen class on the same 1,501 pixels; for each Leiden cluster, the fraction of '
     'its pixels in each class. Only two clusters are dominated by one class: L6 (striatum, 82% CNU-LGE GABA) and L0 '
     '(upper cortex, 68% IT-ET Glut plus 24% NP-CT-L6b Glut). The others mix classes (e.g. L2, 376 pixels: 27% IT-ET, 23% '
     'CNU-HYa GABA, 20% OPC-Oligo, 19% Astro-Epen). The clusters are anatomical regions rather than cell types: each '
     'pixel holds several cells, and the smoothing makes neighbouring pixels alike. UMAP recomputed with the v026 '
     'settings (cosine, 15 neighbours, seed 0).'),
    ('v029_r6_tensor_groups.png', 'Figure 11. The 7 cell-type groups used for the Tensor-FLAMINGO tensors (v029)',
     'Pixels kept from the Allen classes of Figure 7: the 7 classes with >= 80 pixels, label-transfer confidence >= 0.3, '
     'low-depth barcode column 42 excluded; 1,501 of 1,966 in-tissue pixels. Top left: the 7 groups; other in-tissue '
     'pixels in light grey. Other panels: one group each, coloured by label-transfer confidence (scale starts at the '
     '0.3 cutoff). These pixels make up the 50 tensors of the v027 ADMM run (still pending): 7 cell-type tensors '
     '(slices = the LSI metapixels of Figure 9), a class pseudobulk, 21 random mixed-type controls and 21 same-class '
     'random controls.'),
]


def main(fig_dir, out):
    with PdfPages(out) as pdf:
        f = plt.figure(figsize=(11, 8.5))
        f.text(0.08, 0.85, 'R6 Spatial-ATAC-Hi-C: cell-type groups for Tensor-FLAMINGO', fontsize=18, weight='bold')
        f.text(0.08, 0.80, 'Figures from the 2026-12-06/07 sessions, for review', fontsize=12)
        y = 0.74
        for fn, title, _ in FIGS:
            f.text(0.10, y, f'{title}   [{fn}]', fontsize=9.5); y -= 0.045
        f.text(0.08, 0.16, '\n'.join(textwrap.wrap(
            'Code and inputs to reproduce each figure are in the code/ and inputs/ folders next to this PDF; see '
            'README.md there.', 110)), fontsize=10)
        pdf.savefig(f); plt.close(f)
        for fn, title, cap in FIGS:
            img = mpimg.imread(os.path.join(fig_dir, fn))
            h, w = img.shape[:2]
            f = plt.figure(figsize=(11, 8.5))
            f.text(0.04, 0.965, title, fontsize=13, weight='bold', va='top')
            cap_lines = textwrap.wrap(cap, 175)
            cap_h = 0.017 * len(cap_lines) + 0.02
            box_top, box_bot = 0.93, cap_h + 0.03
            ax_h = box_top - box_bot
            ax_w = min(0.92, ax_h * (8.5 / 11) * w / h)
            ax = f.add_axes([(1 - ax_w) / 2, box_bot, ax_w, ax_h])
            ax.imshow(img); ax.axis('off')
            f.text(0.04, cap_h + 0.005, '\n'.join(cap_lines), fontsize=8.2, va='top', linespacing=1.35)
            pdf.savefig(f, dpi=200); plt.close(f)
    print(out)


if __name__ == '__main__':
    main(*sys.argv[1:3])
