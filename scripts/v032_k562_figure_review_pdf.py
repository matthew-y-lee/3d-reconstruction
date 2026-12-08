"""v032: one review PDF of every K562 figure of the Tensor-FLAMINGO surrogate work, with captions and
interpretation: the reference pipeline (ADMM + FLAMINGO), the transformer surrogates at 300 kb and what was added to
them, the learned-step model, cost, downstream 3D structures, and the unrolled ADMM network from its design to the
full 20-chromosome model. One page per figure, a title page with the list, and a section divider before each part.

    python v032_k562_figure_review_pdf.py <figure dir> <out.pdf>
(figure dir holds the PNGs named in FIGS; the review bundle's figures/ folder)
"""
import os
import sys
import textwrap

import matplotlib
matplotlib.use('Agg')
import matplotlib.image as mpimg  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

S = 'section'
FIGS = [
    (S, 'Overview', 'One figure that places every architecture next to the baselines and the best model.'),
    ('v032_k562_architecture_lineage.png',
     'Figure 1. Every surrogate architecture tried, against baselines and the best model (v032)',
     'All numbers are read from the saved result tables. (a) 300 kb chr21, 19 cells, five folds of held-out cells, the '
     'same 96-bin windows and the same scorer (AUROC = top 10% of observed/expected treated as positives). Baseline '
     'architecture: an axial transformer on the raw input (0.670). Adding DNA sequence (0.674) or a convolution on the '
     'attention scores (0.667) changes nothing; adding the pooled population input lifts it to 0.79, which is only '
     'level with a per-distance linear fit of the raw input (0.785). A learned multi-iteration ADMM step, chained from '
     'the raw input, reaches only 0.616. Starting the transformer from an ADMM iterate works (X_10: 0.939) but then the '
     'network is barely better than that iterate (ADMM 10 iterations: 0.926). The unrolled ADMM network (best, 0.971) '
     'uses only the raw input and beats everything except ADMM run for 25 iterations (0.992). (b) 30 kb chr21, held-out '
     'cells, 128-bin window protocol: the windowed transformer fails (AUROC 0.54, Spearman 0.03) because the 30 kb ADMM '
     'tensor depends on whole-chromosome eigendecompositions it cannot see; the unrolled network (0.988 / 0.853) is level '
     'with ADMM at 22 iterations (0.989 / 0.863). (c) 30 kb, held-out chromosomes, by training set: validation chr20 '
     '(open) and test chr22 (filled). More training chromosomes raise validation, but test chr22 stays at 0.80-0.84; the '
     '4-chromosome cluster model is closest to ADMM at 22 iterations (dashed line, 0.845). Dotted line: ADMM at 10 '
     'iterations, the equal-compute baseline (0.561).'),

    (S, 'Part A. The reference pipeline being replaced',
     'Tensor-FLAMINGO on K562 snHi-C chr21 (19 cells): low-rank tensor completion by ADMM at 300 kb and 30 kb, then '
     'FLAMINGO 3D reconstruction. The 30 kb ADMM (about 3 h on chr21) is the step the networks try to replace.'),
    ('pre_lrtc_progression_300kb.png', 'Figure 2. ADMM tensor completion over iterations, 300 kb',
     'K562 chr21, 161 x 161 bins, 19 cells; Cell 1 (top) and the population mean (middle) at ADMM steps 1-150; bottom: '
     'share of entries with IF >= 1. The density jumps from 1.7% (raw, population) to 21.5% after one step and plateaus '
     'by step 25-50 (32.7% at 150). 42 bins (p-arm and centromere) have no reads in any cell and stay zero, so 54.6% is '
     'the ceiling. The completed tensor matched the pipeline output to float32 rounding (verification_report.txt).'),
    ('pre_lrtc_progression_30kb.png', 'Figure 3. ADMM tensor completion over iterations, 30 kb',
     'Same as Figure 2 at 30 kb (1605 x 1605 bins). The input is far sparser (0.2% of entries for Cell 1); the density '
     'reaches 4.9% by step 25 and does not change afterwards, but the values off the observed set keep changing until '
     'about iteration 30 (Spearman of X_30 vs final 0.976). This 150-iteration solve, 10,723 s on 6 cores, is the target '
     'for all 30 kb surrogates.'),
    ('pre_flamingo_progression_300kb.png', 'Figure 4. FLAMINGO backbone matrix completion after tensor completion',
     'FLAMINGO\'s own completion of the 300 kb distance matrix (IF = distance^-4) from the entries it samples from the '
     'completed tensor, Cell 1 and the population, iterations 1-185. Bottom left: relative error on the sampled entries '
     '(red: Cell 1). The fit converges by iteration ~50; 7 of 19 cells hit the 200-iteration cap. Density rises from '
     '35% of entries to 40.5% (population).'),
    ('pre_flamingo_3d_progression_cell1.png', 'Figure 5. FLAMINGO 3D reconstruction of Cell 1',
     'Top: the 300 kb backbone over FLAMINGO iterations (ParaView, coloured from centromere to telomere). Bottom: the '
     'final 30 kb structure from this run and the published structure for the same cell. Both are compact and '
     'domain-organised; they are not the same fold (Figure 6).'),
    ('v001_chr21_comparison_Cell1.png', 'Figure 6. This run vs the published K562 chr21 structures (v001)',
     'A-B: Cell 1 from this run and published FLAMINGO_Cell_1. C: pairwise 3D distances (lower: this run, upper: '
     'published), Spearman 0.67, RMSD 0.76 RMS radii. D: all 19 cells; the same-index match (red, mean 0.612) is no '
     'better than matching to other published cells (grey, 0.610), so the agreement is the generic distance-decay '
     'shape, not cell-specific structure (FLAMINGO starts from a random point cloud). Cell 14 (tensor index 13 = '
     'RawCount_Cell_4) is a failed reconstruction.'),

    (S, 'Part B. Transformer surrogates at 300 kb (baseline architecture and what was added)',
     'An axial transformer encoder with a low-rank bilinear decoder (src/lrtc_model.py), trained on the 300 kb chr21 ADMM '
     'tensor with 5-fold held-out-cell cross-validation (src/train_single_tensor.py). Variants add the pooled '
     'population map, DNA sequence features, a convolution on attention scores, or start from an ADMM iterate.'),
    ('pre_arch_best_raw_input.png', 'Figure 7. Best raw-input transformer: + DNA + pooled input',
     'The baseline architecture (blue boxes): distance-banded bin features -> 4 axial blocks (attention along the genome '
     'with RoPE, attention across cells, feed-forward) -> rank-64 bilinear decoder in signed-log space with the exact '
     'faithful-ADMM symmetry y[n] = y[-n]^T. Orange: components added in this variant (population map stream, DNA '
     'projection, population term in the decoder). 309,447 parameters. Validation loss 1.205, AUROC 0.793, Spearman 0.578.'),
    ('pre_single_tensor_population_variants.png', 'Figure 8. Population information is what helps',
     'Validation metrics, mean +- sd over 5 folds at each fold\'s best epoch. baseline = raw input only; pop_input = '
     'pooled raw contacts as an input stream; pop_target = the training cells\' ADMM mean as input (an upper reference, '
     'since it uses ADMM output). Dashed: mean of the training cells\' ADMM maps; dotted: pseudobulk of the raw input. '
     'pop_input lifts AUROC 0.684 -> 0.794 but stays at the training-cell-mean baseline (0.802): the network mostly '
     'learns a population map, not the cell-specific completion.'),
    ('pre_single_tensor_es_best_curves.png', 'Figure 9. Train vs validation curves of the best variant per input group',
     'Rows: raw input only; starting from ADMM X_5, X_10, X_37. Columns: loss, AUROC, Spearman per epoch (mean +- sd over '
     '5 folds; blue train, orange validation, green early-stopping cells; dashed: reference = per-distance linear fit '
     'for raw input, or a copy of X_n). Raw input: validation loss beats the linear fit (1.205 vs 1.339) but Spearman '
     'stays below it (0.578 vs 0.619). From an ADMM iterate the networks only match copying that iterate (X_10: '
     'Spearman 0.838 vs 0.838; X_37: 0.995 vs 0.996), and training loss keeps falling while validation does not: '
     'overfitting to the 15 training cells.'),
    ('pre_arch_best_from_X10.png', 'Figure 10. Best transformer that starts from ADMM X_10',
     'Same backbone with the ADMM iterate X_10 as an extra input stream and a skip term s * X_10 in the decoder, plus '
     'the attention-score convolution (3 cells x 5 x 5 bins). 320,856 parameters; validation AUROC 0.938, Spearman '
     '0.838, i.e. no better than X_10 itself. Producing X_10 costs 11 ADMM iterations, so this design saves little.'),
    ('pre_single_tensor_reg_grid.png', 'Figure 11. Dropout x weight decay does not change the result',
     'Validation loss, AUROC, Spearman and the validation-minus-train loss gap at the early-stopping epoch, for the best '
     'raw-input variant (top) and the best X_10 variant (bottom), dropout 0/0.1/0.3 x weight decay 0/0.05/0.2. All '
     'cells are within 0.003 AUROC of each other (raw 0.792-0.795; X_10 0.936-0.939): the limit is the information in '
     'the input, not overfitting that regularisation could fix.'),
    ('pre_single_tensor_extra_vs_none.png', 'Figure 12. More training data (33 Colab problems) does not help',
     'Retraining with 129 extra windows (30 K562 chr1 30 kb window problems + 3 GM12878 300 kb chromosomes) next to the '
     'chr21 windows; evaluation unchanged (chr21 held-out cells). Blue: chr21 only; orange: with extra data; numbers at '
     'right = change. Every change is within fold noise (AUROC -0.001 to +0.004).'),
    ('pre_step_model_rollout.png', 'Figure 13. A learned multi-iteration ADMM step cannot be chained',
     'src/lrtc_step_model.py predicts the ADMM state 20 iterations ahead (X and scaled dual), gated version, trained '
     'with 50% chained examples; fold 0, held-out cells. One jump from the true state (orange) is accurate after '
     'iteration 40, but only because copying X(n-20) is already near-perfect there (green). Chained from the raw input '
     '(blue) the errors compound: Spearman 0.37 and AUROC 0.62 at iteration 150, below the training-cell mean (yellow, '
     '0.56 / 0.81). The two other versions (no gate; 50% chaining without a gate) end at 0.26 and 0.36 Spearman.'),
    ('pre_efficiency.png', 'Figure 14. Cost of a network forward pass vs ADMM (300 kb)',
     'Top: the real chr21 problem (19 x 161 bins), single thread: multiply-adds, peak memory, wall time, sequential '
     'steps. Grey hatch = the ADMM iterations needed to make a network\'s starting iterate. The raw-input transformer '
     'is ~100x cheaper than 150 ADMM iterations (0.23 s vs 39 s) but, per Figures 8-9, not accurate enough; networks '
     'from X_10 pay 11 ADMM iterations first. Bottom: scaling with bins N (synthetic above 161): ADMM grows as N^3 '
     '(eigendecompositions), the transformer as about N^2; the score-conv variant runs out of memory beyond N = 322.'),

    (S, 'Part C. Downstream: 3D structures from the network tensors',
     'Whether the 300 kb network tensors give FLAMINGO structures like ADMM\'s, and whether 30 kb TADs carry CTCF.'),
    ('v002_nn_flamingo_tads_ctcf.png', 'Figure 15. FLAMINGO on network-predicted 300 kb tensors: TADs and CTCF (v002)',
     'A: population maps of pooled raw input, ADMM, the raw-input network and the network from X_10, with TAD '
     'boundaries. B: insulation profiles (11-12 boundaries each, correlation with ADMM 0.95-0.98) and CTCF motif density. '
     'C: Cell 1 backbones. D: FLAMINGO paper metrics, 19 cells: Spearman of 3D distance vs IF^-0.5 is similar for all '
     'sources (0.70-0.72); structure agreement with the ADMM-masked backbone 0.64 (raw net) and 0.68 (net from X_10) '
     'against a noise floor of 0.76. E: HOMER finds no CTCF enrichment at 300 kb boundaries (rank 296-418 of 1049); the '
     'insulation-CTCF correlation (-0.5) vanishes after controlling for GC.'),
    ('v003_tflamingo_30kb.png', 'Figure 16. 30 kb Tensor-FLAMINGO structures on network backbones (v003)',
     'ADMM 30 kb intra-domain structures assembled on backbones from ADMM (full and masked) and from the two networks. '
     'A: the ADMM 30 kb map and the 30 kb maps of two 3D structure sets. B: TAD boundaries from 3D structures pile up at '
     'the 300 kb domain junctions (bins 0, 1, 9), so 3D-derived 30 kb TADs are artifacts of the assembly; the ADMM map\'s '
     'boundaries are uniform. C: metrics, 19 cells: the raw-input backbone scores highest on all pairs (median 0.70 vs '
     '0.63 for ADMM-masked); structure agreement with ADMM-masked is 0.72. D: at 30 kb, CTCF is the top known motif at '
     'ADMM-map boundaries (rank 1 of 1049, 1.21% vs 0.56% of windows) and the insulation-CTCF link survives the GC '
     'control (partial rho -0.11, p = 2e-4); not for the published 3D structures.'),

    (S, 'Part D. The unrolled ADMM network at 30 kb (best architecture)',
     'Deep-unfolded t-SVT: each layer is one exact global ADMM step (FFT across cells + per-slice Hermitian eigh) with '
     'a learned threshold, a small MLP on the eigenvalues and a fitted dual update. Layers are trained one at a time to '
     'match ADMM iterates. From one chromosome (chr21) to chromosome splits, CV, and finally 20 training chromosomes.'),
    ('v019_fig5_admm_in_tflamingo.png', 'Figure 17. Where ADMM sits in Tensor-FLAMINGO and what the network changes (v019)',
     '(a) The pipeline runs the same ADMM solver twice: 300 kb (cheap, 0.07 s per iteration) and 30 kb (45-130 s per '
     'iteration, 2-5.5 h). Only the 30 kb solve is replaced. (b) One ADMM iteration: FFT across cells, soft threshold of '
     'each slice\'s eigenvalues, inverse FFT, dual update; 150 times with a fixed schedule. (c) ADMM vs the unrolled '
     'network: 9 learned layers instead of 150 fixed iterations, learned thresholds and spectral rule, a fitted dual '
     'update, 756 parameters, about 3.4 min instead of 1.9 h on chr22.'),
    ('v019_fig1_architecture.png', 'Figure 18. The unrolled ADMM network, final model (chr18-21, 9 layers) (v019)',
     '(a) Layer k: P = M + D_k on the observed set, X_k elsewhere -> FFT across cells -> Hermitian eigh per slice -> '
     'learned shrinkage d = sign(w) relu(|w| - tau_k) exp(g_k(.)) with g_k a 16-unit MLP of log(|w|/tau_k), slice '
     'frequency and sign -> inverse FFT; dual D_{k+1} = a_k D_k + c_k (M - X_{k+1}) with (a_k, c_k) fitted by least '
     'squares to ADMM\'s dual. Training: layer k fits ADMM iterate t_k = 2, 5, 10, ... 50; 60 Adam steps. (b) Learned '
     'thresholds sit 2-4x above ADMM\'s in the first layers, which is how one layer covers several ADMM iterations. (c) '
     'Test chr22 per layer vs ADMM at equal compute: 9 layers (near Spearman 0.80) match ADMM at about 19 iterations.'),
    ('v019_fig3_hparam_search.png', 'Figure 19. How the unrolled architecture was found (v019)',
     '(a) 30 kb chr21 design steps per layer: pilot (2 layers), 7 layers with ADMM\'s fixed dual rule (peaks at 0.83, '
     'then drifts down), 10 layers with the fitted dual update (0.942, level with ADMM at 22 iterations). (b) Depth by '
     '4-fold chromosome CV: K = 9. (c) The sequence of designs. (d-h) 300 kb sweep, one setting at a time, validation '
     'AUROC: the fitted dual update is essential (0.789 with the fixed rule vs 0.971); the MLP adds over a threshold '
     'alone (0.954); 150 steps per layer (0.979), 15 layers (0.985) and MLP width 4 (0.976) all beat the configuration '
     'used, so layers are under-trained rather than too small. (i) Per-layer AUROC by schedule. (j) Learned thresholds, '
     'all folds, vs ADMM\'s.'),
    ('v019_fig2_architecture_comparison.png', 'Figure 20. Unrolled network vs attention / DNA / conv surrogates, same protocol (v019)',
     '(a-c) 300 kb chr21, the transformers\' folds, windows, loss and metric code (re-scoring check reproduces their '
     'baseline to all digits): validation AUROC, Spearman and train vs validation loss. Transformer variants 0.67-0.79 '
     'AUROC; unrolled network 0.971 with train and validation loss equal (0.375 / 0.373, no overfitting); ADMM at 10 / '
     '25 iterations 0.926 / 0.992. (d, g) transformer AUROC and loss per epoch; (e, h) unrolled network per layer and '
     'per step. (f, i) 30 kb chr21: windowed transformer AUROC 0.54 vs unrolled 0.99.'),
    ('v010_v008_train_val_curves.png', 'Figure 21. First chromosome-split model: train chr18+19+21, val chr20, test chr22 (v008/v010)',
     'Per-layer near and all-pair Spearman vs each chromosome\'s final ADMM, and training loss per layer (first and last '
     '5 steps). Train and validation agree (chr20 0.877 vs train 0.81-0.90), so no overfitting to the training '
     'chromosomes, but test chr22 reaches only 0.773 (ADMM 22 iterations: 0.845). Gains stop after layer 8; the last '
     'layer (target: final tensor) adds nothing. chr19 is the hardest training chromosome.'),
    ('v011_near_vs_all_by_band.png', 'Figure 22. Why near-pair scores are high and all-pair scores low (v011)',
     'Spearman within bands of genomic distance |i-j| (30 kb bins) on chr22 (test) and chr18 (train). The network '
     'follows ADMM at 22 iterations closely up to ~64 bins (0.92-0.99) and falls with distance like ADMM itself. 60-77% '
     'of "all" pairs are more than 256 bins apart, where the final tensor is near zero with random sign; even ADMM at '
     'iteration 50 scores only 0.50-0.53 there. Distance alone predicts nothing within a band (grey).'),
    ('v012_cv_curves.png', 'Figure 23. 4-fold chromosome CV of the unrolled network (v012)',
     'Each of chr18-21 in turn is the validation chromosome (solid), training on the other three (dotted); dashed black: '
     'test chr22, mean of folds. Panels: near and all-pair Spearman, AUROC near and all. Layer count from the mean '
     'validation curve: K = 9. Validation near 0.894 +- 0.025; test chr22 0.808 +- 0.025, AUROC 0.954. The final model '
     'trained on all four (v012 package, output/v012_global_model.pt) scores 0.803 / 0.952 on chr22.'),
    ('v012_cv_loss_curves.png', 'Figure 24. Training and validation loss per step, each CV fold (v012)',
     'Train loss every step (blue) and validation loss every 5 steps (orange), layers concatenated; each block is one '
     'layer, labelled by its ADMM target iteration. Validation follows training closely in every fold. Each layer '
     'starts with a spike: it begins as a plain ADMM step, then Adam\'s first updates at lr 0.03 overshoot and recover '
     'within 15-30 steps; for layers 7-10 the loss at the end of a layer is about where it started, which is why later '
     'layers add little (a lower lr or warm-up is the suggested fix).'),
    ('v019_fig4_admm_benchmark.png', 'Figure 25. The network against ADMM stopped early, and why 10 and 22 iterations (v019)',
     '(a1-a3) accuracy vs rounds (layers or ADMM iterations): 300 kb chr21, 30 kb chr21 held-out cells, 30 kb chr22 test. '
     '(b) accuracy vs wall-clock time on chr22: 9 layers in 3.4 min reach what ADMM reaches in about 14 min (19 '
     'iterations); full ADMM takes 1.9 h. (c) 10 iterations = equal compute (one layer costs one eigendecomposition '
     'round, like one ADMM iteration); 22 iterations = where plain ADMM catches up with the network on chr21, so the '
     'chr22 reference run was stopped there. 25 iterations exist only for chr21.'),
    ('v025_k562_full_training.png', 'Figure 26. Full-dataset model: train chr1-19 + chr21, val chr20, test chr22 (v025)',
     'Training loss per step (60 per layer; validation loss only at layer 10, the one chr20 ADMM iterate available on '
     'the cluster), and per layer: near and all-pair Spearman, AUROC near and all, agreement on X >= 1, for train (mean '
     'and range over 20 chromosomes), validation, test, ADMM stopped early on chr22 and the 4-chromosome model. K* = 10 '
     '(layers 8-10 within 0.003). Validation chr20 reaches 0.904 near Spearman, the highest of any model, but test chr22 '
     'is 0.809 (AUROC 0.955), below the 4-chromosome model (0.837) and ADMM at 22 iterations (0.845). More training '
     'chromosomes did not improve transfer to chr22.'),
    ('v025_k562_full_per_chrom.png', 'Figure 27. Full-dataset model: every chromosome and cell at K* (v025)',
     'Bars: mean over the 19 cells; dots: cells. Near-pair Spearman is 0.89-0.92 on most chromosomes, lowest on chr9, '
     '16, 17, 19 and the test chromosome chr22 (0.81-0.85). All-pair Spearman ranges from 0.27 (chr9) to 0.79 (chr21). '
     'Cells within a chromosome barely differ: the error is a property of the chromosome, not of the cell. Bottom: test '
     'chr22 per cell, network vs ADMM at 10 and 22 iterations.'),
    ('v025_k562_full_layers.png', 'Figure 28. Full-dataset model: learned parameters and cost per layer (v025)',
     'Learned threshold tau_k vs ADMM\'s 1/mu at each target iteration (labels: t), fitted dual coefficients (a: '
     'carry-over, b: residual gain), and minutes per layer (training + forward on 20 chromosomes, 64 CPU threads, about '
     '21 min). As in the smaller models the thresholds are well above ADMM\'s in the first layers and follow it from '
     'layer 5. Inference on chr22 takes about 2 s per layer.'),
    ('v039_k562_training_set_comparison.png', 'Figure 29. Training on 3, 4 or 20 chromosomes, same validation and test chromosome (v039)',
     'The same unrolled network (10 layers, identical targets, steps and learning rate) trained on chr18, 19, 21 (3; local '
     'run), chr17, 18, 19, 21 (4; Insomnia) or chr1-19 + 21 (20; Insomnia, the model used in Part E), validated on chr20 and '
     'tested on chr22; plus the chr18-21 4-fold CV (fold mean) and the final chr18-21 model. (a-c) per layer: all models '
     'are identical up to layer 5 (the layers that mostly copy ADMM steps); they separate at layer 6. (d) at K*: test chr22 '
     'near Spearman 0.773 (3), 0.837 (4), 0.808 (CV mean), 0.803 (final chr18-21), 0.809 (20); ADMM at 22 iterations 0.845. '
     'The CV fold that validates on chr20 trains on the same chromosomes as the 3-chromosome model and reproduces it '
     '(0.7729 vs 0.7728). (e) the ranking holds in every cell: the 4-chromosome model beats the 20-chromosome model in '
     '19/19 cells (+0.028). (f) on chr18, 19 and 21, which all three models train on, the 4-chromosome model also fits best, '
     'so the 20-chromosome model does not trade fit on these chromosomes for transfer: it fits them less well '
     'too. (g) it is weakest on chr9, 16, 17 and 19 and on test chr22. (h) its train-test gap (0.085) sits between the 3- '
     '(0.095) and 4-chromosome (0.067) models. Reading: the network has under 100 parameters per layer (756 in all for the 9-layer model, Figure 18), so more chromosomes '
     'cannot add capacity; adding chr17 to chr18/19/21 helped (+0.064 on chr22), adding 16 more did not (-0.028). With one '
     'test chromosome and one run per training set, run-to-run variation (CV fold sd 0.025) is as large as the 4-vs-20 '
     'difference, so the comparison does not show that fewer chromosomes are better, only that more did not help.'),
    (S, 'Part E. 3D structures from the full network, test chr22 (v035)',
     'The 20-chromosome network (Figures 26-29) replaces ADMM-150 at 30 kb inside Tensor-FLAMINGO on chr22, which no model '
     'saw in training. All 19 cells are reconstructed from the network tensor and from the ADMM-150 tensor with one shared '
     '300 kb backbone per cell, so differences come only from the 30 kb map; ADMM is also rerun with a second FLAMINGO seed '
     'per cell as a floor. Caveat for every per-cell number: faithful ADMM (and so the network) gives cell k and cell 21-k '
     'imputed maps that are exact transposes (X[k] = X[n-k]^T, n = 19; also in the reference pipeline\'s own tensors), and '
     'FLAMINGO uses both triangles, so there are about 10 independent cells, not 19. Cell 1 is its own partner: its map is symmetric.'),
    ('v035_fig1_structures_best_worst.png', 'Figure 30. Network vs ADMM-150 3D structures of chr22, best and worst cell (v035)',
     'Best and worst = highest and lowest network-vs-ADMM Spearman of pairwise 3D distances over the 19 cells: Cell 1 '
     '(0.980; seed floor 0.980) and Cell 12 (0.886; floor 0.824). Columns: ParaView renders (network rigidly aligned onto '
     'ADMM, mirror allowed; same camera; colour = position 16.2-51.3 Mb), pairwise-distance matrices (upper ADMM, lower '
     'network), all bead pairs. Bottom left: agreement by genomic separation for the two cells against their seed floors and '
     'the different-cell control. Bottom right: every cell, network vs ADMM against its seed floor, coloured by the '
     'network\'s map agreement. Over 19 cells the network matches ADMM as closely as ADMM matches itself across FLAMINGO '
     'seeds (mean 0.936 vs 0.934); different cells agree at 0.53. The worst cell is worst because its ADMM structure is '
     'itself unstable (floor 0.824), not because the network departs from ADMM. The best cell is the one whose imputed map '
     'is symmetric (Cell 1), consistent with the transposed-pair caveat above.'),
    ('v035_fig2_shared_tads.png', 'Figure 31. TADs shared by the network and ADMM-150 imputed maps, chr22 (v035)',
     'Insulation boundaries (w = 300 kb, local minimum +-90 kb, strength >= 0.1; v003 caller) on the imputed 30 kb maps '
     '(symmetrised); shared = within one bin. Population map: 83 of 85 network boundaries shared (98%; 22% expected by '
     'shifting boundaries at random); single cells: median 90% (range 87-95%; chance 22-25%), insulation r median 0.996; '
     'per-cell values come in identical transposed pairs. Shared boundary strengths correlate at 0.998 (log). Top: a 4.4 Mb '
     'window (35.6-40.0 Mb), each shared TAD in one colour on the Cell 1 structures and as a box on the Cell 1 and '
     'population maps (upper ADMM, lower network); black beads are boundaries. Middle: insulation with genes whose TSS has '
     'a K562 active-promoter state (APOL, MYH9, PICK1, APOBEC3 cluster). Bottom: whole chr22, ADMM up and network down, '
     'with every boundary. The block-like 16-23.7 Mb segment ends at the strongest boundary of chr22 (24.03 Mb), 0.37 Mb '
     'distal to BCR (23.52-23.66 Mb), consistent with the 22q11 amplification up to the BCR-ABL1 breakpoint in K562, not '
     'proven by these data.'),
    ('v035_fig3_ep_contacts.png', 'Figure 32. Enhancer-promoter contacts, network vs ADMM-150, against CRISPRi-validated pairs (v035)',
     'Contact = bead pair 60 kb-1.2 Mb apart among the closest 5% at its separation (z <= -1.645). Promoters: RefSeq TSS '
     'with ChromHMM active promoter; enhancers: ChromHMM strong enhancer (K562, Ernst 2011). Literature: the ENCODE K562 '
     'CRISPRi benchmark (EngreitzLab); its 99 chr22 pairs all come from Gasperini et al. 2019 (Cell); 7 are validated and '
     'only SYNGR1 (103 kb), LIMK2 (1.03 Mb) and MPST (37 kb, 2 bins) are > 1 bin apart. (a) local zooms in the best and '
     'worst cell (1, 12), z per structure; rows 3-4 are the two promoter-enhancer contacts reproduced (network and ADMM) in '
     'the most cells (KLHL22/MED15 and PLXNB2, 6/19 cells each), which are contacts in other cells, not necessarily these '
     'two. (b) the network and ADMM structures give the same closeness to every benchmark pair in every cell (r = 0.75); '
     'over 19 cells 37.5% of ADMM contacts are network contacts vs 41.3% between two ADMM seeds. (c) on the imputed maps '
     'the validated SYNGR1 and LIMK2 pairs sit mid-distribution among distance-matched non-validated pairs. No validated '
     'pair is a reproducible contact in any of the 19 cells. (d) promoter-enhancer pairs are mildly enriched among contacts '
     '(pooled 1.14x in ADMM and in network structures, 1.20x reproducible), varying 0.6-1.9x by cell. So the network '
     'reproduces ADMM, but neither recovers these known interactions at 30 kb (CRISPRi effects 1.5-14%), and the most '
     'reproducible contacts (p 0.002-0.006 per pair, not significant over 944 pairs) have no literature support. '
     'References: Gasperini 2019 Cell 176:377; Fulco 2019 Nat Genet 51:1664; Gschwind 2023 bioRxiv 10.1101/2023.11.09.563812; '
     'Ernst 2011 Nature 473:43.'),
    (S, 'Part F. Validation against imaging and bulk Hi-C, chr21 (v042)',
     'Orthogonal validation of the networks with the benchmarks of the Tensor-FLAMINGO paper (Nat Commun 2025): STORM '
     'chromatin tracing (Bintu et al. 2018, K562 chr21:28-30 Mb hg38, 65 x 30 kb segments, 13,997 imaged cells) and bulk K562 '
     'Hi-C (GSE63525, KR, 30 kb). Structures for all 19 cells of chr21 from ADMM-150 and three networks, one shared 300 kb '
     'backbone per cell: the 4-chromosome network (train chr17, 18, 19, 21), the full network (chr1-19 + 21), and the CV '
     'fold that holds chr21 out (train chr18-20). chr21 is a training chromosome of the first two, so only the third is a '
     'held-out test. Pipeline note: the reference pipeline stacks input files in file-name order (Cell_1, Cell_10, ...) '
     'but writes structure Cell_k from slice k-1, so structure Cell_k is driven by the raw map of the k-th file, not raw '
     'Cell_k; matching uses the input that actually built each structure.'),
    ('v042_fig_storm_chr21.png', 'Figure 33. Network and ADMM-150 structures vs STORM imaging and bulk Hi-C, chr21 (v042)',
     'Matching as the paper: imaged cells with > 50% missing segments dropped (12,119 kept); for each snHi-C cell the 20 '
     'imaged cells whose distances correlate best with its input contact map are its benchmark, and every method\'s '
     'structure for that cell is scored by Spearman against the same 20. Only 9 cells can be matched (the paper used 16): '
     'the structures driven by raw cells 10-19 have no input contacts in the region (5-33 on all of chr21). (a) median '
     'imaged distances and the median of 19 structures per method (rank-scaled). (b) paper protocol, medians: ADMM-150 '
     '0.42, 4-chromosome network 0.40, full network 0.38, chr21-held-out network 0.38, ADMM with another FLAMINGO seed 0.37, '
     'pipeline run 0.40, published structures 0.20; no network differs from ADMM or from another network (paired Wilcoxon '
     'p >= 0.13). Genomic separation alone (distance = |i - j|) scores 0.60, above every structure set and above the '
     'paper\'s 0.56. (c) all (structure, matched cell) pairs under the primary matching and two variants (observed pairs '
     'only; the earlier v005 partner-input matching): same ordering. (d, e) bulk Hi-C Accuracy (global) 0.57 and (measured '
     'subset) 0.74-0.78 for ADMM and all networks; genomic separation 0.68 and 0.97. (f) with separation removed, the '
     'median structure still agrees with the imaged median (0.14-0.18; ADMM 0.16, 4-chromosome 0.18, held-out 0.18), so '
     'the structures carry a small signal beyond polymer scaling. (g) network structures agree with the ADMM structure at '
     '0.80-0.81 in this region, against 0.85 for an ADMM rerun with another seed. (h) one cell. Reading: the networks '
     'recover the imaging data exactly as well as ADMM-150 does, including the network that never saw chr21, so they are '
     'faithful surrogates; but no method shows cell-specific agreement (a structure fits its own 20 matched imaged cells '
     'only 0.01-0.03 better than other cells\' sets) and none beats genomic distance on these metrics, so this test '
     'validates the surrogate against ADMM rather than single-cell accuracy. Structure Cell_4 (input: 8 chr21 contacts) '
     'is degenerate in every method (near-zero points in d).'),
]


def page(pdf, title, body, img=None):
    f = plt.figure(figsize=(11, 8.5))
    if img is None:
        f.text(0.08, 0.6, title, fontsize=20, weight='bold')
        f.text(0.08, 0.52, '\n'.join(textwrap.wrap(body, 110)), fontsize=11, va='top', linespacing=1.5)
        pdf.savefig(f); plt.close(f); return
    h, w = img.shape[:2]
    f.text(0.04, 0.965, title, fontsize=13, weight='bold', va='top')
    lines = textwrap.wrap(body, 175)
    cap_h = 0.017 * len(lines) + 0.02
    top, bot = 0.93, cap_h + 0.03
    ax_h = top - bot
    ax_w = min(0.92, ax_h * (8.5 / 11) * w / h)
    ax = f.add_axes([(1 - ax_w) / 2, bot, ax_w, ax_h])
    ax.imshow(img); ax.axis('off')
    f.text(0.04, cap_h + 0.005, '\n'.join(lines), fontsize=8.2, va='top', linespacing=1.35)
    pdf.savefig(f, dpi=200); plt.close(f)


def main(fig_dir, out):
    with PdfPages(out) as pdf:
        f = plt.figure(figsize=(11, 8.5))
        f.text(0.06, 0.93, 'K562 Tensor-FLAMINGO: neural surrogates for low-rank tensor completion', fontsize=17,
               weight='bold')
        f.text(0.06, 0.895, 'All figures of the K562 line (2026-12-05 to 12-08), with captions, for review', fontsize=11)
        y = 0.85
        n_s = sum(fn == S for fn, _, _ in FIGS); n_f = len(FIGS) - n_s
        st = min(0.0215, 0.82 / (n_f + 1.3 * n_s))                       # fit the list on one page
        for fn, title, _ in FIGS:
            if fn == S:
                y -= 0.3 * st; f.text(0.06, y, title, fontsize=9 * min(1, st / 0.0215), weight='bold'); y -= st
            else:
                f.text(0.08, y, title, fontsize=7.6 * min(1, st / 0.0215)); y -= st
        pdf.savefig(f); plt.close(f)
        for fn, title, cap in FIGS:
            page(pdf, title, cap, None if fn == S else mpimg.imread(os.path.join(fig_dir, fn)))
        d = pdf.infodict(); d['Title'] = 'K562 Tensor-FLAMINGO figure review'
    print(out)


if __name__ == '__main__':
    main(*sys.argv[1:3])
