// v047: redrafted Results section (four headed subsections, at most 1.5 pages) as .docx, followed by the four
// main figures (scripts/v047_results_figures.py) in the order the text cites them. Times New Roman 12 pt, single
// spaced, US Letter, 1 in margins. Supplementary numbering = scripts/v047_supplement.py.
//   NODE_PATH=<dir with docx> node v047_build_results.js <figure dir> <out.docx>
const fs = require('fs');
const path = require('path');
const {
  Document, Packer, Paragraph, TextRun, ImageRun, AlignmentType, } = require('docx');

const [figDir, out] = process.argv.slice(2);
const FONT = 'Times New Roman';
const SZ = 24; // half-points = 12 pt

// "**bold**", "*italic*", "_{sub}", "^{sup}" markup -> runs
function runs(text, base = {}) {
  const parts = [];
  const re = /(\*\*[^*]+\*\*|\*[^*]+\*|_\{[^}]+\}|\^\{[^}]+\})/g;
  let last = 0; let m;
  while ((m = re.exec(text)) !== null) {
    if (m.index > last) parts.push(new TextRun({ text: text.slice(last, m.index), font: FONT, size: SZ, ...base }));
    const t = m[0];
    if (t.startsWith('**')) parts.push(new TextRun({ text: t.slice(2, -2), bold: true, font: FONT, size: SZ, ...base }));
    else if (t.startsWith('*')) parts.push(new TextRun({ text: t.slice(1, -1), italics: true, font: FONT, size: SZ, ...base }));
    else if (t.startsWith('_')) parts.push(new TextRun({ text: t.slice(2, -1), subScript: true, font: FONT, size: SZ, ...base }));
    else parts.push(new TextRun({ text: t.slice(2, -1), superScript: true, font: FONT, size: SZ, ...base }));
    last = m.index + t.length;
  }
  if (last < text.length) parts.push(new TextRun({ text: text.slice(last), font: FONT, size: SZ, ...base }));
  return parts;
}
const P = (text, opts = {}) => new Paragraph({
  children: runs(text, opts.base || {}), alignment: AlignmentType.JUSTIFIED,
  spacing: { line: 240, before: 0, after: opts.after ?? 60 }, ...(opts.p || {}),
});
const H = (text) => new Paragraph({
  children: [new TextRun({ text, bold: true, font: FONT, size: SZ })],
  spacing: { line: 240, before: 80, after: 40 }, keepNext: true,
});

const body = [
  H('Results'),
  H('Unrolled ADMM networks perform comparably to Tensor-FLAMINGO'),
  P('Rerunning the published pipeline on K562 chr21 reproduced its completed tensor to float32 rounding, so the 150-iteration ADMM tensor is a sound reference (Figs. S1–S6). Its cost lies in the 30 kb step: every iteration eigendecomposes whole-chromosome frequency slices, 2–5.5 h per chromosome (Fig. 1a). The unrolled network keeps that step and learns only the eigenvalue shrinkage and the dual update of each layer, 756 parameters for 9 layers (Fig. 1b; Figs. S7, S8). Its learned thresholds sit 2–4× above ADMM\'s 1/μ in early layers (Fig. 1c), which is how one layer covers several iterations. On the held-out chromosome chr22, 9 layers reach near-pair Spearman 0.803 against the final ADMM tensor (all pairs 0.620, AUROC 0.952), against 0.561 for ADMM at equal compute (10 iterations); ADMM needs about 19 iterations to match (Fig. 1d; Figs. S9, S10). This takes 3.4 min, against 14 min for ADMM at equal accuracy and 1.9 h for full ADMM (2 CPU threads; Fig. 1e). Chromosome cross-validation gives 0.894 ± 0.025 on validation and 0.808 ± 0.025 on test (Fig. 1f; Figs. S11, S12). Lower all-pair scores come from distant pairs whose final values are near zero, where even ADMM at iteration 50 scores only 0.50–0.53 (Fig. S13).'),
  H('Unrolled ADMM networks outperform other model architectures'),
  P('Two components made the unrolled design work: fitting the dual coefficients to ADMM\'s dual (300 kb AUROC 0.789 → 0.971; with ADMM\'s fixed rule accuracy peaked at 0.83 and then drifted) and the eigenvalue MLP on top of a learned threshold (0.954 → 0.971; Fig. S14). We then compared it with learned surrogates on identical folds and scorer. On 300 kb chr21 with five folds of held-out cells, the raw-input axial transformer reaches AUROC 0.670 (Fig. 2a). DNA sequence (0.674) and attention-score convolution (0.667) add nothing, and pooled population input (0.79) only matches simple population baselines (0.785–0.802). Transformers started from ADMM *X*_{10} (0.939) barely improve on *X*_{10} itself (0.926), and a learned multi-iteration ADMM step degrades when chained (Figs. S15–S23). The unrolled network reaches 0.971 from the raw input alone; as for the ADMM baselines, its observed entries are reset to *M* before scoring. At 30 kb, windowed transformers fail (AUROC 0.54, Spearman 0.03) because the solution depends on whole-chromosome eigendecompositions, whereas the unrolled network matches ADMM at 22 iterations (AUROC 0.988 vs 0.989, Spearman 0.853 vs 0.863; Fig. 2b). With so few parameters it does not overfit (Fig. 2c; Fig. S24 for cost).'),
  H('Unrolled ADMM networks can mostly transfer to another dataset'),
  P('Within K562, training on 3, 4 or 20 chromosomes gave test chr22 scores of 0.773, 0.837 and 0.809 (Fig. 3a). The 20-chromosome model scored below the 4-chromosome model in all 19 cells (−0.028; Fig. 3b), a gap within the fold-to-fold s.d. (0.025): more chromosomes did not help (Figs. S25–S28). Across species and protocol, the K562 network applied zero-shot to held-out whole mouse-brain chromosomes (Spatial-ATAC-Hi-C, 30 kb, 32 cell-type metapixels) reaches near-pair Spearman 0.843 (all pairs 0.770, AUROC 0.912), close to ADMM at 10 iterations (0.857) but below ADMM at 22 (0.970; Fig. 3c). Layer-wise fine-tuning on mouse lifts it to 0.952, above networks trained on mouse alone (0.938–0.941; Fig. S29). The learned spectral rule therefore transfers largely intact, and a short fine-tuning closes most of the remaining gap.'),
  H('Unrolled ADMM networks recover biologically validated results'),
  P('30 kb chr22 structures built from network tensors match the ADMM-150 structures as closely as ADMM matches itself across FLAMINGO seeds (mean Spearman of pairwise distances 0.936 vs 0.934; different cells 0.53; Fig. 4a; Fig. S30). They also keep the same domains: 83 of 85 population TAD boundaries are shared with ADMM (98%; chance 22%; single cells median 90%), and the TADs called on a single cell\'s imputed map coincide (Fig. 4b; Fig. S31). The strongest chr22 boundary (24.03 Mb) lies 0.37 Mb distal to BCR, consistent with the 22q11 amplification up to the BCR–ABL1 breakpoint in K562. Against STORM imaging of chr21, structures from ADMM-150 and from three networks score alike (median Spearman 0.38–0.42; paired Wilcoxon *p* ≥ 0.13), including a network that never saw chr21 (Fig. 4c; Fig. S32), and with genomic separation removed a small agreement with imaging remains (0.14–0.18; Fig. S32). In 3D, every shared TAD of a 4.4 Mb window occupies the same part of the ADMM and network structures of Cell 1 (Fig. 4d). Accuracy against bulk K562 Hi-C is also alike, over all pairs (0.57; Fig. S32) and on the pairs observed in each cell\'s input (median 0.74–0.78 across ADMM runs and networks, 11 cells; Fig. 4e). At the scale of single enhancer–promoter pairs, network and ADMM structures place every annotated pair at the same relative closeness (r = 0.75 across 87 benchmark pairs and 19 cells; Fig. S33), but individual contacts differ between them: the active PLXNB2 promoter and a strong enhancer 240 kb away are in contact in both the network and the ADMM structure in 6 of 19 cells, yet in Cell 1 only the network structure shows the contact (Fig. S33). The network thus preserves what ADMM recovers. These benchmarks test fidelity to ADMM rather than single-cell accuracy: no method beats genomic distance alone against imaging (0.60), none is cell-specific (own-cell gain 0.01–0.03), the PLXNB2 contact has no experimental support and its per-pair *p* = 0.005 does not survive testing 944 pairs, and no CRISPRi-validated enhancer–promoter pair on chr22 is a reproducible contact in any cell (Fig. S33).', { after: 0 }),
];

// pixel size of a PNG (IHDR) or JPEG (first SOFn marker)
function imageSize(buf) {
  if (buf[0] === 0x89) return [buf.readUInt32BE(16), buf.readUInt32BE(20)];
  let i = 2;
  while (i < buf.length) {
    const m = buf[i + 1]; const len = buf.readUInt16BE(i + 2);
    if (m >= 0xc0 && m <= 0xcf && ![0xc4, 0xc8, 0xcc].includes(m)) return [buf.readUInt16BE(i + 7), buf.readUInt16BE(i + 5)];
    i += 2 + len;
  }
  throw new Error('no JPEG size');
}

function figure(file, caption, first = false, width = 468) {  // width in pt; 468 = 6.5 in
  const png = fs.readFileSync(path.join(figDir, file));
  const [w, h] = imageSize(png);
  return [
    new Paragraph({ children: [new ImageRun({ type: file.endsWith('.jpg') ? 'jpg' : 'png', data: png, transformation: { width, height: Math.round(width * h / w) } })],
      alignment: AlignmentType.CENTER, spacing: { after: 60 }, pageBreakBefore: first }),
    P(caption, { after: 120 }),
  ];
}

const figs = [
  ...figure('fig1.jpg', '**Figure 1. Unrolled ADMM networks perform comparably to Tensor-FLAMINGO.** (a) Tensor-FLAMINGO as published (top) and with the 30 kb ADMM solve replaced by the unrolled network (bottom); all other steps are identical. Times on test chr22, 2 CPU threads. (b) Network architecture (orange = learned or fitted, grey = identical to ADMM); the output is the last layer\'s *X*_{K}, with no reset of observed entries. (c) Learned thresholds vs ADMM\'s 1/μ at each target iteration. (d) Test chr22: network layers vs ADMM iterations. (e) Accuracy vs wall-clock time (2 CPU threads). (f) 4-fold chromosome cross-validation, near-pair Spearman per layer (solid: validation chromosome; dotted: training; dashed black: test chr22).', true),
  ...figure('fig2.jpg', '**Figure 2. Unrolled ADMM networks outperform other model architectures.** (a) 300 kb chr21, validation AUROC of every surrogate and baseline (held-out cells, mean ± s.d. over 5 folds). (b) 30 kb chr21: windowed transformer vs unrolled network vs ADMM stopped early. (c) Train vs validation loss.'),
  ...figure('fig3.jpg', '**Figure 3. Unrolled ADMM networks can mostly transfer to another dataset.** (a) K562 networks trained on 3, 4 or 20 chromosomes, test chr22. (b) Same, per cell. (c) Mouse brain Spatial-ATAC-Hi-C, held-out whole chromosomes at 30 kb (6 tensor–chromosome pairs): K562 network zero-shot, fine-tuned, and trained on mouse only, against ADMM stopped at 10 and 22 iterations.'),
  ...figure('fig4.jpg', '**Figure 4. Unrolled ADMM networks recover biologically validated results.** (a) chr22 Cell 1 structures from ADMM-150 and network tensors, and their pairwise distances (upper ADMM, lower network). (b) Cell 1 imputed 30 kb map of chr22:35.58–40.02 Mb with the TADs shared by ADMM and the network (upper ADMM, lower network). (c) chr21 STORM median distance map (12,119 imaged cells) and median structures from ADMM-150 and the 4- and 20-chromosome networks. (d) Cell 1 structures of the window in (b) from ADMM-150 (left) and network (right) tensors, coloured by shared TAD as in (b); black beads are boundaries. (e) Accuracy against bulk K562 Hi-C (Rao et al. 2014) on chr21: Spearman of 3D distance with bulk Hi-C distance over the pairs observed in each cell\'s input, for the 11 cells with more than 10 observed pairs on chr21; dots are cells, bars and numbers are medians.', false, 468),
  P('**Supplementary Figures S1–S35** (supplementary_figures.pdf) follow the four sections in the order cited: S1–S13, S14–S24, S25–S29 and S30–S35.'),
];

const doc = new Document({
  styles: { default: { document: { run: { font: FONT, size: SZ } } } },
  sections: [{
    properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 1440, bottom: 1440, left: 1440, right: 1440 } } },
    children: [...body, ...figs],
  }],
});
Packer.toBuffer(doc).then((b) => { fs.writeFileSync(out, b); console.log('wrote', out); });
