# K562 figure review: editable PowerPoint version (v043)

- `v043_k562_figures_editable.pptx`: 49 slides, 16:9.
  - Title slide.
  - The 33 figures of `output/v032_k562_figure_review.pdf`, in the same order, with the section slides.
  - Part G: chr22 TADs (method, summary, the full list over 4 slides), how the STORM data were generated, and why the network matches ADMM.
- `panels/<figure>/panel_NN.svg` (+ `.png`): every panel as its own file, for use outside PowerPoint (Keynote, Illustrator, Inkscape). `layout.json` gives each panel's position in the figure.
- `v043_chr22_tads_population.tsv`: all 91 TADs of the population chr22 maps. For each: hg19 coordinates; whether it is found on the ADMM-150 map, the network map or both; active-promoter genes.
- `v043_chr22_tads_per_cell.tsv`: boundary and TAD counts for each of the 19 cells and the population.
- `v043_extra_slides.json`: the text of the Part G slides.

## Editing in PowerPoint

- **Each panel is a separate picture.** Move or resize it on its own; hold Shift to keep its proportions.
- **Panel letters, figure headers and footnotes are text boxes.** Click and type to relabel.
- **Editing inside a panel:** right-click the panel and choose **Convert to Shape** (PowerPoint 365 / 2021 or later). You may need Ungroup a second time. Every axis label, tick label, title, legend entry, line and marker then becomes an ordinary shape or text box, which you can recolour, retype or delete.
  - Heatmaps and 3D renders stay embedded images inside the panel.
  - Text is set in Arial so it keeps the same size and spacing after conversion.
- **Captions** are in the speaker notes of each figure slide.
- **Figure 3 (ADMM progression at 30 kb)** is the one exception. The ADMM snapshots it was drawn from were deleted, so its panels are crops of the original image: movable and resizable, but the contents cannot be edited.

## How it was made

All figures were redrawn from their original scripts and data, with `scripts/v043_panel_export.py`. That script runs a plotting script unchanged, and each time it saves a figure, also writes one SVG per panel with the text kept as text. Then `scripts/v043_build_pptx.py` places the panels at their positions in the figure.

Two figures needed small redraw helpers:
- `v043_fig8_population_variants.py`: the plotting code changed after Figure 8 was drawn. The helper checks its numbers against the original summary table.
- `v043_fig13_step_rollout.py`: redraws Figure 13 from the saved evaluation, with no torch needed.

The Part G slides come from `scripts/v043_extra_slides.py`.
