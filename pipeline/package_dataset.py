"""Collect the LRTC training data into K562_run/training_data/<res>/ (small files only; the large
arrays stay where LRTC_instrumented.py wrote them and are referenced by path in index.json).

Per resolution:
  cell_mapping.csv       tensor index <-> R cell id <-> input file <-> GEO sample
  raw_counts_sparse.npz  binned raw contact counts before the linear transformation, tensor order:
                         idx (n,3) [cell,row,col] int32, val float32, shape
  index.json             paths of every array (input_sparse, final X, snapshots, states, logs)
"""
import glob, json, os, re, sys
import numpy as np
import pandas as pd

run = sys.argv[1]           # e.g. K562_run/pipeline3
manifest = pd.read_csv(sys.argv[2], sep="\t")   # cell_manifest.tsv
out_root = sys.argv[3]      # e.g. K562_run/training_data

for res, tag, bp in [("low", "lowres", 300000), ("high", "highres", 30000)]:
    lrtc = os.path.join(run, f"LRTC_{res}_res_contact_maps")
    suffix = f"{res}_resolution"
    inst = os.path.join(lrtc, suffix + "_instrumented")
    if not os.path.exists(os.path.join(lrtc, suffix + ".npy")):
        print("skip", res, "(no final tensor yet)"); continue
    od = os.path.join(out_root, f"{res}_res_{bp//1000}kb"); os.makedirs(od, exist_ok=True)
    files = pd.read_csv(os.path.join(lrtc, suffix + "_input_file_index.csv"), index_col=0).iloc[:, 0].tolist()
    rows, idx, val = [], [], []
    for t, f in enumerate(files):
        rid = int(re.search(r"Cell_(\d+)", f).group(1))
        m = manifest[manifest.input_order == rid].iloc[0]
        rows.append(dict(tensor_index=t, flamingo_cell_id=t + 1, R_cell_id=rid, transformed_file=f,
                         input_file=m.input_file, GSM=m.GSM, geo_title=m.geo_title,
                         chr21_contacts=m.chr21_contacts))
        raw = pd.read_csv(os.path.join(run, f"{tag}_contact_maps", "chr21", f"Cell_{rid}.txt"),
                          header=None, sep="\t").values
        nz = np.argwhere(raw != 0)
        idx.append(np.column_stack([np.full(len(nz), t), nz])); val.append(raw[raw != 0])
    pd.DataFrame(rows).to_csv(os.path.join(od, "cell_mapping.csv"), index=False)
    np.savez_compressed(os.path.join(od, "raw_counts_sparse.npz"), idx=np.vstack(idx).astype(np.int32),
                        val=np.concatenate(val).astype(np.float32), shape=np.array([len(files), *raw.shape]))
    rel = lambda p: os.path.relpath(p, od)
    index = dict(
        resolution_bp=bp, chrom="chr21", assembly="hg19", n_cells=len(files), n_bins=int(raw.shape[0]),
        raw_counts_sparse="raw_counts_sparse.npz",
        lrtc_input_sparse=rel(os.path.join(inst, "input_sparse.npz")),
        lrtc_output_final=rel(os.path.join(lrtc, suffix + ".npy")),
        snapshots=sorted(rel(p) for p in glob.glob(os.path.join(inst, "snapshots", "X_iter*.npy"))),
        states=sorted(rel(p) for p in glob.glob(os.path.join(inst, "states", "state_iter*.npz"))),
        final_state=rel(os.path.join(inst, "final_state.npz")),
        spectra=rel(os.path.join(inst, "spectra.npz")),
        iter_log=rel(os.path.join(inst, "iter_log.csv")),
        meta=rel(os.path.join(inst, "meta.json")),
        flamingo_inputs=rel(os.path.join(run, f"{res}_res_contact_maps_FLAMINGO")),
    )
    json.dump(index, open(os.path.join(od, "index.json"), "w"), indent=2)
    print(res, "->", od)
