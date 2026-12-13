#!/bin/bash
# v028: the v018 cross-chunk merge + dedup of the R6 pairs, split by chrom1 so it runs in parallel.
# v018_merge_pairs.sh (one stream, pairtools dedup --max-mismatch 1) timed out at 8 h about 55 % through the genome
# (job 14287452). pairtools dedup only compares pairs with the same chrom1/chrom2, so deduplicating each chrom1 block
# on its own gives the same result as one global dedup. Three modes, one sbatch each:
#   split  (array 0-16, one per chunk): chunk_<k>.pairs.gz -> tmp/v028/split/chunk_<k>.<chrom1>.pairs.gz
#                                        (header copied into each; chunks are sorted chr1-chr2-pos1-pos2,
#                                        so each chrom1 is one contiguous block)
#   dedup  (array 0-21, one per chrom1, in #chromsize order): pairtools merge of that chrom's 17 pieces | dedup
#                                        (same options as v018) -> tmp/v028/dedup/<chrom>.pairs.gz + .stats
#   concat (single):                     header of the first piece + data of every chrom in #chromsize order
#                                        (= the lexicographic #sorted order) -> out/v018_r6_pairs/R6_SRR35327743.nodups.pairs.gz,
#                                        merged stats, non-empty check, v018_pixel_stats.py; then removes tmp/v028
# Submit from $WORK:
#   s=$(sbatch --parsable --array=0-16 Tensor-FLAMINGO/scripts/v028_merge_bychrom.sh split)
#   d=$(sbatch --parsable --array=0-21 --dependency=afterok:$s Tensor-FLAMINGO/scripts/v028_merge_bychrom.sh dedup)
#   c=$(sbatch --parsable --dependency=afterok:$d Tensor-FLAMINGO/scripts/v028_merge_bychrom.sh concat)
#SBATCH --job-name=v028_merge
#SBATCH --account=free
#SBATCH --partition=short,burst
#SBATCH --requeue
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --output=logs/v028_merge_%x_%A_%a.log

set -euo pipefail
module load htslib/1.17   # pairtools reads/writes .gz through bgzip (missing on compute nodes without it)
command -v bgzip >/dev/null || { echo "bgzip not found"; exit 1; }
MODE=${1:?mode split|dedup|concat}
WORK=${SLURM_SUBMIT_DIR:-$PWD}
cd "$WORK"
O="$WORK/out/v018_r6_pairs"; P="$WORK/venv_v018/bin"; T="$WORK/tmp/v028"
S="$T/split"; D="$T/dedup"; mkdir -p "$S" "$D"
CHROMS=($(zcat "$O/chunk_0.pairs.gz" 2>/dev/null | awk '/^#chromsize:/{print $2} !/^#/{exit}' || true))
[ ${#CHROMS[@]} -eq 22 ] || { echo "expected 22 chromosomes in the header, got ${#CHROMS[@]}"; exit 1; }
echo "mode $MODE task ${SLURM_ARRAY_TASK_ID:-} host $(hostname) start $(date)"

case "$MODE" in
split)
    k=$SLURM_ARRAY_TASK_ID; f="$O/chunk_$k.pairs.gz"; [ -s "$f" ] || { echo "missing $f"; exit 1; }
    rm -f "$S"/chunk_$k.*.pairs.gz
    bgzip -dc -@ 2 "$f" | awk -v pre="$S/chunk_$k." '
        /^#/ { h = h $0 "\n"; next }
        $2 != cur { if (cmd != "") close(cmd); cur = $2; cmd = "gzip -1 > " pre cur ".pairs.gz";
                    if (seen[cur]++) { print "chrom1 " cur " not contiguous" > "/dev/stderr"; exit 1 }
                    printf "%s", h | cmd }
        { print | cmd; n[cur]++ }
        END { if (cmd != "") close(cmd); for (c in n) print c, n[c] }' | sort -V
    ;;
dedup)
    c=${CHROMS[$SLURM_ARRAY_TASK_ID]}
    shopt -s nullglob; IN=("$S"/chunk_*."$c".pairs.gz)
    echo "chrom1 $c: ${#IN[@]} pieces"
    [ ${#IN[@]} -gt 0 ] || { echo "no pairs with chrom1 $c"; exit 0; }
    "$P/pairtools" merge --nproc 4 --memory 16G --tmpdir "$T" "${IN[@]}" \
      | "$P/pairtools" dedup --max-mismatch 1 --extra-col-pair readID readID --output-stats "$D/$c.stats" \
          -o "$D/$c.pairs.gz"
    echo "$c nodups $(bgzip -dc "$D/$c.pairs.gz" | grep -vc '^#' || true)"
    ;;
concat)
    F="$O/R6_SRR35327743.nodups.pairs.gz"; first=""
    for c in "${CHROMS[@]}"; do [ -s "$D/$c.pairs.gz" ] && { first="$D/$c.pairs.gz"; break; }; done
    [ -n "$first" ] || { echo "no per-chrom output"; exit 1; }
    for c in "${CHROMS[@]}"; do
        n=$(ls "$S"/chunk_*."$c".pairs.gz 2>/dev/null | wc -l)
        [ "$n" -eq 0 ] || [ -s "$D/$c.pairs.gz" ] || { echo "dedup output missing for $c"; exit 1; }
    done
    # header only: awk stops reading early, so bgzip gets SIGPIPE; tolerate that under pipefail
    { { bgzip -dc "$first" | awk '/^#/{print; next}{exit}'; } || true
      for c in "${CHROMS[@]}"; do if [ -s "$D/$c.pairs.gz" ]; then bgzip -dc "$D/$c.pairs.gz" | grep -v '^#'; fi; done
    } | bgzip -@ 4 > "$F.tmp"
    mv "$F.tmp" "$F"
    "$P/pairtools" stats --merge "$D"/*.stats -o "$O/R6_merged.dedup_stats.txt"
    N=$(bgzip -dc "$F" | grep -vc '^#' || true)
    echo "merged pairs: $N"; [ "$N" -gt 0 ] || { echo "merged file has no pairs"; exit 1; }
    "$P/python" -u "$WORK/Tensor-FLAMINGO/scripts/v018_pixel_stats.py" "$F" "$WORK/out/v014_r6/matrices/pixel_qc.tsv" "$O"
    rm -rf "$T"
    echo "V028_MERGE_DONE $(date)"
    ;;
*) echo "unknown mode $MODE"; exit 1 ;;
esac
echo "end $(date)"
