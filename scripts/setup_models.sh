#!/bin/bash
# Download + prepare model files for run.sh.
# usage: scripts/setup_models.sh QUANT [QUANT...]     QUANT = UD-IQ2_XXS UD-IQ2_M UD-Q2_K_XL UD-IQ3_XXS UD-Q3_K_XL UD-IQ4_XS UD-Q4_K_XL mixA mixB
# - the engram (per-layer token embedding) table is the same 10.7 GiB IQ4_NL file for every quant <= Q4: it is downloaded
#   once, stamped as split 2/2 and symlinked next to each main file (no --ple needed, one copy on disk)
# - mixA / mixB are spliced locally from UD-IQ2_XXS + UD-IQ2_M (byte-exact tensors, see progress.md §5.15)
set -e
cd "$(dirname "$0")/.."
R=unsloth/Qwen4-35B-A3B-GGUF
M=models/unsloth
E=$M/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file
command -v aria2c >/dev/null || { echo "install aria2c (much faster than plain HF downloads)"; exit 1; }
if [ ! -f $E ]; then
  scripts/dl.sh $R engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file $M/engram
  python3 scripts/set_split.py $E 2 2
fi
get() {  # unsloth quant
  local q=$1
  [ -f $M/$q/Qwen4-35B-A3B-$q-00001-of-00002.gguf ] || scripts/dl.sh $R $q/Qwen4-35B-A3B-$q-00001-of-00002.gguf $M/$q
  ln -sf ../engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file $M/$q/Qwen4-35B-A3B-$q-00002-of-00002.gguf
}
for q in "$@"; do
  case $q in
    mixA|mixB)
      get UD-IQ2_XXS; get UD-IQ2_M
      rx='ffn_down_exps'; [ $q = mixB ] && rx='ffn_(gate|up)_exps'
      mkdir -p models/custom/$q
      python3 scripts/gguf_splice.py $M/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf \
        $M/UD-IQ2_M/Qwen4-35B-A3B-UD-IQ2_M-00001-of-00002.gguf "$rx" models/custom/$q/Qwen4-35B-A3B-$q-00001-of-00002.gguf
      ln -sf ../../unsloth/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file models/custom/$q/Qwen4-35B-A3B-$q-00002-of-00002.gguf ;;
    UD-*) get $q ;;
    *) echo "unknown quant $q"; exit 1 ;;
  esac
done
echo "ready: $*"
