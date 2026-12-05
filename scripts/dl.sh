#!/bin/bash
# usage: dl.sh <repo> <path-in-repo> <local-dest-dir>
repo=$1; path=$2; dest=$3
mkdir -p "$dest"
aria2c -x16 -s16 -k4M --file-allocation=none --console-log-level=error --summary-interval=0 --show-console-readout=false \
  --auto-file-renaming=false --continue=true -d "$dest" -o "$(basename "$path")" \
  "https://huggingface.co/$repo/resolve/main/$path"
