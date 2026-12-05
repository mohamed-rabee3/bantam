#!/usr/bin/env python3
"""Splice two GGUF files with the same tensor set: every tensor comes byte-exact from BASE unless its name matches
the regex, then it comes from DONOR. Metadata (incl. split.* keys) is copied from BASE.
usage: gguf_splice.py BASE.gguf DONOR.gguf 'regex' OUT.gguf
example (down projections from UD-IQ2_M, the rest from UD-IQ2_XXS):
  gguf_splice.py UD-IQ2_XXS-00001-of-00002.gguf UD-IQ2_M-00001-of-00002.gguf 'ffn_down_exps' mixA-00001-of-00002.gguf
"""
import os, re, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "llama.cpp", "gguf-py"))
import gguf  # noqa: E402

base_p, donor_p, rx, out_p = sys.argv[1:5]
rx = re.compile(rx)
base, donor = gguf.GGUFReader(base_p), gguf.GGUFReader(donor_p)
dt = {t.name: t for t in donor.tensors}
arch = base.fields[gguf.Keys.General.ARCHITECTURE].contents()
w = gguf.GGUFWriter(out_p, arch=arch, endianess=base.endianess)
align = base.fields.get("general.alignment")
for f in base.fields.values():
    if f.name == gguf.Keys.General.ARCHITECTURE or f.name.startswith("GGUF."):
        continue
    vt = f.types[0]
    st = f.types[-1] if vt == gguf.GGUFValueType.ARRAY else None
    w.add_key_value(f.name, f.contents(), vt, sub_type=st)
chosen, moved = [], 0
for t in base.tensors:
    src = t
    if rx.search(t.name):
        src = dt[t.name]
        assert list(src.shape) == list(t.shape), t.name
        moved += 1
    chosen.append(src)
    w.add_tensor_info(src.name, src.data.shape, src.data.dtype, src.data.nbytes, src.tensor_type)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_ti_data_to_file()
for t in chosen:
    w.write_tensor_data(t.data, tensor_endianess=base.endianess)
w.close()
print(f"{out_p}: {moved} tensors from donor, {sum(t.n_bytes for t in chosen) / 2**30:.2f} GiB")
