# results/

`bench.jsonl`: every benchmark run behind the numbers in the README and `docs/lab-notebook.md`, one JSON object per
line (written by `scripts/run_bench.sh` / `scripts/tier_bench.sh`). Tags start with the tier (`TA_`, `TB_`, `TC_`,
`TD_`, `TX_` = no emulation). Speed fields are tokens/s; `pp` = prefill, `tg_*` = decode; long-context runs carry
`ctx_tokens`, `needles_found` and `tg_at_depth`. Paths inside `args` are from the original machine.
