# weights

10M `.spky` files for the worker. `d_model=256`, `d_ff=1024`, 8 layers, `early_layer=3` (0-indexed; early tap runs layers `0..3`, `exit_layer=4`), 8 heads, 2 kv heads, `vocab_size=8192`, `vocab_out=512`, `max_seq_len=128`. Norms are folded into the next matrix.

`vocab.json` ships the exact `8192` input / `512` output Qwen2.5 BPE token ID mappings (`input_qwen_ids`, `output_qwen_ids`) and decoded UTF-8 strings (`output_tokens[token_id]`) for these checkpoints.

| File | Quant | Size | Threshold target | SHA-256 |
| :--- | :--- | ---: | :--- | :--- |
| `sparky-10m-q4.spky` | Q4_0 | 6.40 MB | 0.995 | `5047155b4759ddb6170f85853790a6df7aa86f8a7761645d8558570e56975666` |
| `sparky-10m-q8.spky` | Q8_0 | 11.09 MB | 0.995 | `4e1c9a2d06acd00e0559aee48eb19a5072a503f7e45ef913f891c3b12fec4529` |
| `sparky-10m-q4-highcov.spky` | Q4_0 | 6.40 MB | 0.950; ~1.8x total emits (2.9x prose coverage) vs. the 0.995 file, 95.3% emit precision | `5bb47c9c425181f90ed56b79e5c6823f36a01f2b46bc0eb024b1dc531c4b5609` |
| `sparky-10m-q8-highcov.spky` | Q8_0 | 11.09 MB | 0.950; ~2.0x total emits (4.8x prose coverage) vs. the 0.995 file, 96.5% emit precision | `c7441afcab53476840ea1d70039a56715b33ca3ab953a555c89e969ac215a6bd` |
