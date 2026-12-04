# Layout evaluation · v0.4

The v0.3 baseline was built from commit `275df56` using the same model data.
The v0.4 measurements are from the selected full-site architecture SVGs.
All six examples pass the zero-defect rendered-geometry gate. Font sizes are
normalized to a 1,200px canvas width and the blank-band metric measures
vertical empty runs in the module region.

| Model | Metric | v0.3 | v0.4 |
| --- | --- | ---: | ---: |
| Qwen4-35B-A3B | Core text P10 | 8.85 | 9.17 |
| Qwen4-35B-A3B | Core text below 8.5px | 6.45% | 4.53% |
| Qwen3.8-Flash-Next | Backbone stretch | 1.633 | 1.104 |
| Qwen3.8-Flash-Next | Core text P10 | 10.88 | 9.17 |
| Granite 4.1 30B | Largest module blank band | 42.49% | 22.07% |
| Muse Glimmer | Largest module blank band | 43.14% | 20.58% |
| Gemma 3 4B | Largest module blank band | 38.60% | 20.55% |
| Seed-OSS 36B | Largest module blank band | 31.56% | 12.81% |

The compact grid reduces Flash-Next's vertical stretching at the expense of
smaller normalized text. The main dataflow still spans the complete body.
The centered single-module profile reuses the original mechanism selection
without adding routine FFN expansions.

The measurements are reproducible with
`llm-diagrams review --models qwen4_35b_a3b qwen3_8_flash_next granite_4_1_30b muse_glimmer gemma3_4b seed_oss_36b`.
Qwen4 and Flash-Next were also inspected as rendered images. These results are
geometry measurements and visual inspection, not reader-comprehension scores.
