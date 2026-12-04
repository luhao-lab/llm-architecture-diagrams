# Independent visual review

Base revision: `ec9fd15da16b732438520fad3acdf891c33ea282`.

A fresh reviewer inspected before/after raster previews of three main diagrams without reading the implementation. The first candidate increased the Qwen4 backbone width and removed some mechanism notes. The reviewer preferred the earlier Qwen4 diagram because those notes conveyed important mathematical information, preferred the revised MiniMax M4, and requested a clearer connection through DeepSeek V4.1 shared global K/V.

| Model | Reviewer finding | Final revision |
|---|---|---|
| Qwen4-35B-A3B | Larger backbone, but missing HC, QSA and GDN explanatory notes | Restored the mathematical content using reviewed compact wording. Main region width share 31.8% → 40.2%; normalized core font p10 9.33 → 8.85. |
| MiniMax M4 | Lookahead input and layer counts clarify the model | Explicit auxiliary input into MSA2, with 66 lookahead / 2 direct layers. |
| DeepSeek-V4.1-Flash | Shared global K/V should appear on its own complete data path | Separate encoder → shared global K/V → decoder arrows, in addition to the hidden-state spine. |

The final raster previews were inspected and passed the automatic zero-defect checks for text collisions, out-of-canvas text, wire/node intrusions and ambiguous rails. The Qwen4 width gain has a measurable small-font tradeoff. The reviewer was an independent multimodal thread. An external visual-provider API was not invoked. This is a sampled visual review, and it does not establish quality for every model.
