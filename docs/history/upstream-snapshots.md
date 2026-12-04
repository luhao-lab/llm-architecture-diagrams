# Source snapshots

These are unmodified source snapshots from Hugging Face Transformers. They retain their upstream copyright and Apache 2.0 license headers; see LICENSE.transformers. The analyzer reads them as text and AST data.

| File | Source | Git blob SHA-1 |
|---|---|---|
| modeling_gemma2.py | [Transformers v4.48.3](https://github.com/huggingface/transformers/blob/v4.48.3/src/transformers/models/gemma2/modeling_gemma2.py) | f52028daa0ffbe73db96283404ab4c7cfe27309d |
| modeling_qwen3_5_moe.py | [Transformers main snapshot](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py) | d550293371a5c3e0e7b63fa6ebd3ab60f04bc416 |

The Gemma 2 config was read from the public [unsloth/gemma-2-9b-it mirror](https://huggingface.co/unsloth/gemma-2-9b-it/blob/main/config.json), observed at commit 21572f8. The original Google config could not be retrieved. The Qwen config is the earlier project snapshot of the public text backbone fields from [Qwen/Qwen3.8-2.4T-A95B](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B/blob/b15b863/config.json). These are inference/reference implementations, not training-run artifacts.

Nemotron-H implementation snapshot: `modeling_nemotron_h.py` reuses the Transformers model implementation previously retained for V10. Git blob `74b3ff8a9b0bc3209fcadecb68e4868698a61f2e`, SHA-256 `e469efaf59df2a3a3d2b373fac5fb09cc3e9298a523c793bf650c54bedb05894`. The Mamba-2 recurrence is supported by `mamba2_selective_state_update` and `mamba2_scan_forward`; layer pattern and dimensions derive from the separate Nano 30B configuration.

Flash-Next text backbone: `qwen_modeling.py` is the unchanged local Transformers Qwen4Exp snapshot, SHA-256 `4f54bb4265ef3e76a4a088e80fc6d7a4517bbb7faa90d9d53f9cb830c1200b21`. Model config at [812d96e](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/812d96e10a0dd82b69d749e68693698cf6c36daa/config.json). The main-branch source URL is a locator, the included file content is the fixed evidence.

Qwen4-35B-A3B: `modeling_qwen4_moe.py` is the downloaded public Transformers source snapshot, SHA-256 `c9631783e2a1ed9719a325a7a681f19b4e53b3763eaf943bc18d40e5ee0ed164`. [Model config revision a356675](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/a35667515bad69354d760993f9bb9630622bfc6d/config.json). The config JSON is a semantic copy of the official raw JSON viewed at this revision.

## Public catalog expansion

New modeling and configuration snapshots are from the fixed Transformers commit `c7dbc44b01662fbf53f9e39bd0ab1902f3e4a20c`. The exact source URL and SHA-256 for each model are recorded in `../catalog.json` and the model spec. Configurations are reviewed public Hugging Face facts at the listed revisions. Public mirrors are explicitly labeled.

Additional source snapshots for the December 2026 intake:

- [modeling_qwen3_5.py](https://github.com/huggingface/transformers/blob/a8007138aa16822b56ed839c3dfbc0e578250328/src/transformers/models/qwen3_5/modeling_qwen3_5.py) (dense hybrid)
- [modeling_qwen3_5_moe_expansion.py](https://github.com/huggingface/transformers/blob/a8007138aa16822b56ed839c3dfbc0e578250328/src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py) (MoE hybrid, pinned expansion snapshot)
