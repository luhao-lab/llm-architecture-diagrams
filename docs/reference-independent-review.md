# Independent review of the standard PyTorch reference upgrade

Date: 2026-12-05. Reviewed against production base `e01c75347854dfd41a23284ed03101cfbb7b2b36` and the isolated reference upgrade. This report distinguishes the initial pilot baseline from independent checks added during the upgrade.

## Reproduced baseline

- Pilot's `test_reference.py`: **11/11 unittest methods passed**, including regeneration of reference graphs and 83 source-parity cases contained in the three existing validation catalogs.
- Original pilot full regression: **165 methods, 163 passed, 2 environmental errors**. Both errors were `PermissionError: [Errno 1] Operation not permitted` when the model-provider tests attempted `ThreadingHTTPServer.bind(("127.0.0.1", 0))` in the restricted local environment. They do not establish application failures or passes; rerun them in ordinary CI. The site verifier independently reported 76 models, 667 reviewed views, 79 HTML pages, and valid local links/vector PDFs.
- Model evidence audit: **76 model records**, of which 69 are full legacy reviewed atlas records and 7 are overview-only. Configuration status is exact for 69 (64 full, five overview), adapted for five full records, and unavailable for two overview records. Of all 76 records, 74 have a source digest and 56 have a model record with a direct non-`luhao-lab` source URL. These counts are not claims of executable model parity.

The seven overview records remain separated from full-model evidence: `minimax_m4`, `muse_spark_open`, `kimi_k3`, `kimi_k3_1_pro`, `longcat_2_5`, `hy4_flash`, and `step_5_preview`. The first two lack exact available configuration evidence; the others have exact configuration metadata but incomplete model-specific forward evidence. A source snapshot or matching family does not by itself promote an overview to a validated complete model.

## Independent numerical review

**16/16 methods passed** in `tests/test_reference_independent.py` (2.815 s in the local Python 3.12 / Torch 2.6.0.dev20241112 environment). The expected path executes AST-extracted original function bodies verified against content-addressed upstream snapshots; it does not call the reference module being tested. Synthetic weights and inputs are deliberately small, with nontrivial states and boundary conditions.

| Check | Original source snapshot digest prefix | Independently verified scope |
|---|---|---|
| Qwen3.5 gated GQA | `80ae053db19ba6e1` | Partial RoPE, offset RMSNorm with nonzero gains, per-head interleaved Q/gate, FP32/BF16 output, weights, KV state, training dropout, FP32 gradients; independent causal mask |
| GPT-OSS attention sink | `c5e56488731c1964` | Half-size rotary factors, native-precision sink softmax, nonzero sink, sliding-window mask, training dropout, FP32/BF16 output/cache/weights and FP32 gradients |
| Qwen3.5 GatedDeltaRule | `80ae053db19ba6e1` | Grouped value heads, near-zero key normalization epsilon, FP32/BF16 recurrent output and state, direct source recurrent and source parallel chunk solver including padded tail, chunk continuity and FP32 gradients |
| GLM key-wise KDA | `ae1346cc65049a5e` | Direct recurrent source, key-wise decay, nonzero initial state, FP32 output/final state/all gradients |
| Nemotron Mamba2 scan | `a49ac88809f5935d` | Original chunk scan, finite dt limit and nonzero initial state, FP32/BF16 state/output, FP32 gradients |
| Gemma2 GeGLU | `79611ed9e2e55a21` | Exact upstream MLP output and all gradients |
| GPT-OSS routed FFN | `c5e56488731c1964` | Actual top-k logits, weights and IDs, separately packed interleaved/transposed source expert weights and bias, clipping, input/parameter gradients; every expert hit in the fixture |
| DeepSeek V4 and V4.1 scoring/experts | `ce962f1face79d4f`, `e5decd76fe70fd56` | Token-map hash selection versus temperature/corrected learned selection, uncorrected weights, FP32 weighted intermediate before down projection, activation clipping, BF16 and FP32 output, FP32 gradients |
| V4.1 sparse candidate selection + DSA top-k | `e5decd76fe70fd56`, `9b9d9ea1a8a78588` | Actual candidate mask and masked top-k source, initial empty query, incomplete last block, budgets 0/1/6/15, invalid sentinel and order invariants |
| V4.1 compressor | `e5decd76fe70fd56` | Ratio 1/4, short prefill below group size, one-token decode, FP32/BF16 outputs and tail state; before RoPE/quantization |
| Inkling2 loop attention residual, message retrieval and gate | `ce9e8398b96e2fd0` | Original normalized depth-attention and signed message gate forward plus all FP32 gradients |
| Inkling2 reset loop scheduler | `ce9e8398b96e2fd0` | Actual model scheduler with injected synthetic layer fixture, 8 parameter layers / 16 invocations, reset and previous-pass messages, distinct cache ownership, gradients and second stateful invocation. This is scheduler evidence, **not complete Inkling checkpoint/model parity**. |
| Engram hashing | `11f35ecbead8150c` | Original n-gram hash over a supplied compressed token map with fixed primes/multipliers, DEAD spans, three chunk boundaries, final tail-state equivalence. Tokenizer compression construction is not tested. |
| Engram signed-square-root gated write | `e5decd76fe70fd56` | Original local table lookup and residual-copy write, nontrivial learned weights, masked tokens pass unchanged, FP32/BF16 and FP32 gradients; no distributed embedding sharding |
| GPT-OSS real-config YaRN and layer schedule | `c5e56488731c1964`, `5b3fbc516d1448db` | Actual head size and source rotary factors at positions 0/1/4095/4096/131071, BF16, both real model Meta constructions, layer types, FP32 norm gains and logical KV bytes. No real physical sliding-cache claim. |
| Qwen3.5/3.6/3.8 hybrid text mRoPE and mixed state plan | `0d8c4de0515f57c1`, `80ae053db19ba6e1` | Actual-config source text mRoPE recomposition with identical positional axes at positions 0/1/32767/100000, BF16; preserve checkpoint layer schedule with reduced widths on Meta; independently calculate full-attention KV vs BF16 convolution storage plus FP32 recurrent matrix bytes. |

Reproduction in a normal environment:

```bash
python -m pip install -e '.[numerical]'
python -m unittest discover -s tests -p test_reference_independent.py -v
```

Separately reviewed and reran the six-model full-attention family suite (`test_reference_families.py`: 2/2 methods, 30 reduced subcases); no circular arithmetic between expected and standard paths. Inspected source-specific Mistral bias defaults, Mixtral FP32 selected routing weights, MiniCPM's Llama binding, Seed-OSS output bias and residual dropout placement, and Granite attention/embedding/residual/logit scaling. Actual-config Meta construction validates parameter geometry/state accounting; Meta construction is not the same as an actual-config full numerical forward.

Interim expanded reference regression after adding the GPT-OSS full model and recurrent/sparse mechanisms: **75/75 non-frozen unittest methods passed** (7.441 s); only the three frozen artifact/coverage checks were excluded while their inputs were being actively regenerated. This is not a substitute for the final all-tests run after integration.

## Full text-backbone extension re-review

The model-level tests below were rerun separately in the review environment after implementation. They execute original pinned source computations with separately mapped synthetic weights; each scope remains reduced CPU semantic parity, not full-size checkpoint arithmetic equivalence. The real configuration is used for Meta construction and parameter/state geometry.

| Suite | Independent rerun | Scope and result |
|---|---:|---|
| `test_reference_dsa_model.py` | **3/3** (6.291 s) | DeepSeek V3.2, GLM-5 and GLM-5.3: original eager attention/indexer/model/layer/LM and expert Forward methods, an independently specified physical-index mask and source cache shim, FP32 logits/parameter gradients, BF16 logits/cache, full prefill versus chunks/decode. |
| `test_reference_minimax_model.py` | **3/3** (6.327 s) | M2 and M2.5: original norm/attention/rotary, layer, model, LM, router and packed expert Forward, eight reduced source parity scenarios, FP32 gradients, BF16 continuation, independent chunk-consistency and actual-config Meta contracts. |
| `test_reference_nemotron_model.py` | **3/3** (7.736 s) | Nano, Lightning, Ultra and Super-VL **text** models: source AST full Model and LM classes, actual layer order at reduced dimensions, packed expert weights mapped independently, FP32 gradients and stateful chunks; a fifth Lightning BF16 scenario. Also validates actual-config Meta, state-byte formulas and invalid cache shapes. |

Independently compared raw versus normalized configuration fields and the pinned construction logic. DSA schedules agree with `configuration_glm_moe_dsa.py`: DeepSeek V3.2 uses 61/61 index owners, GLM-5 78/78, and GLM-5.3 21/78 (57 readers). GLM-5.3 reuses the previous index owner's **step-local top-k indices**, rather than duplicating its persistent index keys. Each layer retains its own MLA latent/rotated-key state. BF16 logical persistent state per token per sample is 85,888, 109,824 and 95,232 bytes respectively. For DeepSeek V3.2 and both GLMs, raw and normalized dimensions, dense/routed MLP schedule and indexer schedule agree. MiniMax's actual M2/M2.5 configuration has 62 layers, 48 Q heads / 8 KV heads of width 128, full-width (not per-head) Q/K normalization, a 64-dimensional rotary subspace and 256 experts with top-8 sigmoid correction; MTP is not part of this scope.

Nemotron source-defined layer types match the exact raw configurations, including legacy pattern conversion. Each layer is a single pre-norm mixer plus residual, not a conventional attention-plus-FFN pair. The source attention does not apply rotary. Nano and Lightning each have 23 Mamba, 23 MoE and 6 attention layers; Ultra has 48/48/12; Super-VL's text LM has 40/40/8. The independently computed BF16 logical persistent state comprises fixed convolution history plus FP32 SSM state of 49,364,992 bytes per sample for Nano/Lightning, 409,731,072 for Ultra, and 171,048,960 for Super-VL, plus 6,144 / 12,288 / 8,192 bytes per token respectively for attention K/V. These counts do not include physical serving allocation, quantization or multimodal state.

Public registry review: all 27 already-registered model IDs were individually instantiated through `reference.models.build_model(name, device="meta", dtype=torch.bfloat16)`. Each LM-head shape matched the bound real configuration (including nested `text_config` bindings), with no construction failure. The separate Nemotron test then covered the four new model IDs. This verifies 31 full-reference builders at this checkpoint, not all 76 legacy atlas models.

Final independent non-frozen regression in this review: **91/91 unittest methods passed in 56.575 seconds**. This run included the newly added full-reference model tests, additional source-backed FFN components, and all registered real-config Meta builders. Only `test_frozen_coverage_matches_real_catalog`, `test_frozen_catalog_matches_current_executable_contracts`, and `test_extended_metadata_bound_to_current_code_and_models` were explicitly excluded because the compiler/publication outputs were still being regenerated. The complete frozen-artifact and full-project regression are separate integration gates.

## Critical review findings and limitations

- Model composition and source arithmetic are distinct. An oracle with an upstream layer's Forward but the reference-selected FFN type could fail to detect wrong dense/MoE scheduling; validate that schedule separately against the original constructor and config. Likewise use independent caller mask fixtures instead of sharing an untested reference-generated mask between both paths.
- State accounting must use a single explicit ownership plan; a runtime KV-shape helper is not a second state schema. Reused parameter layers do not imply reused caches, and shared readers do not allocate a new state copy. Distinguish a temporary logical working bank from persistent cache capacity.
- Dynamic dispatch and loops may yield only an execution-verified boundary graph. Mark such a graph as a boundary, never an expanded internal computation graph. The observed output signature is sample-specific, not proof for all input lengths or branch choices.
- Cost counts based on executed Linear/Conv hooks are an explicitly incomplete reduced-fixture arithmetic count. They do not include every tensor operator, quantization overhead, distributed communication, backward activation storage or actual kernel throughput.
- Most new mechanisms have reduced CPU semantic parity, not checkpoint equivalence or a production fused/quantized kernel. In particular the sparse/compressed attention reference omits actual FP4/FP8/QAT/TP behavior; source bindings for full-model or hardware claims must remain separately qualified.
- Retain exact source revision/configuration digest bindings. Older repository mirror URLs are sufficient to locate reviewed content-addressed bytes, but should not be described as an original upstream attribution where the original URL is missing.
