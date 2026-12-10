# Dense Attention · compositional PyTorch diagrams

The workbench is built from the same versioned catalog as the standalone SVG and linked call pages. One executable PyTorch reference and one model configuration produce the calculation dependencies, source navigation, and typed input/output bindings. Presentation rules control layout and may group connected calculations that preserve boundary dependencies.

## Component contract

| Record | Identity and responsibility |
| --- | --- |
| Definition | Component name, abstraction level, exact source path, symbol, line span, and source digest. Independent of tensor width or caller. |
| Invocation | Definition, input shapes and dtypes, phase, module configuration, and visible parameter aliases. Includes ordered FX operations and explicit return ports. |
| Call site | A particular parent operation binds its actual arguments to a child invocation. The parent path and call occurrence distinguish different layers and different parameter instances. Typed edges connect explicit output and input ports. |
| Template | Topology and local layout. An RMSNorm reached through a 4096-wide residual stream uses the same shape-free template as a 128-wide query or key head. |
| SVG asset | A concrete scoped figure, including labels and shapes. Identical typed calls share one asset. Different shape-only calls share the local layout. |

Supported dense boundaries are DecoderLM, DecoderStack, DecoderLayer, GQA, AttentionCore, SwiGLU, RMSNorm, RoPE factor generation, and Q/K rotation. The Qwen variant reaches separate Q/K RMSNorm calls; Llama omits those calls. Both still reach one AttentionCore for the same trace contract. RoPE factor generation retains frequency-policy configuration and rotation reuses the Q/K function. The stack groups equivalent layer programs while retaining each layer's distinct bindings.

The site opens the workbench at the selected model. Use module boxes or the call list to descend and breadcrumbs to return. The inspector shows the actual invocation, source excerpt, input and returned tensors, and parent bindings. Prefill/decode trace selection remains in trace settings. The ordinary SVG and linked call pages remain independently browsable.

## Gates

1. Source and configuration digests must exactly match. Every child link must resolve to its captured call and rendered node. Workbench files are verified against the catalog by the static site build.
2. Independently expand the named child ports and compare with a direct expanded FX run. Same-shape K/V input or return swaps must fail. Every nonsummarized state port remains inspectable.
3. RMSNorm links from final norm, block pre-norm, and Q/K norm must share one source definition and template while retaining distinct invocation shapes. Qwen Q and K have 32 and 8 heads. Llama must have neither Q/K norm call. RoPE variants retain their own frequency policy.
4. A synthetic 24Q/8KV attention case and a 32Q/8KV case must share identical non-text SVG geometry. The identical 32Q/8KV AttentionCore used by the two models must share its concrete asset for the same phase.
5. Fixed upstream source comparisons verify reduced CPU dense outputs, logits, and logical KV state. Actual configurations are traced using Meta Tensors. Production weights and kernel performance are outside these gates.

## Reproduce

```sh
python -m llm_architecture_diagrams.reference.composition.compile
python -m unittest discover -s tests -p 'test_reference*.py' -v
llm-diagrams build-site
llm-diagrams verify
python -m llm_architecture_diagrams.reference.composition.acceptance --output /tmp/acceptance.json
```

The composition tests reproduce the catalog, verify the SVGs, run the frozen onboarding sample and execute the sparse replay gate. The static build consumes the committed catalog without PyTorch.

## Frozen onboarding and sparse extension

The workbench has a separate acceptance section for the published sample report. The concrete sparse cases show their source, typed boundaries, and recorded ATen graph code.

The ten-model sample is fixed in `composition/acceptance.py` and intentionally spans dense, MoE, SWA, DSA, GDN, and SSM families. Each model must construct on Meta at its pinned configuration and provide an executable traced fixture. The table records the route rather than treating an expanded fixture as a finished interactive model.

| Model | Path | Gate used | Workbench |
| --- | --- | --- | --- |
| Llama 3.1 8B | Dense | Composed Meta FX | Available |
| Qwen3 8B | Dense | Composed Meta FX | Available |
| Llama 3.2 3B | Dense | Composed Meta FX | Compiler gate |
| Qwen3 30B A3B | MoE | FX + CPU-observed leaves | Fixture gate |
| GPT-OSS 20B | MoE / SWA | FX + CPU-observed leaves | Fixture gate |
| GLM-5 | DSA | FX + CPU-observed leaves | Fixture gate |
| DeepSeek V3.2 | DSA | FX + CPU-observed leaves | Fixture gate |
| Qwen3.5 397B | GDN / Attention | FX + CPU-observed leaves | Fixture gate |
| Nemotron 3 Nano | SSM / Attention | FX + CPU-observed leaves | Fixture gate |
| Nemotron 3 Ultra | SSM / MoE | FX + CPU-observed leaves | Fixture gate |

For Qwen4 QSA and DeepSeek V4.1, the executable boundary is the eager attention layer and the Full → Reindex → Reuse slice, respectively. The replay gate traces a reduced CPU prefill and a one-token decode with live state carried from prefill. It checks the same sample and a second sample with changed hidden states. Indices and exposed state are compared as part of the complete output tree. Existing pinned-source sparse tests remain independent numerical oracles. These ATen graphs specialize the tested execution and represent neither the full sparse model nor a general visualization of arbitrary data-dependent paths. Promoting these two boundaries into nested workbench pages requires partitioning the sparse execution into source-bound semantic calls and separately checking visibility/index ownership.

Loop-model onboarding, migration of the seven non-Dense fixture paths into the workbench, and independent diagram-to-code reconstruction remain separate validation milestones. The sample gate measures evidence coverage and fallback status; it does not claim a measured reduction in implementation lines.
