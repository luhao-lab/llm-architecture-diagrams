# Dense Attention · compositional PyTorch diagrams

The target is executable PyTorch code as the source of calculation and state
dependencies. Share a diagram asset when the implementation, invocation and
view are identical. Reuse the local layout template when a parameter changes
without changing the topology. Build larger graphs by connecting typed inputs
and outputs of the existing child graphs.

## First vertical slice

The Llama 3.1 8B and Qwen3 8B pages link to actual-configuration Meta Tensor
prefill and decode diagrams. The interactive path is Token to logits → Decoder
stack → Decoder block → GQA → AttentionCore. The stack page groups equivalent
block calls and lists each invocation's distinct key and value bindings.

Both models use the same 32Q/8KV, head-dimension 128 Core asset in each phase.
The Qwen3 GQA wrapper retains its Q/K norm. The comparison page includes a
synthetic 24Q/8KV decode case using the same Core template as 32Q/8KV. This is
a separate invocation and a separate SVG with matching non-text geometry.

The compiler materializes typed FX port bindings and validates their
transitive input/output dependencies against a separate fully expanded FX
trace of the same native forward. It specializes the fixed cache tuple length.
Prefill uses a zero-length K/V history so the explicit Cache ports are retained.
Displayed model, Block and GQA SVGs focus on the primary output. Cache outputs
and exact child argument bindings are retained in the port view and downloadable
IR. The separate dense reference numerical tests compare reduced tensors,
logits and KV state with the pinned upstream models. The diagrams use actual
dimensions on Meta rather than loaded checkpoint weights or server runtimes.

## Reproduce

```sh
python -m llm_architecture_diagrams.reference.composition.compile
python -m unittest discover -s tests -p 'test_reference_dense_composition.py' -v
llm-diagrams build-site
llm-diagrams verify
```

The static tests resolve the real linked SVGs, compare 32Q/24Q geometry and
deliberately swap same-shaped K/V input and output ports. The numerical job additionally
regenerates the typed call graph from PyTorch. QSA, DeepSeek V4.1 and full
training paths are subsequent migrations.
