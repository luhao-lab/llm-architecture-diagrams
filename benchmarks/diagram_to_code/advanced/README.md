# Advanced frozen-image reconstruction

Five source-reviewed mechanisms were frozen as images. Each independent candidate
writer received only its image and the tensor interface. The oracle extracts
the indicated pure CPU functions and methods from fixed upstream source
snapshots. No model weights or hardware kernels are required.

| Mechanism | Final reduced cases |
| --- | ---: |
| Mistral compressed MLA expansion and position scale | 3/3 |
| Llama 4 input-gated MoE | 3/3 |
| Gemma 4 router | 3/3 |
| Ergo learned residual gate | 4/4 |
| Nemotron latent MoE, including two related variants | 3/3 |

[Final protocol](protocol.json) · [Final results](results_round2.json)

## Iteration

The [first round](round1/results_round1.json) passed its 15 frozen cases. The
candidate writers identified a misleading generic weighted-merge label on the
Llama 4 illustration and a shared-branch wire crossing the latent projection
box on the Nemotron diagram. These were corrected, along with the generic
shared-branch caption for Gemma and the chunked-vs-global attention mask.

An extra [Ergo saturation diagnostic](round1/saturation_diagnostic.json)
revealed cancellation from the equivalent expression `sqrt(1-a*a)`.
The revised diagram includes the stable source expression
`sqrt(1+a) * exp(-softplus(w)/2)`. A fresh image-only writer reconstructed
that expression; the second round includes the saturation case.

The unchanged Mistral image retains its original candidate. The other four
revised images received new independent candidates. The original images,
protocol, candidate code and report are retained under `round1/`.

The Nemotron Ultra image supports synthetic parameter fixtures for its related
Super-VL and Lightning source implementations. Such results are labeled
related-variant checks in Model Preview. Tests cover the specified operators,
input gradients and selected routing IDs; full checkpoint equivalence and
serving performance require separate experiments.
