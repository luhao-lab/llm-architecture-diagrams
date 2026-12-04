# Independent rendered-image review

An independent fresh-context reviewer received only the raster renderings, with no implementation or configuration. Scores reflect visual learning quality, not objective mathematical accuracy or external hosted vision API measurements. The reviewer used the same rubric across iterations: complete backbone, hierarchy, spacing, labels, wires and nonredundant details.

| Model | Initial | Revised | Final |
| --- | ---: | ---: | ---: |
| Olmicro | 8.0 | 8.4 | 8.4 |
| LFM3 | 8.2 | 8.7 | 8.7 |
| Gemma4 31B | 7.7 | 8.5 | 8.5 |
| Command A+ | 6.8 | 8.0 | 8.7 |

- **Command A+** — the first dotted expansion connector crossed the adjacent MoE node. The branch callout was routed through a clear lane and the three add inputs separated. The final review required the residual to start at the current layer input, which was corrected and accepted on a third image-only pass.
- **Gemma4** — shared K/V projection is highlighted, the schedule names local and global attention explicitly, duplicate details are removed.
- **LFM3** — the output gate rail is shorter, and the GQA card explains cache growth rather than repeating head counts. The exact layer order remains visible.
- **Olmicro** — gate projection is readable at the same scale as its peers. Compact decay and write equations remain visible, while the detailed state description is shortened.

| Model | Initial image | Final image |
| --- | --- | --- |
| Olmicro | [PNG](images/olmicro_2_7b.png) | [PNG](images/olmicro_2_7b_revised.png) |
| LFM3 | [PNG](images/lfm3_1_7b.png) | [PNG](images/lfm3_1_7b_revised.png) |
| Gemma4 31B | [PNG](images/gemma4_31b.png) | [PNG](images/gemma4_31b_revised.png) |
| Command A+ | [PNG](images/command_a_plus.png) | [PNG](images/command_a_plus_final.png) |

The [automatic candidate review](../expanded_2026-12-04.json) separately records geometry/raster metrics for all nine promoted models.
