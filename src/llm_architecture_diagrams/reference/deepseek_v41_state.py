"""Logical ownership of the DeepSeek V4.1 Flash text backbone's shared banks."""

from .state import ExecutionPlan, ExecutionStep, StateSlot


def compressed_attention_plan(config, phase="decode", *, dtype="bfloat16"):
    """Describe shared global/index banks, candidate masks and Top-K IDs.

    Accepts the pinned text config, excluding MTP, local rings, compressor
    tails and production quantization storage. C1/C2 bind compressed positions
    for each compression ratio. The dtype is a logical storage assumption.
    K1/K2 bind active selection widths, which may be smaller than index_topk early in a sequence. Account for sequence and
    step lifetimes separately. This schedule describes inter-layer data flow,
    not the order of tensor operations inside a layer. Reads and writes are
    logical routes. Before a group completes, the actual indexer can be skipped.
    """
    if phase not in {"prefill", "decode"}:
        raise ValueError("This inference schedule supports prefill and decode")

    depth = config["num_hidden_layers"]
    ratios = config["compress_ratios"][:depth]
    if len(ratios) != depth:
        raise ValueError("Compression schedule must cover the text backbone")

    kv_sources = set(config["kv_source_layer_ids"])
    index_sources = set(config["index_source_layer_ids"])
    candidate_source = config["candidate_source_layer_id"]
    slots, steps = [], []
    banks, selections, candidates = None, None, None
    bank_ratio = None
    for layer, ratio in enumerate(ratios):
        name = f"layer_{layer}"
        reads, writes = [], []
        if ratio:
            if layer in kv_sources:
                if layer not in index_sources:
                    raise ValueError(f"{name} must also own its index keys")
                bank_ratio = ratio
                selections = None
                banks = (f"{name}.global_kv", f"{name}.index_k")
                for bank, width in zip(banks, (config["head_dim"], config["index_head_dim"])):
                    slots.append(StateSlot(bank, name, ("B", f"C{ratio}", width),
                                           dtype, external=phase == "decode"))
                if phase == "decode":
                    reads.extend(banks)
                writes.extend(banks)
            elif banks is None or bank_ratio != ratio:
                raise ValueError(f"{name} has no compatible compressed bank owner")
            else:
                reads.extend(banks if layer in index_sources else banks[:1])

            if layer in index_sources:
                selections = f"{name}.topk_ids"
                slots.append(StateSlot(selections, name, ("B", "T", f"K{ratio}"), "int32", "step"))
                writes.append(selections)
                if layer == candidate_source:
                    candidates = f"{name}.candidate_mask"
                    slots.append(StateSlot(candidates, name, ("B", "T", f"C{ratio}"), "bool", "step"))
                    writes.append(candidates)
                elif candidates is not None:
                    reads.append(candidates)
            elif selections is None:
                raise ValueError(f"{name} has no Top-K source")
            else:
                reads.append(selections)
        steps.append(ExecutionStep(name, name, name, tuple(reads), tuple(writes)))

    return ExecutionPlan(phase, tuple(steps), tuple(slots))
