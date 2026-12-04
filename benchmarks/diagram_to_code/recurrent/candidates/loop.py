import torch


def forward(x, start, end, total, passes, block_size, layer_fn, message_fn, final_fn):
    partial = x
    bank = x.new_empty((x.shape[0], x.shape[1], 0, x.shape[2]))
    slots = []

    def visit(index, partial, bank, messages, slot):
        incoming = partial
        partial = layer_fn(index, partial, bank, messages, slot)
        if index % block_size == 0:
            bank = torch.cat((bank, incoming.unsqueeze(2)), dim=2)
        slots.append(slot)
        return partial, bank

    for index in range(start):
        partial, bank = visit(index, partial, bank, None, index)

    prelude_partial = partial
    prelude_bank = bank
    core_size = end - start
    previous_bank = None
    previous_partial = None

    for pass_index in range(passes):
        partial = prelude_partial
        bank = prelude_bank

        for index in range(start, end):
            core_index = index - start
            if pass_index == 0:
                messages = None
                slot = index
            else:
                messages = message_fn(previous_bank, previous_partial, core_index)
                slot = total + (pass_index - 1) * core_size + core_index
            partial, bank = visit(index, partial, bank, messages, slot)

        # Only completed states strictly inside this core pass feed retrieval.
        # The boundary at the beginning of the core belongs to the prelude.
        first_internal = prelude_bank.shape[2] + int(start < end and start % block_size == 0)
        previous_bank = bank[:, :, first_internal:, :]
        previous_partial = partial

    for index in range(end, total):
        partial, bank = visit(index, partial, bank, None, index)

    return final_fn(bank, partial), torch.tensor(slots, dtype=torch.int64, device=x.device)
