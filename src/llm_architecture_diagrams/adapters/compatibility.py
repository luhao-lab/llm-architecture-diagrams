"""Define which checkpoint configuration changes reviewed adapters can represent."""
from llm_architecture_diagrams.core.schema import SpecError

GELU_FAMILIES = {'gemma2', 'gemma3_text', 'gemma4_text', 'gemma4_unified_text'}
DIMENSIONS = {
    'hidden_size', 'num_hidden_layers', 'vocab_size', 'max_position_embeddings',
    'num_attention_heads', 'num_key_value_heads', 'head_dim', 'intermediate_size',
}
METADATA = {
    '_diagram', '_name_or_path', 'transformers_version', 'torch_dtype', 'dtype',
    'bos_token_id', 'eos_token_id', 'pad_token_id', 'initializer_range',
    'quantization_config',
}
FAMILY_DIMENSIONS = {
    'qwen3_moe': {'num_experts', 'num_experts_per_tok', 'moe_intermediate_size'},
    'qwen3_5_moe_text': {'num_experts', 'num_experts_per_tok', 'moe_intermediate_size',
                        'shared_expert_intermediate_size', 'linear_num_key_heads',
                        'linear_num_value_heads', 'linear_key_head_dim',
                        'linear_value_head_dim', 'linear_conv_kernel_dim', 'layer_types'},
    'qwen3_5_text': {'linear_num_key_heads', 'linear_num_value_heads', 'linear_key_head_dim',
                     'linear_value_head_dim', 'linear_conv_kernel_dim', 'layer_types'},
}


def validate_activation(config,kind=None):
    kind = kind or config.get('model_type')
    expected = 'situ' if kind == 'ernie5_5_moe' else 'relu2' if kind == 'nemotron_h_puzzle' else 'gelu_pytorch_tanh' if kind in GELU_FAMILIES else 'swigluoai' if kind=='minimax_m3_vl' else 'silu'
    for field in ('hidden_act', 'hidden_activation'):
        if field in config and config[field] != expected:
            raise SpecError(f'{kind}: {field}={config[field]!r} differs from reviewed {expected!r} activation')
    if kind == 'nemotron_h':
        for field, activation in (('mlp_hidden_act', 'relu2'), ('mamba_hidden_act', 'silu')):
            if config.get(field, activation) != activation:
                raise SpecError(f'{kind}: unsupported {field}')


def validate_variant(reference, candidate):
    """Reject unreviewed structural changes, including new flags and source classes."""
    wrapped = next((key for key in ('text_config','llm_config') if key in reference), None)
    candidate_wrapped = next((key for key in ('text_config','llm_config') if key in candidate), None)
    if wrapped != candidate_wrapped:
        raise SpecError('Checkpoint configuration nesting differs from the reviewed template')
    old = reference[wrapped] if wrapped else reference
    new = candidate[wrapped] if wrapped else candidate
    kind = old.get('model_type',reference.get('model_type'))
    if kind != new.get('model_type',candidate.get('model_type')):
        raise SpecError('Model type differs from reviewed adapter')
    allowed = DIMENSIONS | METADATA | FAMILY_DIMENSIONS.get(kind, set())
    missing = object()
    changed = {key for key in old.keys() | new.keys()
               if old.get(key, missing) != new.get(key, missing)}
    unsupported = changed - allowed
    if wrapped:
        unsupported |= {key for key in reference.keys() | candidate.keys()
                        if key not in METADATA | {wrapped}
                        and reference.get(key, missing) != candidate.get(key, missing)}
    if unsupported:
        raise SpecError('Unreviewed configuration changes: ' + ', '.join(sorted(unsupported)))
    validate_activation(new,kind=kind)
    return changed - METADATA
