"""Selective protocol-token training with PEFT 0.17.1 tied input/output rows."""
import copy

import torch
from peft import LoraConfig, get_peft_model
from peft.utils.save_and_load import (
    get_peft_model_state_dict, load_peft_weights, set_peft_model_state_dict,
)

PROTOCOL_TOKENS = (
    '<|im_start|>', '<|im_end|>', '<tool_call>', '</tool_call>', '<think>', '</think>',
)


def protocol_token_ids(tokenizer):
    ids = [tokenizer.convert_tokens_to_ids(token) for token in PROTOCOL_TOKENS]
    if len(set(ids)) != len(ids) or any(
        tokenizer.encode(token, add_special_tokens=False) != [index]
        for token, index in zip(PROTOCOL_TOKENS, ids)
    ):
        raise ValueError('Protocol markers must be distinct existing single tokens')
    return ids


def tied_token_parameter(model, expected_ids):
    embedding, head = model.get_input_embeddings(), model.get_output_embeddings()
    if not hasattr(embedding, 'token_adapter') or not hasattr(head, 'token_adapter'):
        raise ValueError('Both input embedding and output head must have token adapters')
    source, target = embedding.token_adapter, head.token_adapter
    if target.tied_adapter is not source:
        raise ValueError('Output token adapter is not tied to the input token adapter')
    if source.token_indices['default'] != list(expected_ids):
        raise ValueError('Unexpected trainable token indices')
    parameter = source.trainable_tokens_delta['default']
    if target.trainable_tokens_delta['default'] is not parameter:
        raise ValueError('Input/output token rows do not share the same Parameter')
    if embedding.original_module.weight is not head.original_module.weight:
        raise ValueError('Original input/output weights lost their tying')
    return parameter


def build_protocol_adapter(base, lora_options, token_ids, warm_start=None):
    if not base.config.tie_word_embeddings:
        raise ValueError('This experiment requires a tied-embedding Base')
    options = copy.deepcopy(lora_options)
    if options.get('modules_to_save') or options.get('trainable_token_indices'):
        raise ValueError('Conflicting embedding adaptation configuration')
    options['trainable_token_indices'] = list(token_ids)
    model = get_peft_model(base, LoraConfig(task_type='CAUSAL_LM', bias='none', **options))
    parameter = tied_token_parameter(model, token_ids)
    # FP32 master rows avoid losing small Adam updates to BF16 rounding.
    parameter.data = parameter.data.float()
    if warm_start is not None:
        state = load_peft_weights(str(warm_start), device='cpu')
        if not state or any('lora_' not in key for key in state):
            raise ValueError('Warm-start checkpoint must contain only old LoRA weights')
        initial = get_peft_model_state_dict(model)
        if {key for key in initial if 'lora_' in key} != set(state):
            raise ValueError('Old and new LoRA parameter sets differ')
        # PEFT expects auxiliary token rows even when warm-starting a LoRA-only
        # checkpoint; retain the newly initialized rows and overlay only LoRA.
        combined = dict(initial)
        combined.update(state)
        result = set_peft_model_state_dict(model, combined)
        if result.unexpected_keys or any('lora_' in key for key in result.missing_keys):
            raise ValueError('Incomplete LoRA warm start')
        restored = get_peft_model_state_dict(model)
        for key, value in state.items():
            if key not in restored or not torch.equal(restored[key].detach().cpu(), value):
                raise ValueError('Warm-start LoRA weight mismatch: ' + key)
    return model
