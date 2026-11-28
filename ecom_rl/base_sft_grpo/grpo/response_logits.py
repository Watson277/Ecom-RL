"""Keep full causal context, project vocabulary logits only for sampled actions.

This is the same teacher-forced probability and token loss as the pinned Actor,
with a smaller LM-head output. Supports single-decision microbatches as well as
FlashAttention-2 varlen packed multi-decision microbatches (using resetting
position_ids) for text-only Qwen3 with TP/SP=1.
"""
from contextlib import nullcontext

import torch
from torch.nn.functional import pad
from verl.utils.torch_functional import logprobs_from_logits
from verl.workers.actor.dp_actor import DataParallelPPOActor


def response_forward(module, micro_batch, temperature, *, entropy_fn=None,
                     device_type='cuda', dtype=torch.bfloat16):
    ids = micro_batch['input_ids']
    attention = micro_batch['attention_mask'].bool()
    positions = micro_batch['position_ids']
    responses = micro_batch['responses']
    bsz = ids.shape[0]
    if bsz < 1 or positions.ndim != 2 or responses.shape[0] != bsz:
        raise ValueError('Response-only head requires text decisions with matching batch size')
    if temperature <= 0:
        raise ValueError('Policy probability temperature must be positive')
    width = responses.shape[-1]
    prefix = ids.shape[-1] - width

    if bsz == 1:
        n_prompt = int(attention[0, :prefix].sum())
        n_response = int(attention[0, prefix:].sum())
        if not n_prompt or not n_response:
            raise ValueError('Missing actual prompt/response tokens')
        # Original decision_batch uses left-padded prompts and right-padded output.
        if not attention[0, prefix:prefix + n_response].all() or attention[0, prefix + n_response:].any():
            raise ValueError('Response padding must be a suffix')
        labels = responses[0, :n_response]
        if not torch.equal(ids[0, prefix:prefix + n_response], labels):
            raise ValueError('Response labels differ from original sampled IDs')
        unpadded = ids[attention].unsqueeze(0)
        pos = positions[attention].unsqueeze(0)
        # The last prompt position predicts the first sampled token.
        selected = torch.arange(n_prompt - 1, n_prompt + n_response - 1, device=ids.device)
        context = nullcontext() if dtype == torch.float32 else torch.autocast(device_type=device_type, dtype=dtype)
        with context:
            output = module(input_ids=unpadded, position_ids=pos, attention_mask=None, use_cache=False,
                            logits_to_keep=selected)
            logits = output.logits.squeeze(0)
            if logits.shape[0] != n_response:
                raise ValueError('Model ignored logits_to_keep')
            logits = logits / temperature
            probabilities = (logprobs_from_logits(logits=logits, labels=labels, inplace_backward=entropy_fn is None)
                if logits.is_cuda else logits.log_softmax(-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1))
            entropy = entropy_fn(logits) if entropy_fn is not None else None
        probabilities = pad(probabilities, (0, width - n_response)).unsqueeze(0)
        if entropy is not None:
            entropy = pad(entropy, (0, width - n_response)).unsqueeze(0)
        return entropy, probabilities

    # Packed varlen path (B > 1): requires CUDA FlashAttention-2 position_ids boundary isolation.
    unpadded_parts = []
    pos_parts = []
    selected_parts = []
    label_parts = []
    resp_counts = []
    offset = 0
    for b in range(bsz):
        n_prompt = int(attention[b, :prefix].sum())
        n_response = int(attention[b, prefix:].sum())
        if not n_prompt or not n_response:
            raise ValueError('Missing actual prompt/response tokens')
        if not attention[b, prefix:prefix + n_response].all() or attention[b, prefix + n_response:].any():
            raise ValueError('Response padding must be a suffix')
        lbl = responses[b, :n_response]
        if not torch.equal(ids[b, prefix:prefix + n_response], lbl):
            raise ValueError('Response labels differ from original sampled IDs')
        row_ids = ids[b, attention[b]]
        row_pos = positions[b, attention[b]]
        unpadded_parts.append(row_ids)
        pos_parts.append(row_pos)
        selected_parts.append(torch.arange(offset + n_prompt - 1, offset + n_prompt + n_response - 1, device=ids.device))
        label_parts.append(lbl)
        resp_counts.append(n_response)
        offset += int(row_ids.numel())

    unpadded = torch.cat(unpadded_parts, dim=0).unsqueeze(0)
    pos = torch.cat(pos_parts, dim=0).unsqueeze(0)
    selected = torch.cat(selected_parts, dim=0)
    labels = torch.cat(label_parts, dim=0)
    total_resp = int(labels.numel())

    context = nullcontext() if dtype == torch.float32 else torch.autocast(device_type=device_type, dtype=dtype)
    with context:
        output = module(input_ids=unpadded, position_ids=pos, attention_mask=None, use_cache=False,
                        logits_to_keep=selected)
        logits = output.logits.squeeze(0)
        if logits.shape[0] != total_resp:
            raise ValueError('Model ignored logits_to_keep')
        logits = logits / temperature
        flat_probs = (logprobs_from_logits(logits=logits, labels=labels, inplace_backward=entropy_fn is None)
            if logits.is_cuda else logits.log_softmax(-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1))
        flat_ent = entropy_fn(logits) if entropy_fn is not None else None

    prob_rows = []
    ent_rows = [] if flat_ent is not None else None
    cursor = 0
    for n_response in resp_counts:
        prob_rows.append(pad(flat_probs[cursor:cursor + n_response], (0, width - n_response)))
        if ent_rows is not None:
            ent_rows.append(pad(flat_ent[cursor:cursor + n_response], (0, width - n_response)))
        cursor += n_response
    probabilities = torch.stack(prob_rows, dim=0)
    entropy = torch.stack(ent_rows, dim=0) if ent_rows is not None else None
    return entropy, probabilities


class ResponseOnlyPPOActor(DataParallelPPOActor):
    def _forward_micro_batch(self, micro_batch, temperature, calculate_entropy=False):
        if self.use_ulysses_sp or self.use_fused_kernels or 'multi_modal_inputs' in micro_batch:
            raise ValueError('Response-only Actor is bound to the current text TP/SP=1 configuration')
        return response_forward(self.actor_module, micro_batch, temperature,
            entropy_fn=self.compute_entropy_from_logits if calculate_entropy else None,
            device_type=self.device_name, dtype=self.param_dtype)
