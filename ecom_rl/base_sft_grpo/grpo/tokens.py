"""Preserve actual sampled IDs; append only external observation/template IDs."""
from ecom_rl.common.api import api_payload
from ecom_rl.base_sft_grpo.sft.serializer import normalize_messages
from ecom_rl.common.protocol import ProtocolError


class TokenStream:
    def __init__(self, tokenizer, prompt_limit=6144, response_limit=10240, system_prompt=None,
                 max_generated_tokens=None):
        self.tokenizer = tokenizer
        self.system_prompt = system_prompt
        self.prompt_limit, self.response_limit = prompt_limit, response_limit
        self.max_generated_tokens = max_generated_tokens
        self.prompt_ids, self.response_ids, self.mask, self.segments = [], [], [], []
        self.previous_count = None

    def messages(self, request):
        messages = normalize_messages(api_payload(request, {'api_parameters': {}}, 'local')['messages'])
        if self.system_prompt is not None:
            if not self.system_prompt.startswith(request.policy):
                raise ValueError('Teacher system prompt differs from live Retail policy')
            messages[0]['content'] = self.system_prompt
        return messages

    def context(self, request):
        messages = self.messages(request)
        args = dict(tools=list(request.tools), enable_thinking=False, tokenize=False)
        rendered = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, **args)
        if self.previous_count is None:
            prompt_ids = self.tokenizer.encode(rendered, add_special_tokens=False)
            if len(prompt_ids) > self.prompt_limit:
                raise ProtocolError('Initial prompt exceeds fixed prompt budget')
            self.prompt_ids = prompt_ids
        else:
            if len(messages) <= self.previous_count or messages[self.previous_count]['role'] != 'assistant':
                raise ProtocolError('Public history is not append-only')
            external=messages[self.previous_count+1:]
            if not external or any(m['role'] not in {'user','tool'} for m in external):
                raise ProtocolError('Unexpected external observation roles')
            tail=self.tokenizer.apply_chat_template(external,add_generation_prompt=True,
                                                    enable_thinking=False,tokenize=False)
            if not rendered.endswith(tail):
                raise ProtocolError('External chat-template suffix is not independently renderable')
            # Sampled output ends at im_end; the trailing newline is template context.
            suffix = '\n' + tail
            ids = self.tokenizer.encode(suffix, add_special_tokens=False)
            if len(self.response_ids)+len(ids) >= self.response_limit:
                # Failed episodes still cross verl's fixed-size transport.
                # Reject before mutation so their diagnostic tensors fit too.
                raise ProtocolError('Full conversation exceeds response budget; no truncation')
            self.response_ids.extend(ids); self.mask.extend([0]*len(ids))
        self.previous_count = len(messages)
        if len(self.response_ids) >= self.response_limit:
            raise ProtocolError('Full conversation exceeds response budget; no truncation')
        return self.prompt_ids + self.response_ids

    def append(self, ids):
        if not ids or len(self.response_ids)+len(ids) > self.response_limit:
            raise ProtocolError('Invalid generated token span')
        if self.max_generated_tokens is not None and sum(self.mask) + len(ids) > self.max_generated_tokens:
            raise ProtocolError('Episode generated token budget exhausted')
        start = len(self.response_ids)
        self.response_ids.extend(ids); self.mask.extend([1]*len(ids))
        self.segments.append({'step_id':len(self.segments),'start':start,'end':len(self.response_ids)})
