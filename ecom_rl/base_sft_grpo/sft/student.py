import json
import re

import torch

from ecom_rl.common.protocol import ProtocolError,parse_response
from ecom_rl.common.api import api_payload
from ecom_rl.base_sft_grpo.sft.serializer import normalize_messages


def unique_json(text):
    def pairs(items):
        result={}
        for key,value in items:
            if key in result:raise ProtocolError('Duplicate JSON key: '+key)
            result[key]=value
        return result
    return json.loads(text,object_pairs_hook=pairs)


def parse_qwen(text,schemas):
    """Strictly decode the exact Qwen XML tool format; no output repair."""
    match=re.fullmatch(r'\s*<tool_call>\s*(.*?)\s*</tool_call>\s*',text,re.S)
    if match:
        try:
            value=unique_json(match[1])
        except (ValueError,TypeError) as exc:
            raise ProtocolError('Malformed tool JSON') from exc
        if not isinstance(value,dict) or set(value)!={'name','arguments'}:
            raise ProtocolError('Malformed tool envelope')
        decision={'type':'tool_call',**value}
    else:
        if any(marker in text for marker in ['<tool','</tool','<think>','</think>','<|','###STOP###']) or ('"name"' in text and '"arguments"' in text):
            raise ProtocolError('Mixed, incomplete or invalid tool/protocol output')
        decision={'type':'text','content':text}
    parse_response(decision,schemas)
    return decision


class StudentBackend:
    def __init__(self,model,tokenizer,config):
        self.model,self.tokenizer,self.config=model,tokenizer,config
        self.rows=[]

    def __call__(self,request):
        if len(self.rows)>=self.config['evaluation']['max_assistant_turns']:
            raise ProtocolError('Assistant decision budget exhausted')
        payload=api_payload(request,{'api_parameters':{}},'local-qwen')
        messages=normalize_messages(payload['messages'])
        prompt=self.tokenizer.apply_chat_template(messages,tools=list(request.tools),tokenize=True,
            add_generation_prompt=True,enable_thinking=False)
        budget=min(self.config['evaluation']['max_new_tokens'],self.config['max_sequence_length']-len(prompt))
        if budget<=0:raise ProtocolError('Full history exceeds sequence budget; no truncation')
        device=next(self.model.parameters()).device
        inputs=torch.tensor([prompt],dtype=torch.long,device=device)
        end=self.tokenizer.convert_tokens_to_ids('<|im_end|>')
        with torch.inference_mode():
            output=self.model.generate(input_ids=inputs,attention_mask=torch.ones_like(inputs),
                max_new_tokens=budget,do_sample=False,eos_token_id=end,pad_token_id=self.tokenizer.pad_token_id,
                use_cache=True)
        ids=output[0,len(prompt):].tolist();finished=bool(ids and ids[-1]==end)
        text=self.tokenizer.decode(ids[:-1] if finished else ids,skip_special_tokens=False)
        row={'raw_output':text,'finished':finished,'prompt_tokens':len(prompt),'generated_tokens':len(ids),
            'protocol_valid':False,'tool_attempt':('<tool' in text or ('"name"' in text and '"arguments"' in text)),
            'tool_valid':False,'error':None}
        self.rows.append(row)
        try:
            if not finished:raise ProtocolError('Generation truncated before end-of-turn')
            decision=parse_qwen(text,list(request.tools))
            row.update(protocol_valid=True,tool_valid=decision['type']=='tool_call',decision=decision)
            return decision
        except ProtocolError as exc:
            row['error']=str(exc)
            raise
