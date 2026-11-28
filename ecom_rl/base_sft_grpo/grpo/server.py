"""Pinned verl vLLM extension enforcing the 1024-token per-decision limit."""
import ray
from vllm import SamplingParams
from vllm.inputs import TokensPrompt
from verl.workers.rollout.replica import TokenOutput
from verl.workers.rollout.vllm_rollout.vllm_async_server import vLLMHttpServerBase,vLLMReplica
from verl.experimental.agent_loop.agent_loop import AgentLoopManager


class CappedServerBase(vLLMHttpServerBase):
    async def generate(self,prompt_ids,sampling_params,request_id,image_data=None):
        params=dict(sampling_params)
        limit=min(int(params.pop('max_tokens',1024)),1024,self.config.max_model_len-len(prompt_ids))
        if limit<=0:raise ValueError('No context budget; do not truncate history')
        params['logprobs']=0 if params.pop('logprobs',False) else None
        sampling=SamplingParams(max_tokens=limit,**params)
        final=None
        async for output in self.engine.generate(TokensPrompt(prompt_token_ids=prompt_ids),sampling,request_id):final=output
        if final is None:raise RuntimeError('Empty vLLM response')
        choice=final.outputs[0];ids=choice.token_ids
        probabilities=([entry[token].logprob for token,entry in zip(ids,choice.logprobs)] if choice.logprobs is not None else None)
        return TokenOutput(token_ids=ids,log_probs=probabilities)


CappedServer=ray.remote(CappedServerBase)


class RetailReplica(vLLMReplica):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.server_class=CappedServer


class RetailAgentLoopManager(AgentLoopManager):
    def __init__(self,*args,**kwargs):
        self.rollout_replica_class=RetailReplica
        super().__init__(*args,**kwargs)
