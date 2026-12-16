"""Opt-in single-stream Qwen2 draft for cached.speculative_cached, batch one."""
from types import SimpleNamespace
import torch


class GraphDraft:
    """One active request per instance. Capture after merging adapters and setting eval mode."""
    def __init__(self, model, capacity=8448):
        self.model=model
        self.config=c=model.config
        self.training=model.training
        self.device=model.device
        if self.training or self.device.type!='cuda' or c.model_type!='qwen2' or model.model.has_sliding_layers:
            raise ValueError('Requires a CUDA Qwen2 eval model with full attention')
        self.capacity=capacity
        self.length=0
        shape=(1,c.num_key_value_heads,capacity,c.hidden_size//c.num_attention_heads)
        self.buffers=[torch.zeros(shape,device=self.device,dtype=model.dtype)
                      for _ in range(2*c.num_hidden_layers)]
        self.axis=torch.arange(capacity,device=self.device)
        self.graphs={}
        self.replay=True

    def get_seq_length(self):
        return self.length

    def crop(self,n):
        if not 0<=n<=self.length:
            raise ValueError('Invalid rollback')
        self.length=n

    def update(self,key,value,layer_idx,cache_kwargs):
        k,v=self.buffers[2*layer_idx:2*layer_idx+2]
        pos=cache_kwargs['cache_position']
        k.index_copy_(2,pos,key)
        v.index_copy_(2,pos,value)
        return k,v

    def step(self,x,pos):
        mask=(self.axis[None,:]<=pos[:,None])[None,None]
        return self.model(input_ids=x,cache_position=pos,position_ids=pos[None],
                          attention_mask={'full_attention':mask},past_key_values=self,
                          use_cache=True,logits_to_keep=1).logits

    @torch.inference_mode()
    def capture(self):
        if self.length or self.graphs:
            raise ValueError('Capture once before prefill')
        stream=torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for width in (1,2):
                ids=torch.zeros((1,width),device=self.device,dtype=torch.long)
                pos=self.axis[:width].clone()
                for _ in range(3):
                    self.step(ids,pos)
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,stream=stream):
                    logits=self.step(ids,pos)
                self.graphs[width]=(ids,pos,graph,logits)
        torch.cuda.current_stream().wait_stream(stream)

    @torch.inference_mode()
    def __call__(self,input_ids,past_key_values=None,use_cache=True,logits_to_keep=1):
        n=input_ids.size(1)
        start=0 if past_key_values is None else self.length
        if (not use_cache or logits_to_keep!=1 or input_ids.shape!=(1,n)
                or not n or start+n>self.capacity):
            raise ValueError('Unsupported draft shape or cache capacity')
        if past_key_values is None:
            result=self.model(input_ids=input_ids,use_cache=True,logits_to_keep=1)
            for i,layer in enumerate(result.past_key_values.layers):
                self.buffers[2*i][:,:,:n].copy_(layer.keys)
                self.buffers[2*i+1][:,:,:n].copy_(layer.values)
            logits=result.logits
        else:
            if past_key_values is not self or n not in (1,2):
                raise ValueError('Expected this draft cache and one or two pending tokens')
            positions=self.axis[start:start+n]
            if self.replay:
                ids,pos,graph,out=self.graphs[n]
                ids.copy_(input_ids)
                pos.copy_(positions)
                graph.replay()
                logits=out.clone()
            else:
                logits=self.step(input_ids,positions)
        self.length=start+n
        return SimpleNamespace(logits=logits,past_key_values=self)
