"""CUDA graph islands around dynamic SDPA. Keep exact HF cache and attention shapes."""
from types import SimpleNamespace
import torch
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb, ALL_ATTENTION_FUNCTIONS


class SegmentedDraft:
    """Single-request, batch-one Qwen2 SDPA draft. Capture once on final weights."""
    def __init__(self,model):
        self.model=model
        self.config=model.config
        self.device=model.device
        self.training=model.training
        if (self.training or self.device.type!='cuda' or self.config.model_type!='qwen2'
                or self.config._attn_implementation!='sdpa' or model.model.has_sliding_layers):
            raise ValueError('Requires full-attention Qwen2 SDPA CUDA evaluation')
        self.plans={}

    def _plan(self,n,capture):
        m=self.model.model
        ids=torch.zeros((1,n),device=self.device,dtype=torch.long)
        pos=torch.arange(n,device=self.device)
        layers=[]
        inputs=[]
        for i,layer in enumerate(m.layers):
            a=layer.self_attn
            graph=torch.cuda.CUDAGraph() if capture else None
            from contextlib import nullcontext
            with torch.cuda.graph(graph,stream=torch.cuda.current_stream()) if capture else nullcontext():
                if i==0:
                    h=m.embed_tokens(ids)
                    cos,sin=m.rotary_emb(h,pos[None])
                else:
                    h=h+prev.self_attn.o_proj(buf)
                    h=h+prev.mlp(prev.post_attention_layernorm(h))
                x=layer.input_layernorm(h)
                shape=(1,n,-1,a.head_dim)
                q=a.q_proj(x).view(shape).transpose(1,2)
                k=a.k_proj(x).view(shape).transpose(1,2)
                v=a.v_proj(x).view(shape).transpose(1,2)
                q,k=apply_rotary_pos_emb(q,k,cos,sin)
            # Hold all cross-graph tensors live for the plan's lifetime.
            inputs.append((h,cos,sin))
            buf=torch.zeros_like(h)
            layers.append((graph,a,q,k,v,buf))
            prev=layer
        end=torch.cuda.CUDAGraph() if capture else None
        with torch.cuda.graph(end,stream=torch.cuda.current_stream()) if capture else nullcontext():
            h=h+prev.self_attn.o_proj(buf)
            h=h+prev.mlp(prev.post_attention_layernorm(h))
            logits=self.model.lm_head(m.norm(h)[:,-1:])
        return ids,pos,layers,end,logits,inputs

    @torch.inference_mode()
    def capture(self):
        if self.plans:
            raise RuntimeError('Already captured')
        stream=torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for n in (1,2):
                for _ in range(3):
                    self._plan(n,False)
                self.plans[n]=self._plan(n,True)
        torch.cuda.current_stream().wait_stream(stream)

    @torch.inference_mode()
    def __call__(self,input_ids,past_key_values=None,use_cache=True,logits_to_keep=1):
        n=input_ids.size(1)
        if (past_key_values is None or n not in self.plans or input_ids.size(0)!=1
                or not use_cache or logits_to_keep!=1):
            return self.model(input_ids=input_ids,past_key_values=past_key_values,
                              use_cache=use_cache,logits_to_keep=logits_to_keep)
        ids,pos,layers,end,out,live=self.plans[n]
        start=past_key_values.get_seq_length()
        ids.copy_(input_ids)
        torch.arange(start,start+n,out=pos)
        mask=None if n==1 else (torch.arange(start+n,device=self.device)[None,:]<=pos[:,None])[None,None]
        sdpa=ALL_ATTENTION_FUNCTIONS['sdpa']
        for graph,a,q,k,v,buf in layers:
            graph.replay()
            key,value=past_key_values.update(k,v,a.layer_idx,{'cache_position':pos})
            z,_=sdpa(a,q,key,value,mask,dropout=0.,scaling=a.scaling)
            buf.copy_(z.reshape_as(buf))
        end.replay()
        return SimpleNamespace(logits=out.clone(),past_key_values=past_key_values)
