"""Repeat the parity suite with a common bounded prefill for both decoding paths."""
from unittest.mock import patch
import sys
from decoding import cached
from experiments import b8b_diagnose as diag

original=cached.ForwardProfiler.forward


def prefill(self,model,ids,cache=None,count=1,phase='decode'):
    if phase.endswith('prefill') and ids.size(1)>1024:
        assert cache is None and count==1
        for chunk in ids.split(1024,dim=1):
            result=original(self,model,chunk,cache,count,phase)
            cache=result.past_key_values
        assert cache.get_seq_length()==ids.size(1)
        return result
    return original(self,model,ids,cache,count,phase)


if __name__=='__main__':
    mode,backend=sys.argv[1:]
    save=diag.save
    def output(p,report):
        report['prefill_chunk']=1024
        save(p.with_name(p.stem+'-chunk.json'),report)
    with patch.object(diag,'save',output),patch.object(cached.ForwardProfiler,'forward',prefill):
        diag.run(mode,backend)
