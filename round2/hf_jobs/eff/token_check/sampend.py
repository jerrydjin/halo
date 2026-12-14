import json, collections
from transformers import AutoTokenizer
T=AutoTokenizer.from_pretrained('/workspace/halo-staging/round2/pivot/tok')
def run(path,label,lim=6000):
    c=collections.Counter(); has_eos=0; n=0
    for l in open(path):
        r=json.loads(l)
        if str(r.get('finish_reason'))!='stop': c[('finish='+str(r.get('finish_reason')),'-')]+=1; n+=1; continue
        ids=T(r['text'],add_special_tokens=False)['input_ids']; n+=1
        c[('stop', ids[-1])]+=1; has_eos+=int(200006 in ids)
        if n>=lim: break
    print(label,'n',n,dict(c),'with 200006 anywhere in sampled text',has_eos)
run('/workspace/eff_work/main/samp/c0/samples.jsonl','EFF sampler (c0, first 6000 rollouts)')
run('/workspace/r2push/round2/pivot/grpo_a2/out/samples_all.jsonl','A2 sampler (samples_all)')
