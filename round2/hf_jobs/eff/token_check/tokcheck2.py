import json, collections, statistics
from transformers import AutoTokenizer
T=AutoTokenizer.from_pretrained('/workspace/halo-staging/round2/pivot/tok')
EOS=200006
def full(path,label,cap=4096):
    n=0; last=collections.Counter(); over=0; lens=[]; midEOS=0; atcap=0
    for l in open(path):
        r=json.loads(l)
        for c in r['completions']:
            ids=T(c,add_special_tokens=False)['input_ids']; n+=1; lens.append(len(ids)); last[ids[-1]]+=1
            if len(ids)>cap: over+=1
            if len(ids)==cap: atcap+=1
            midEOS+=sum(1 for i in ids[:-1] if i==EOS)
    ends=sum(1 for k,v in last.items() if k==EOS for _ in [0]) 
    print(label,'n',n,'last-token',last.most_common(3),'len>cap',over,'len==cap',atcap,'EOS inside body',midEOS,'mean len',round(statistics.mean(lens)),'median',statistics.median(lens),'max',max(lens))
full('/workspace/r2push/round2/pivot/grpo_a2/out/groups/a2_groups.jsonl','A2 (600-seed run, 106 mixed groups kept)')
full('/workspace/eff_work/main/rendered/eff_groups.jsonl','EFF main (all 8480 rows)')
