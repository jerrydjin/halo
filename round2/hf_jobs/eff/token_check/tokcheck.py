import json, collections, sys
from transformers import AutoTokenizer
T=AutoTokenizer.from_pretrained('/workspace/halo-staging/round2/pivot/tok')
EOS=T.eos_token_id; EM=T.convert_tokens_to_ids('<|end_message|>')
def scan(path, label, limit=None):
    last=collections.Counter(); ends_eos=0; n=0; ex=None; maxlen=0; lens=[]
    for k,l in enumerate(open(path)):
        r=json.loads(l)
        for c in r['completions']:
            ids=T(c,add_special_tokens=False)['input_ids']; n+=1; maxlen=max(maxlen,len(ids)); lens.append(len(ids))
            last[ids[-1]]+=1
            if ids[-1]==EOS: ends_eos+=1
            if ex is None: ex=(c[-120:], ids[-4:], [T.convert_ids_to_tokens(i) for i in ids[-4:]])
        if limit and k>=limit: break
    print(label, 'completions', n, 'last-token ids', last.most_common(4), 'names', [(T.convert_ids_to_tokens(i),c) for i,c in last.most_common(3)], 'ends_with_EOS200006', ends_eos, 'max len', maxlen)
    print('  example tail', repr(ex[0]), ex[1], ex[2])
    return lens
print('EOS', EOS, T.convert_ids_to_tokens(EOS), 'END_MESSAGE', EM)
scan('/workspace/r2push/round2/pivot/grpo_a2/out/groups/a2_groups.jsonl','A2 rendered')
scan('/workspace/eff_work/main/rendered/eff_groups.jsonl','EFF rendered', limit=1500)
