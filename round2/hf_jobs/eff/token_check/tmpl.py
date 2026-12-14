import json
from transformers import AutoTokenizer
T=AutoTokenizer.from_pretrained('/workspace/halo-staging/round2/pivot/tok')
raw=open('/workspace/eff_work/main/groups/eff_groups_raw.jsonl'); ren=open('/workspace/eff_work/main/rendered/eff_groups.jsonl')
r0=json.loads(next(raw)); d0=json.loads(next(ren))
print('raw keys', sorted(r0)); c=r0['completions'][0]; print('raw completion type', type(c).__name__, json.dumps(c)[:260], '...', json.dumps(c)[-200:])
print('raw prompt roles', [m['role'] for m in r0['prompt']])
kw={}
if r0.get('reasoning_effort') is not None: kw['reasoning_effort']=r0['reasoning_effort']
print('raw extra keys', {k:str(r0[k])[:60] for k in r0 if k not in ('prompt','completions','rewards')})
def render(msgs, **k): return T.apply_chat_template(msgs, tokenize=False, **k)
try:
    p=render(r0['prompt'], add_generation_prompt=False, **kw); f=render(r0['prompt']+c if isinstance(c,list) else r0['prompt']+[c], add_generation_prompt=False, **kw)
    comp=f[len(p):]
    print('template-rendered completion tail', repr(comp[-110:]))
    print('equals stored rendered completion:', comp==d0['completions'][0], '| stored tail', repr(d0['completions'][0][-110:]))
    ids=T(comp,add_special_tokens=False)['input_ids']; print('ids tail', ids[-3:], [T.convert_ids_to_tokens(i) for i in ids[-3:]])
except Exception as e: print('template err', type(e).__name__, str(e)[:300])
