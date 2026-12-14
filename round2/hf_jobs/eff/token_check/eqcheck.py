import json, collections
S={}
for c in range(4):
    for l in open(f'/workspace/eff_work/main/samp/c{c}/samples.jsonl'):
        r=json.loads(l); S[(r['id'], int(r['j']))]=r
meta=open('/workspace/eff_work/main/groups/eff_groups_meta.jsonl'); ren=open('/workspace/eff_work/main/rendered/eff_groups.jsonl')
EOS='<|content_model_end_sampling|>'
n=same=ends=0; diff=[]; tok_diff=0; nt_diff=collections.Counter()
for ml, rl in zip(meta, ren):
    m=json.loads(ml); r=json.loads(rl)
    for comp, j in zip(r['completions'], m['j']):
        s=S[(m['id'], j)]; n+=1
        if comp.endswith(EOS): ends+=1
        if comp[:-len(EOS)]==s['text']: same+=1
        elif len(diff)<3: diff.append((m['id'], j, repr(comp[-150:-len(EOS)]), repr(s['text'][-150:])))
print('completions',n,'rendered ends with EOS',ends,'rendered minus EOS == sampled text exactly',same)
for d in diff: print(d)
