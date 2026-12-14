import json,sys
d=json.load(open(sys.argv[1])); b=d['recordMap']['block']
def val(i):
    v=b.get(i)
    if v is None: return None
    v=v.get('value',v)
    if isinstance(v,dict) and 'value' in v and 'id' not in v: v=v['value']
    return v
root=sys.argv[2]
miss=[];n=0
def walk(i):
    global n
    v=val(i)
    if v is None or not v.get('type'): miss.append(i); return
    n+=1
    for c in v.get('content',[]) or []: walk(c)
walk(root)
print(sys.argv[1],"reachable blocks",n,"unloaded",len(miss),"cursor",d.get('cursor'))
