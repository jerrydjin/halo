import json,sys
d=json.load(open(sys.argv[1]))
b=d['recordMap']['block']
def val(i):
    v=b.get(i)
    if not v: return None
    v=v.get('value',v)
    return v.get('value',v) if isinstance(v,dict) and 'value' in v and 'id' not in v else v
def rich(t):
    out=""
    for seg in t or []:
        s=seg[0]; ann=seg[1] if len(seg)>1 else []
        link=None; bold=False; code=False
        for a in ann:
            if a[0]=='a': link=a[1]
            if a[0]=='b': bold=True
            if a[0]=='c': code=True
        if code: s=f"`{s}`"
        if bold: s=f"**{s}**"
        if link: s=f"[{s}]({link})"
        out+=s
    return out
missing=[]
def walk(i,depth=0):
    v=val(i)
    if v is None: missing.append(i); return
    t=v.get('type'); p=v.get('properties',{})
    title=rich(p.get('title'))
    ind="  "*depth
    if t=='page' and i!=sys.argv[2]:
        print(f"{ind}- [subpage] {title}  (id {i})")
    elif t=='sub_header': print(f"\n## {title}\n")
    elif t=='sub_sub_header': print(f"\n### {title}\n")
    elif t=='header': print(f"\n# {title}\n")
    elif t=='text': print(f"{ind}{title}\n" if title else "")
    elif t=='bulleted_list': print(f"{ind}- {title}")
    elif t=='numbered_list': print(f"{ind}1. {title}")
    elif t=='divider': print("\n---\n")
    elif t=='code': print("```\n"+title+"\n```")
    elif t=='table':
        cols=v.get('format',{}).get('table_block_column_order',[])
        rows=v.get('content',[])
        for r in rows:
            rv=val(r)
            if rv is None: missing.append(r); continue
            rp=rv.get('properties',{})
            print("| "+" | ".join(rich(rp.get(c)).replace("\n"," ") for c in cols)+" |")
        print()
        return
    elif t=='table_row': pass
    else: print(f"{ind}[{t}] {title}")
    for c in v.get('content',[]):
        walk(c,depth+1 if t in('bulleted_list','numbered_list','toggle') else depth)
root=sys.argv[2]
rv=val(root)
print("# "+rich(rv.get('properties',{}).get('title'))+"\n")
for c in rv.get('content',[]): walk(c)
print("\n<!-- unloaded blocks:",missing,"-->")
