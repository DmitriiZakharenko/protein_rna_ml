import pandas as pd, re, json, os
from pathlib import Path
D=str(Path(__file__).resolve().parents[1]/'data/external/kd_audit')
d=pd.read_pickle(f'{D}/Database_corrected.pkl')
done=set(open(f'{D}/verification/done_pmids.txt').read().split())
c=d[d['PubMed ID'].astype(str).isin(done)].copy()
print('checked rows',len(c))
def s(x): return '' if pd.isna(x) else str(x).strip()
out=[]
for i,r in c.iterrows():
    p=str(r['PubMed ID']); n=r['Num']
    rna=s(r['RNA_sequence_chain1']).upper().replace(' ','')
    if rna and not re.fullmatch(r'[ACGUTN]+',rna): out.append((n,p,'rna_chars',rna[:30]))
    if rna:
        try:
            L=float(r['RNA length (chain_1)'])
            if abs(L-len(rna))>0: out.append((n,p,'rna_len',f'col {L:.0f} seq {len(rna)}'))
        except: pass
    else: out.append((n,p,'rna_empty',s(r['RNA'])[:30]))
    raw=s(r['Protein sequences raw']); mut=s(r['mutated_sequence']); crop=s(r['mutated_cropped_sequence'])
    if not s(r['Uniprot ID']): out.append((n,p,'no_uniprot',''))
    if raw and mut:
        try:
            if float(r['Protein length (full)'])!=len(mut): out.append((n,p,'full_len',f"col {r['Protein length (full)']} seq {len(mut)}"))
        except: pass
    if crop:
        try:
            if float(r['Protein length (cropped)'])!=len(crop): out.append((n,p,'crop_len',f"col {r['Protein length (cropped)']} seq {len(crop)}"))
        except: pass
        reg=s(r['region']); m=re.fullmatch(r'(\d+)\s*-\s*(\d+)',reg)
        if m:
            a,b=int(m[1]),int(m[2])
            if b-a+1!=len(crop): out.append((n,p,'region_vs_crop',f'{reg} len {len(crop)}'))
    # point mutations applied
    pm=s(r['protein_mutation'])
    if mut and pm and pm.lower() not in('wild','wt','wild type'):
        for m in re.finditer(r'\b([A-Z])(\d+)([A-Z])\b',pm):
            a,pos,b=m[1],int(m[2]),m[3]
            if pos<=len(mut) and mut[pos-1]!=b: out.append((n,p,'mut_not_applied',f'{pm} pos{pos}={mut[pos-1]}'));break
            if pos>len(mut): out.append((n,p,'mut_pos_beyond',pm));break
o=pd.DataFrame(out,columns=['Num','pmid','kind','detail'])
o.to_csv(''+D+'/consistency_flags.tsv',sep='\t',index=False)
print(o.kind.value_counts().to_string())
print('papers affected',o.pmid.nunique())
print(o.groupby('kind').pmid.nunique().to_string())
