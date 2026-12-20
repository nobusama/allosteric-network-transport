"""Reproduce Faure et al. Nature 2022 PSD95-PDZ3 allostery labels and check ATD 2005 pathway residues.

Data: Data.zip from https://github.com/lehner-lab/doubledeepms (README "Required Data", Dropbox, ~575 MB).
Unzip so that <DATA_ROOT>/Data/mochi/PSD95-PDZ3/... and <DATA_ROOT>/Data/pdb/1be9*.pdb exist.
Usage: python3 faure2022_pdz3_reproduce.py <DATA_ROOT> [out.csv]

Definitions follow lehner-lab/doubledeepms R code:
  ddG = MoCHI coefficient * RT (RT = 0.001987*297); sd = std over 10 bootstraps
  binding interface: min side-chain heavy-atom (+Gly CA) distance to ligand < 5 A; core: RSASA < 0.25
  major allosteric site: inverse-variance weighted mean |ddG_b| >= that of interface mutations
  allosteric mutation: confident (sd < 1/3.92), non-interface, BH-adjusted p < 0.05 for |ddG_b| > threshold
Checked 2026-10-01: reproduces the 8 major sites exactly, 49 residues (paper 49), 153 mutations (paper 152).
"""
import sys, os
DATA_ROOT = sys.argv[1] if len(sys.argv) > 1 else '.'
OUT = sys.argv[2] if len(sys.argv) > 2 else 'pdz3_site_summary.csv'
os.chdir(DATA_ROOT)
import numpy as np, pandas as pd, re, math
from scipy.stats import norm
RT=0.001987*(273+24); OFF=310
base='Data/mochi/PSD95-PDZ3/mochi__fit_tmodel_3state_sparse_dimsum128/'
def load(p):
    d=pd.read_csv(p,sep='\t'); d=d[d.id!='WT']; return d.set_index('id')
main=load(base+'model_weights_0.txt')
boots=[load(base+f'bootstrap/boot_{i}/model_weights_0.txt') for i in range(1,11)]
df=pd.DataFrame({'b':main.binding_coefficient*RT,'f':main.folding_coefficient*RT})
df['b_sd']=np.std([b.binding_coefficient.reindex(df.index)*RT for b in boots],axis=0,ddof=1)
df['wt']=[re.match(r'([A-Z])(\d+)([A-Z])',i).group(1) for i in df.index]
df['pos']=[int(re.match(r'[A-Z](\d+)',i).group(1))+OFF for i in df.index]
df=df[df.b_sd>0]
# distances: side-chain heavy atoms (+Gly CA), both chains
bb={'N','C','O','CA'}
atoms=[]
for l in open('Data/pdb/1be9.pdb'):
    if not l.startswith('ATOM'): continue
    name=l[12:16].strip(); res=l[17:20]; ch=l[21]; rn=int(l[22:26]); el=l[76:78].strip() or name[0]
    if el=='H' or l[16] not in ' A': continue
    if name in bb and not (res=='GLY' and name=='CA'): continue
    atoms.append((ch,rn,np.array([float(l[30:38]),float(l[38:46]),float(l[46:54])])))
lig=np.array([a[2] for a in atoms if a[0]=='B'])
dist={}
for ch,rn,x in atoms:
    if ch=='A': dist[rn]=min(dist.get(rn,1e9),np.min(np.linalg.norm(lig-x,axis=1)))
sasa={}
for l in open('Data/pdb/1be9_RSASA.pdb'):
    if l.startswith('ATOM') and l[21]=='A': sasa[int(l[22:26])]=float(l[60:66])
df['dist']=df.pos.map(dist); df['rsasa']=df.pos.map(sasa)
df['cls']=np.where(df.dist<5,'binding_interface',np.where(df.rsasa<0.25,'core','surface'))
w=1/df.b_sd**2
bi=df.cls=='binding_interface'
thr_abs=(df.b.abs()[bi]*w[bi]).sum()/w[bi].sum()
thr_signed=(df.b[bi]*w[bi]).sum()/w[bi].sum()
g=df.assign(w=w,ab=df.b.abs()*w,sb=df.b*w).groupby('pos')
site=pd.DataFrame({'wt':g.wt.first(),'cls':g.cls.first(),'dist':g.dist.first(),
  'wmean_abs':g.ab.sum()/g.w.sum(),'wmean':g.sb.sum()/g.w.sum(),'n':g.size()})
# allosteric mutations (paper code): confident b (sd<1/(1.96*2)), outside interface, BH<0.05 for |b|>thr
conf=df.b_sd<1/(1.96*2)
z=(df.b.abs()-thr_abs)/df.b_sd; p=2*norm.sf(np.abs(z))
m=conf & ~bi
def multipletests(p,method=None):
    p=np.asarray(p); n=len(p); o=np.argsort(p); q=np.empty(n)
    q[o]=np.minimum.accumulate((p[o]*n/np.arange(1,n+1))[::-1])[::-1]
    return [q<0.05]
df['allo']=False
rej=multipletests(p[m],method='fdr_bh')[0]
df.loc[m,'allo']=rej & ((df.b.abs()-thr_abs)[m]>0)
site['n_allo']=df.groupby('pos').allo.sum(); site['n_conf']=df[conf].groupby('pos').size()
print('thr_abs %.3f thr_signed %.3f'%(thr_abs,thr_signed))
print('major (abs):',[f'{r.wt}{p}' for p,r in site.iterrows() if r.wmean_abs>=thr_abs and r.cls!='binding_interface'])
print('major (signed):',[f'{r.wt}{p}' for p,r in site.iterrows() if r.wmean>=thr_signed and r.cls!='binding_interface'])
print('n allosteric muts',int(df.allo.sum()),'residues',int((site.n_allo>0).sum()))
site['rank_abs']=site.wmean_abs.rank(ascending=False).astype(int)
for p in [325,327,341,347,353,372]:
    r=site.loc[p]; print(f'{r.wt}{p}: cls={r.cls} dist={r.dist:.1f}A  wmean|ddGb|={r.wmean_abs:.2f} (rank {r.rank_abs}/{len(site)}) signed={r.wmean:.2f}  allo_muts={int(r.n_allo)}/{int(r.n_conf) if r.n_conf==r.n_conf else 0}')
site.to_csv(OUT)
