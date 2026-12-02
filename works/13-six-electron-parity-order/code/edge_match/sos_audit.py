"""Independent physical polynomial and Gram quotient audit; 45-digit intervals."""
from pathlib import Path
from itertools import combinations
from collections import defaultdict
import json
from mpmath import iv
iv.dps=45
q=iv.mpf
root=Path(__file__).resolve().parent.parent

def plus(dst,poly,c):
 for k,v in poly.items(): dst[k]+=c*v

def mul(a,b):
 out=defaultdict(lambda:q(0))
 for k,x in a.items():
  for l,y in b.items(): out[tuple(sorted(k+l))]+=x*y
 return out

def modes():
 arr=[]
 for v,n in [([1,1,1],iv.sqrt(6)),([1,-1,0],q(2)),([1,1,-2],iv.sqrt(12))]:
  arr.append([[s*v[i]*(i==j)/n for j in range(3)] for i in range(3) for s in (1,-1)])
 for i,j in combinations(range(3),2):
  arr.append([[s*((k==i and l==j) or (k==j and l==i))/q(2) for l in range(3)] for k in range(3) for s in (1,-1)])
 for soft in (True,False):
  for i in range(3):
   v=[-2 if j==i else 1 for j in range(3)]; n=iv.sqrt(12)
   if soft:
    j,k=[j for j in range(3) if j!=i];v[i],v[j],v[k]=0,1,-1;n=q(2)
   arr.append([[v[k]*(l==i)/n for l in range(3)] for k in range(3) for _ in range(2)])
 return arr

def dot(a,b): return sum((x*y for x,y in zip(a,b)),q(0))
def construct(trial):
 a=(iv.sqrt(2)+q(1)/4)**(q(1)/3); modeset=modes(); site=[[s*(i==j)*a for j in range(3)] for i in range(3) for s in (1,-1)]
 coeff=defaultdict(lambda:q(0));groups=[0,1,1,2,2,2,3,3,3,4,4,4]
 for i in range(12): coeff[(i,i)]+=q(1)/2
 for i,j in combinations(range(6),2):
  b=[site[i][k]-site[j][k] for k in range(3)]; b2=dot(b,b); w=1/iv.sqrt(b2)
  d=[[mode[i][k]-mode[j][k] for k in range(3)] for mode in modeset]
  p={(k,):2*dot(b,d[k])/b2 for k in range(12)}
  t={(k,):v*q(trial[groups[k]]) for (k,),v in p.items()}
  pp={(k,l):dot(d[k],d[l])*(1 if k==l else 2)/b2 for k in range(12) for l in range(k,12)}
  t2=mul(t,t)
  for poly,weight in [(pp,-w/2),(mul(p,t),3*w/4),(t2,-3*w/8),(mul(t,pp),3*w/4),(mul(t2,p),-5*w/16),(mul(t2,pp),-5*w/16)]: plus(coeff,poly,weight)
 return coeff

def audit(name):
 saved=json.loads((root/'shell_gate'/('certificate_'+name+'.json')).read_text(encoding='utf-8'))
 R=q(saved['radius']); level=q(saved['level']); trial=saved.get('trial',['1']*5)
 poly=construct(trial);poly[()]-=level
 # Direct integer Gram product in original nonhomogeneous basis; z=1.
 basis=[(i,j) for i in range(12) for j in range(i,12)]+[(i,) for i in range(12)]
 L=saved['integer_factor_rows']; scale=q(2)**(2*saved['factor_denominator_power']);N=len(basis)
 for i in range(N):
  for j in range(i,N):
   gram=sum(a*b for a,b in zip(L[i],L[j])); poly[tuple(sorted(basis[i]+basis[j]))]-=q(gram*(1 if i==j else 2))/scale
 # On sphere multiply degree 0 by (sum x_i²/R²)^2, degree 2 by it once.
 reduced=defaultdict(lambda:q(0))
 for mon,c in poly.items():
  n=len(mon)
  if n==0:
   for i in range(12):
    for j in range(12): reduced[tuple(sorted((i,i,j,j)))]+=c/R**4
  elif n==2:
   for i in range(12): reduced[tuple(sorted(mon+(i,i)))]+=c/R**2
  else: reduced[mon]+=c
 err=q(0)
 for mon,c in reduced.items():err+=abs(c)*R**len(mon)
 print(name,'level',saved['level'],'error',err,'lower',level-err,'saved',saved['weighted_residual_upper'],flush=True)
 return {'radius':saved['radius'],'trial':trial,'level':saved['level'],'residual_interval':str(err),'lower_interval':str(level-err),'saved_residual_upper':saved['weighted_residual_upper'],'coefficient_count':len(reduced),'factor_denominator_power':saved['factor_denominator_power']}

out={}
for name in ('0p40','0p60','0p80','0p95'):
 out[name]=audit(name)
 (Path(__file__).parent/'sos_audit.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8')
