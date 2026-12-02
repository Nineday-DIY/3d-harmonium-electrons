"""Reproduce the four S10 conditional-box endpoints with a simultaneous t bound."""
import argparse
import json
import numpy as np
from scipy.stats import t
from report import conditional_box
p=argparse.ArgumentParser(); p.add_argument('source'); p.add_argument('--output',required=True); a=p.parse_args()
d=np.load(a.source); data=d['values']; classes=d['classes']; n=data.shape[1]
box=conditional_box(data.mean(axis=1),classes,1)
leave=(data.sum(axis=1,keepdims=True)-data)/(n-1)
samples=np.array([conditional_box(leave[:,j],classes,1) for j in range(n)])
se=np.sqrt((n-1)/n*np.square(samples-samples.mean(axis=0)).sum(axis=0))
result={}
for confidence in (95,99):
 factor=t.ppf(1-(100-confidence)/400,n-1)
 result[str(confidence)]={'left_upper':(box[:,0,4,1]+factor*se[:,0,4,1]).tolist(),'right_lower':(box[:,1,4,0]-factor*se[:,1,4,0]).tolist(),'t':float(factor)}
print(json.dumps(result,indent=2)); open(a.output,'w',encoding='utf8').write(json.dumps(result,indent=2)+'\n')
