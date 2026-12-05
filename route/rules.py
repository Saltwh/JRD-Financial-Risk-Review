import json
import numpy as np,pandas as pd
from .common import *
def key(rule):return json.dumps(rule,sort_keys=True,separators=(',',':'))
def length(rule):return len(rule['conditions'])
def boundaries(rule):return sum(int(c[1] is not None)+int(c[2] is not None) for c in rule['conditions'])
def matches(x,rules):
 x=np.asarray(x);f32=None;out=np.empty((len(x),len(rules)),dtype=np.uint8)
 for j,r in enumerate(rules):
  if r['input_dtype']=='float32':
   if f32 is None:f32=x.astype(np.float32)
   a=f32
  else:a=x
  m=np.ones(len(a),bool)
  for f,lo,hi,closed in r['conditions']:
   if lo is not None:m &= a[:,f]>=lo if closed=='left' else a[:,f]>lo
   if hi is not None:m &= a[:,f]<hi if closed=='left' else a[:,f]<=hi
  out[:,j]=m
 return out
def tree_pool(booster,features,limit):
 names={f:i for i,f in enumerate(features)};rules={};paths=0
 def visit(node,bounds,treeid):
  nonlocal paths
  if bounds:
   c=[[f,lo,hi,'left'] for f,(lo,hi) in sorted(bounds.items())]
   if len(c)<=limit:
    r={'input_dtype':'float32','conditions':c};s=key(r)
    if s not in rules:rules[s]=r
    paths+=1
  if 'leaf' in node:return
  check(not isinstance(node['split_condition'],list),'Categorical XGBoost split unsupported')
  name=node['split'];f=names.get(name)
  if f is None and name.startswith('f') and name[1:].isdigit():f=int(name[1:])
  check(f is not None and 0<=f<len(features),'Unknown teacher feature '+name)
  threshold=float(node['split_condition']);children={a['nodeid']:a for a in node['children']}
  for target,isleft in [(node['yes'],True),(node['no'],False)]:
   b=dict(bounds);lo,hi=b.get(f,(None,None))
   if isleft:hi=threshold if hi is None else min(hi,threshold)
   else:lo=threshold if lo is None else max(lo,threshold)
   if lo is not None and hi is not None and lo>=hi:continue
   b[f]=(lo,hi);visit(children[target],b,treeid)
 for i,t in enumerate(booster.get_dump(dump_format='json')):visit(json.loads(t),{},i)
 return list(rules.values()),{'teacher_path_prefixes':paths,'unique_logical_candidates':len(rules)}
def cega_pool(folder,features):
 intervals=read(folder/'intervals.json');table=pd.read_csv(folder/'rules.csv',float_precision='round_trip');names={f:i for i,f in enumerate(features)};out={}
 for raw in table.conditions_json:
  c=[]
  for item in json.loads(raw):
   f,b=item.split('::bin=');v=intervals[f][int(b)];c.append([names[f],v['left'],v['right'],'right'])
  r={'input_dtype':'float64','conditions':sorted(c)};out[key(r)]=r
 return list(out.values()),{'original_source_rules':len(table),'unique_logical_candidates':len(out)}
def screen(x,target,rules,cfg,source):
 n=len(x);mincount=max(cfg['min_support_count'],int(np.ceil(cfg['min_support_fraction']*n)))
 values=[];yc=np.asarray(target)-np.mean(target);vy=float(yc@yc)
 # Bound memory during potentially large teacher candidate extraction.
 for start in range(0,len(rules),128):
  batch=rules[start:start+128];z=matches(x,batch)
  for j,r in enumerate(batch):
   count=int(z[:,j].sum())
   if count<mincount or count==n:continue
   corr=float((z[:,j]@yc)**2/(max(count*(1-count/n)*vy,1e-30)))
   values.append((corr,key(r),r,count))
 values.sort(key=lambda a:(-a[0],a[1]))
 keep=values[:cfg['max_pool']]
 check(len(keep)>0,'Empty '+source+' pool under frozen support; do not silently reduce threshold')
 records=[{'signature':s,'support':count/n,'support_count':count,'univariate_logit_r2':value,'variables':length(r),'boundaries':boundaries(r)} for value,s,r,count in values]
 return [r for _,_,r,_ in keep],{'raw_unique':len(rules),'support_eligible':len(values),'retained':len(keep),'cap_discarded':max(0,len(values)-len(keep)),'minimum_count':mincount},records
def readable(rule,features):
 parts=[]
 for f,lo,hi,closed in rule['conditions']:
  name=features[f]
  if lo is not None:parts.append(f'{name} {">=" if closed=="left" else ">"} {lo:.12g}')
  if hi is not None:parts.append(f'{name} {"<" if closed=="left" else "<="} {hi:.12g}')
 return ' AND '.join(parts)
def signatures(rules):
 exact=set(key(r) for r in rules)
 pattern=set(json.dumps([(f,lo is not None,hi is not None,cl) for f,lo,hi,cl in r['conditions']]) for r in rules)
 return exact,pattern

