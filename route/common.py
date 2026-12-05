from pathlib import Path
import json,hashlib,datetime,os,platform,sys
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 temp=p.with_name(p.name+'.tmp');temp.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');os.replace(temp,p)
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
 return h.hexdigest()
def check(test,message):
 if not test:raise ValueError(message)
def log(run,message):
 s=datetime.datetime.now().isoformat(timespec='seconds')+' '+message
 print(s,flush=True);run.mkdir(parents=True,exist_ok=True)
 with open(run/'run.log','a',encoding='utf-8') as f:f.write(s+'\n')
def inventory(folder):
 return {p.relative_to(folder).as_posix():sha(p) for p in folder.rglob('*') if p.is_file() and p.name not in ['COMPLETE.json'] and not p.name.endswith('.tmp')}
def finish(folder,**meta):write(folder/'COMPLETE.json',{'files':inventory(folder),**meta})
def completed(folder):
 p=folder/'COMPLETE.json'
 if not p.exists():return False
 verify(folder,read(p)['files']);return True
def verify(folder,files):
 for rel,digest in files.items():check((folder/rel).exists() and sha(folder/rel)==digest,'Cache hash mismatch: '+str(folder/rel))
def verify_inputs(dataset=None):
 manifest=read(ROOT/'INPUT_MANIFEST.json')
 files={p:r['sha256'] for p,r in manifest.items() if dataset is None or p.startswith('inputs/'+dataset+'/') or p.startswith('references/'+dataset+'/')}
 verify(ROOT,files);return len(files)
def config_candidates(cfg):
 from .candidates import configs
 return configs(cfg)
def run_identity(dataset,mode):
 import numpy,pandas,scipy,sklearn,xgboost
 versions={x.__name__:x.__version__ for x in [numpy,pandas,scipy,sklearn,xgboost]}
 code={p.relative_to(ROOT).as_posix():sha(p) for p in (ROOT/'route').glob('*.py')}
 code['run.py']=sha(ROOT/'run.py')
 ident={'dataset':dataset,'mode':mode,'config':read(ROOT/'configs/experiment.json'),'data_config':read(ROOT/'configs'/f'{dataset}.json'),'input_manifest':sha(ROOT/'INPUT_MANIFEST.json'),'protocol':sha(ROOT/'EXPERIMENT_PROTOCOL_CN.md'),'code':code,'versions':versions,'python':platform.python_version()}
 fingerprint=hashlib.sha256(json.dumps(ident,sort_keys=True,ensure_ascii=False).encode()).hexdigest()[:16]
 return fingerprint,ident



