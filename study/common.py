from pathlib import Path
import datetime, hashlib, json, os, platform
import numpy as np
from route.common import ROOT, read, sha, check, log, inventory, completed, finish, verify

FIELDS = ['raw_score','score','pred','covered','active_count']

def clean(value):
    if isinstance(value, dict): return {str(k):clean(v) for k,v in value.items()}
    if isinstance(value, (list,tuple)): return [clean(v) for v in value]
    if isinstance(value, np.ndarray): return clean(value.tolist())
    if isinstance(value, np.generic): return clean(value.item())
    if isinstance(value,float) and not np.isfinite(value): return None
    if isinstance(value,Path): return str(value)
    return value

def write(path,value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(clean(value),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    os.replace(tmp,path)

def row_hash(ids):
    return hashlib.sha256(json.dumps([str(v) for v in ids],ensure_ascii=False,separators=(',',':')).encode()).hexdigest()

def guard_training_scope(out, teacher, x, p, y, cut, cfg, plans=None, configurations=None):
    """Reject reuse under a different training scope, code, or protocol."""
    booster=teacher.get_booster() if hasattr(teacher,'get_booster') else teacher
    obj=dict(row_ids=row_hash(x.attrs.get('row_ids',x.index)),
        x_sha256=hashlib.sha256(np.ascontiguousarray(x.to_numpy(dtype=float)).tobytes()).hexdigest(),
        p_sha256=hashlib.sha256(np.ascontiguousarray(p,dtype=float).tobytes()).hexdigest(),
        y_sha256=hashlib.sha256(np.ascontiguousarray(y,dtype=np.uint8).tobytes()).hexdigest(),
        teacher_sha256=hashlib.sha256(bytes(booster.save_raw(raw_format='ubj'))).hexdigest(),
        teacher_cut=float(cut),features=list(x.columns),config=cfg,plans=plans,configurations=configurations,
        protocol_sha256=sha(ROOT/'EXPERIMENT_PROTOCOL_CN.md'),
        code={f.relative_to(ROOT).as_posix():sha(f) for base in ['study','route'] for f in (ROOT/base).glob('*.py')})
    path=Path(out)/'TRAINING_IDENTITY.json'
    if path.exists():check(read(path)==clean(obj),'Training scope cache identity changed: '+str(out))
    else:write(path,obj)
    return obj

def predict(model,x):
    if model.get('accumulation') != 'rulefit_native':
        from route.models import predict as native
        return native(model,x)
    from route.rules import matches
    m=matches(x,model['rules']);raw=np.zeros(len(x),float)
    for j,c in enumerate(model['coefficients']): raw += m[:,j]*float(c)
    raw += float(model['intercept'])
    score=(raw-model['center'])/model['scale']
    return dict(raw_score=raw,score=score,pred=(score>=model['threshold']).astype(np.uint8),
                covered=m.any(1).astype(np.uint8),active_count=m.sum(1)),m

def save_model(model,path,features,x):
    from route.models import save_model as save
    save(model,path,features,x)
    a,_=predict(model,x);b,_=predict(read(Path(path)/'model.json'),x)
    check(np.array_equal(a['pred'],b['pred']) and np.allclose(a['raw_score'],b['raw_score'],atol=1e-10,rtol=0),
          'Native-aware export/reload mismatch')
    write(Path(path)/'EXPORT_CHECK.json',dict(class_equal=True,max_raw_difference=float(np.max(abs(a['raw_score']-b['raw_score']))),
          accumulation=model.get('accumulation','matrix'),full_precision_model='model.json'))

def identity(mode,datasets):
    import pandas,scipy,sklearn,xgboost,shap
    codes={}
    for folder in ['study','route','tools','vendor']:
        for p in (ROOT/folder).rglob('*.py'):
            codes[p.relative_to(ROOT).as_posix()]=sha(p)
    codes['run.py']=sha(ROOT/'run.py')
    codes['prepare_data.py']=sha(ROOT/'prepare_data.py')
    obj=dict(schema='audit_rule_reliability_1',mode=mode,datasets=datasets,
        data_configs={ds:read(ROOT/'configs'/f'{ds}.json') for ds in datasets},
        protocol=sha(ROOT/'EXPERIMENT_PROTOCOL_CN.md'),config=read(ROOT/'configs/experiment.json'),
        input_manifests={ds:sha(ROOT/'inputs'/ds/mode/'INPUT_MANIFEST.json') for ds in datasets},code=codes,
        versions={p.__name__:p.__version__ for p in [np,pandas,scipy,sklearn,xgboost,shap]},
        python=platform.python_version())
    fp=hashlib.sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False).encode()).hexdigest()[:16]
    return fp,obj

