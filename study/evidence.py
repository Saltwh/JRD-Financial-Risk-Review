import itertools,json
from pathlib import Path
import numpy as np,pandas as pd
from .common import *
from route.rules import key,readable

def pattern(rule):
    return json.dumps(dict(input_dtype=rule['input_dtype'],
       conditions=[(int(f),lo is not None,hi is not None,cl) for f,lo,hi,cl in rule['conditions']]),sort_keys=True)

def _contributions(model,x):
    a,m=predict(model,x)
    return a,m*np.asarray(model['coefficients']),[key(r) for r in model['rules']],[pattern(r) for r in model['rules']]

def _channels(c,keys):
    out={}
    for j,k in enumerate(keys):
        if k not in out:out[k]=np.zeros((len(c),2))
        out[k][:,0]+=np.maximum(c[:,j],0);out[k][:,1]+=np.maximum(-c[:,j],0)
    return out

def overlap(ca,ka,cb,kb):
    a=_channels(ca,ka);b=_channels(cb,kb)
    denom=np.abs(ca).sum(1)+np.abs(cb).sum(1);num=np.zeros(len(ca))
    for k in a.keys()&b.keys():num+=np.minimum(a[k],b[k]).sum(1)
    return np.divide(2*num,denom,out=np.full(len(ca),np.nan),where=denom>0)

def top_signed(c,keys,k=5):
    out=[]
    for i in range(len(c)):
        order=np.argsort(-abs(c[i]),kind='stable')
        out.append({(keys[j],int(np.sign(c[i,j]))) for j in order[:k] if abs(c[i,j])>0})
    return out

def _stats(v):
    a=np.asarray(v,float);a=a[np.isfinite(a)]
    return dict(n_valid=len(a),mean=float(a.mean()) if len(a) else None,
        median=float(np.median(a)) if len(a) else None,p10=float(np.quantile(a,.1)) if len(a) else None)

def local_stability(models,x,p,y,features,out,method):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    if completed(out):return read(out/'SUMMARY.json')
    check(len(models)>=2,'Local stability requires at least two trained members')
    y=np.asarray(y,int);names=sorted(models);data={n:_contributions(models[n],x) for n in names}
    preds=np.vstack([data[n][0]['pred'] for n in names])
    pairrows=[];rowpairs=[];cancelrows=[]
    for first,second in itertools.combinations(names,2):
        aa,ca,ka,pa=data[first];bb,cb,kb,pb=data[second]
        exact=overlap(ca,ka,cb,kb);pat=overlap(ca,pa,cb,pb)
        ta=top_signed(ca,ka);tb=top_signed(cb,kb)
        jac=np.array([len(a&b)/len(a|b) if a|b else np.nan for a,b in zip(ta,tb)])
        agree=(aa['pred']==bb['pred']).astype(float)
        pairrows.append(dict(method=method,first=first,second=second,
            exact_contribution_overlap=_stats(exact)['mean'],pattern_signed_overlap=_stats(pat)['mean'],
            signed_top5_jaccard=_stats(jac)['mean'],class_agreement=float(agree.mean()),
            effective_rows_exact=int(np.isfinite(exact).sum())))
        for i in range(len(x)):
            rowpairs.append(dict(row_index=i,first=first,second=second,exact_overlap=exact[i],
                pattern_signed_overlap=pat[i],signed_top5_jaccard=jac[i],class_agreement=agree[i]))
    for name in names:
        a,c,keys,pats=data[name];channels=_channels(c,pats)
        absolute=np.abs(c).sum(1);net=np.zeros(len(c));family_absolute=np.zeros(len(c))
        for v in channels.values():net+=np.abs(v[:,0]-v[:,1]);family_absolute+=v.sum(1)
        cancellation=np.divide(absolute-net,absolute,out=np.full(len(c),np.nan),where=absolute>0)
        cancelrows.append(dict(member=name,**{'cancellation_'+k:v for k,v in _stats(cancellation).items()},
                              mean_absolute_contribution=float(absolute.mean()),mean_family_net_absolute=float(net.mean())))
    frame=pd.DataFrame(rowpairs)
    same=(preds==preds[0]).all(0);correct=(preds==y[None,:]).all(0)
    pd.DataFrame(dict(row_index=np.arange(len(x)),teacher_hard=y,member_unanimous=same,
           every_member_reproduces_teacher=correct,member_positive_votes=preds.sum(0))).to_csv(out/'RECORD_REPEATABILITY.csv',index=False)
    pd.DataFrame(pairrows).to_csv(out/'CONTRIBUTION_PAIRS.csv',index=False)
    frame.to_csv(out/'RECORD_CONTRIBUTION_PAIRS.csv',index=False)
    pd.DataFrame(cancelrows).to_csv(out/'PATTERN_CANCELLATION.csv',index=False)
    summary=dict(method=method,n_records=len(x),n_members=len(names),n_pairs=len(pairrows),
        teacher_positive_records=int(y.sum()),teacher_negative_records=int((y==0).sum()),
        class_unanimity=float(same.mean()),every_member_teacher_reproduction=float(correct.mean()),
        teacher_positive_all_member_reproduction=float(correct[y==1].mean()) if np.any(y==1) else None,
        teacher_negative_all_member_reproduction=float(correct[y==0].mean()) if np.any(y==0) else None,
        exact_overlap=_stats(frame.exact_overlap),pattern_signed_overlap=_stats(frame.pattern_signed_overlap),
        signed_top5_jaccard=_stats(frame.signed_top5_jaccard),
        experimental_unit='assessment record; paired members overlap and are not independent',
        model_training_size='inner Discovery subset of outer assessment train',
        no_assessment_learning=True,patterns_are_financial_equivalence=False)
    write(out/'SUMMARY.json',summary);finish(out);return summary

def exact_text(rule,features):
    parts=[]
    for f,lo,hi,cl in rule['conditions']:
        if lo is not None:parts.append(f'{features[f]} '+('>=' if cl=='left' else '>')+f' {float(lo):.17g}')
        if hi is not None:parts.append(f'{features[f]} '+('<' if cl=='left' else '<=')+f' {float(hi):.17g}')
    return ' AND '.join(parts)

def write_rule_cards(model,ids,x,dataset,out,cfg):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    dictionary={v['name']:v for v in dataset.get('feature_dictionary',[])}
    features=dataset['features'];rules=[]
    for i,(r,c) in enumerate(zip(model['rules'],model['coefficients'])):
        used=[features[f] for f,_,_,_ in r['conditions']]
        rules.append(dict(rule_id=i,condition=r,exact_input_condition=exact_text(r,features),
            raw_logit_coefficient=float(c),standardized_score_coefficient=float(c/model['scale']),
            coefficient_is_individual_fraud_probability=False,
            variables=[dict(feature=f,source_dictionary=dictionary.get(f,{}),economic_unit_verified=False,
                reporting_period_verified=False,expert_reviewed=False) for f in used],
            financial_assertion='待专业核实',proposed_audit_use='模型条件命中与贡献核验，进一步财务核查需专业判断'))
    order=ids.assign(_position=np.arange(len(ids))).sort_values('row_id',kind='stable').head(cfg['example_records'])._position.to_numpy()
    a,m=predict(model,x.iloc[order].to_numpy());values=m*np.asarray(model['coefficients'])
    examples=[]
    for i,pos in enumerate(order):
        ranking=[int(j) for j in np.argsort(-abs(values[i]),kind='stable') if m[i,j]]
        for k in cfg['top_k']:
            keep=ranking[:k];shown=float(values[i,keep].sum());residual=float(values[i].sum()-shown)
            rebuilt=float(model['intercept']+shown+residual)
            check(abs(rebuilt-a['raw_score'][i])<=1e-8,'Top-K plus residual changed full prediction')
            examples.append(dict(row_id=str(ids.row_id.iloc[pos]),K=k,full_matched_rules=int(m[i].sum()),
                displayed=[dict(rule_id=j,exact_condition=rules[j]['exact_input_condition'],raw_contribution=float(values[i,j])) for j in keep],
                intercept_raw=float(model['intercept']),displayed_contribution=shown,residual_contribution=residual,
                full_raw=float(a['raw_score'][i]),full_score=float(a['score'][i]),full_prediction=int(a['pred'][i]),
                display_is_complete_model=False,zero_hits_scope='仅截距，条件解释不适用' if not m[i].any() else None))
    write(out/'FULL_MODEL.json',model)
    write(out/'RULE_REVIEW_CARDS.json',dict(model_file='FULL_MODEL.json',model_sha256=sha(out/'FULL_MODEL.json'),
        center=model['center'],scale=model['scale'],threshold=model['threshold'],
        raw_threshold=model['center']+model['scale']*model['threshold'],rules=rules,
        scope_train_row_id_hash=model.get('scope_train_row_id_hash'),professional_validation_complete=False))
    write(out/'DEVELOPMENT_TOPK_EXAMPLES.json',examples)
    pd.DataFrame([dict(rule_id=r['rule_id'],condition=r['exact_input_condition'],
        raw_logit_coefficient=r['raw_logit_coefficient'],standardized_score_coefficient=r['standardized_score_coefficient'],
        input_dtype=r['condition']['input_dtype'],unit_status='输入尺度；经济单位未核实',expert_status='未审定') for r in rules]).to_csv(out/'READABLE_RULES.csv',index=False)
    (out/'HOW_TO_READ_CN.md').write_text(
        '# 候选规则如何读\n\n完整raw判断是截距加全部命中规则贡献，再标准化并按冻结阈值分类。'
        '标准化系数与本样本raw贡献分开；未命中贡献为0，负贡献不等于没有真实风险。'
        'Top-K只展示，并保留剩余贡献与完整判断。规则边界和float32/float64、开闭关系以FULL_MODEL.json为准。'
        '财务经济单位与审计认定未专业核实；零命中不代表正常。'
        '\n\n本卡尚未经过审计专家或真实人类任务验证。\n',encoding='utf-8')

