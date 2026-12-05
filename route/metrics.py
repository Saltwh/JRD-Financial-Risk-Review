import numpy as np
from .ranked_metrics import RankedMetricCache
def activation(a):
 return {'mean_active_rules':float(np.mean(a)),'median_active_rules':float(np.median(a)),'p90_active_rules':float(np.quantile(a,.9)),'zero_hit_rate':float(np.mean(a==0)),'max_active_rules':float(np.max(a))}
def fidelity(y,pred,teacher_p,target=None):
 # Dummy truth avoids loading outcomes during Development.
 cache=RankedMetricCache(pred['score'],np.zeros(len(y)),y,pred['pred'],pred['covered'])
 v=cache.compute();v['agreement']=float(np.mean(y==pred['pred']))
 result={k:v[k] for k in ['fidelity_auc','fraud_fidelity_f1','coverage','agreement']}
 result['fidelity_macro_f1']=v['macro_f1']
 result.update(activation(pred['active_count']))
 if target is not None:
  result['teacher_logit_rmse']=float(np.sqrt(np.mean((pred['raw_score']-target)**2)))
  result['teacher_logit_mae']=float(np.mean(abs(pred['raw_score']-target)))
 return result
def audit(truth,y,pred):
 values=RankedMetricCache(pred['score'],truth,y,pred['pred'],pred['covered']).compute()
 return {k:v for k,v in values.items() if k.startswith(('true_fraud','top'))}


