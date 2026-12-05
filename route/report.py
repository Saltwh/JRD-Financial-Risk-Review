import numpy as np,pandas as pd
from .common import *
def name(method):
 old={'REFERENCE_CEGA_ADAPTED':'原CEGA适配评分','REFERENCE_RIDGE10':'原CEGA＋Ridge','REFERENCE_V7_CANONICAL':'原CEGA互补筛选规范','REFERENCE_V8_SELECTED':'原CEGA激活压缩','REFERENCE_CART':'原CART替代树','REFERENCE_RULEFIT_RULES':'原纯规则RuleFit','REFERENCE_DENSE_TREE':'原高保真密集树规则','BUDGET_SELECTED':'硬预算下的规则联合蒸馏'}
 if method in old:return old[method]
 m=method.replace('FIXED_','固定对照：').replace('JOINT_COST','成本联合前向').replace('JOINT_GAIN','无成本联合前向').replace('MARGINAL','单规则排序').replace('EN_PROJECT','EN预算投影').replace('EN_REFIT','EN预算投影后Ridge').replace('L2_COST','双变量成本前向').replace('_B10','（平均命中10／50规则）').replace('_B20','（平均命中20／100规则）')
 return m
def report(dataset,cfg,run,mode):
 out=run/'publication';out.mkdir(exist_ok=True)
 f=pd.read_csv(run/'evaluation/fidelity_complexity_mean_std.csv');f.insert(1,'algorithm',f.method.map(name));f.to_csv(out/'UNIFIED_COMPARISON.csv',index=False)
 cr=read(run/'evaluation/ENGINEERING_CRITERIA.json')['records']
 budget=read(run/'evaluation/ABSOLUTE_BUDGET_CHECKS.json')
 lines=['# 硬预算规则蒸馏回顾实验报告','',f"数据：{dataset['dataset_id']}；模式：{mode}；真实标签含义：{dataset.get('label_meaning','见数据配置')}。"]
 if mode=='smoke':lines+=['**仅工程测试。成员用缩小数据及完整来源池前缀，旧OOF参照切片也不与该工程划分等同，不能据此得出效果或优越性。**']
 lines+=['','Fidelity比较规则与冻结教师，真实标签效用另表。','',
 '|算法技术|有效窗口|Fidelity AUC|Fraud Fidelity F1|Fidelity Macro F1|平均命中|全局规则|','|---|---:|---:|---:|---:|---:|---:|']
 for _,r in f.iterrows():lines.append(f"|{r.algorithm}|{int(r.n_valid_windows)}|{r['fidelity_auc__mean']:.6f}|{r['fraud_fidelity_f1__mean']:.6f}|{r['fidelity_macro_f1__mean']:.6f}|{r['mean_active_rules__mean']:.2f}|{r['rule_count__mean']:.2f}|")
 lines+=['','## Development选择与失败状态']
 for fold in dataset['folds']:
  s=read(run/fold['id']/'development/SELECTION.json');lines.append(f"- {fold['id']}：{s['status']}；选定{s['aliases']['BUDGET_SELECTED']}。")
 lines+=['','## Evaluation联合工程目标']
 for reference in ['REFERENCE_RULEFIT_RULES','REFERENCE_V8_SELECTED']:
  b=[r for r in cr if r['reference']==reference]
  lines.append(f"- 相对{name(reference)}：{sum(r['passed'] for r in b)}/{len(b)}窗口通过。")
  for r in b:lines.append(f"  - {r['fold']}未通过项：{[k for k,v in r['checks'].items() if not v]}。")
 lines+=['','## 绝对预算保持']
 for b in budget:lines.append(f"- {b['fold']}：所选预算{b['budget']}，Evaluation预算通过={b['passed']}；实际平均命中{b['mean_active_rules']:.2f}，P90={b['p90_active_rules']:.0f}，max={b['max_active_rules']:.0f}，超过训练每行上限比例={b['per_record_limit_exceedance_fraction']:.2%}。")
 lines+=['','## 研究边界',
 'Discovery及完整Development硬预算不自动保证未来分布预算。BUDGET_SELECTED无合格保真方案时保留预算内最高AUC模型并标失败，不回退密集2000规则。',
 '经验相同命中列删冗是在Discovery成立的近似预处理，不是全输入空间逻辑等价。代表映射保存，未根据Validation选代表。',
 'OOF调参具有选择乐观性，旧RuleFit也已OOF选配置。所有Evaluation历史接触，本轮仅回顾比较；Bootstrap仅固定模型，不含再训练/选择不确定性。',
 '主要CI见statistics/paired_fidelity_ci.csv；强EN投影和同支持重拟合前沿是完整固定网格，不从Evaluation选赢家。',
 '全部规则在Fold*/development/models/BUDGET_SELECTED/rules.csv；规则卡TopK保留剩余贡献，不当作已完整解释；单位和专家审定未完成。',
 '旧实验及其1/9、0/9结论未被覆盖；本轮改变选择/预算协议，不能用于追溯改判。']
 (out/'REPORT_CN.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');finish(out,mode=mode)
def summarize_all(mode):
 root=ROOT/'summary'/mode;root.mkdir(parents=True,exist_ok=True);frames=[];audits=[];status=[];criteria=[]
 for ds in ['current_financial','taiwan_bankruptcy','figraph_financial']:
  p=ROOT/'runs'/ds/mode/'LATEST.json'
  if not p.exists():status.append({'dataset':ds,'state':'尚未完成'});continue
  run=ROOT/read(p)['run']
  if not (run/'COMPLETE.json').exists():status.append({'dataset':ds,'state':'尚未完成','run':str(run)});continue
  verify(run,read(run/'COMPLETE.json')['files'])
  f=pd.read_csv(run/'evaluation/fidelity_complexity_by_fold.csv');f.insert(0,'dataset',ds);f.insert(2,'algorithm',f.method.map(name));frames.append(f)
  a=pd.read_csv(run/'evaluation/audit_utility_by_fold.csv');a.insert(0,'dataset',ds);audits.append(a)
  criteria += [{'dataset':ds,**r} for r in read(run/'evaluation/ENGINEERING_CRITERIA.json')['records']]
  status.append({'dataset':ds,'state':'工程smoke完成' if mode=='smoke' else '正式流程完成','run':str(run)})
 if frames:
  f=pd.concat(frames,ignore_index=True);f.to_csv(root/'ALL_FIDELITY_BY_FOLD.csv',index=False)
  nums=list(f.select_dtypes(include=np.number));s=f.groupby(['dataset','method','algorithm'])[nums].agg(['mean','std']);s.columns=['__'.join(v) for v in s.columns]
  n=f.groupby(['dataset','method','algorithm']).fold.nunique().rename('n_valid_windows');s.join(n).reset_index().to_csv(root/'ALL_FIDELITY_MEAN_STD.csv',index=False)
  pd.concat(audits,ignore_index=True).to_csv(root/'ALL_TRUE_LABEL_UTILITY.csv',index=False)
 write(root/'STATUS.json',status);write(root/'ENGINEERING_CRITERIA.json',criteria)
 lines=['# 硬预算规则蒸馏三数据状态','',f'模式：{mode}。']
 for r in status:lines.append(f"- {r['dataset']}：{r['state']}；{r.get('run','暂无结果')}。")
 lines+=['','先看正式状态、逐窗口目标、绝对预算保持、Fidelity与规则复杂度；真实标签效用另表。不把smoke结果或部分窗口均值当正式证据。']
 (root/'REPORT_CN.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
 return root

