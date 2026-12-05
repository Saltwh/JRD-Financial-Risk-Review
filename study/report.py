from pathlib import Path
import numpy as np,pandas as pd
from .common import *

LABELS={'LOW_ACT':'JRD-C','WORST_SEED':'JRD-W','RULEFIT_REBUILT':'纯规则 RuleFit'}
def tabular(df):
    cols=['method','fidelity_auc','fraud_fidelity_f1','fidelity_macro_f1','coverage','mean_active_rules','rule_count']
    lines=['|方法|Fidelity AUC|教师正类Fidelity F1|Fidelity Macro F1|Coverage|平均命中|规则数|',
           '|---|---:|---:|---:|---:|---:|---:|']
    for _,r in df.iterrows():
        values=[LABELS.get(r['method'],r['method'])]
        for col in cols[1:]:
            val=r.get(col,np.nan);values.append('NA' if pd.isna(val) else f'{val:.6f}')
        lines.append('|'+ '|'.join(values)+'|')
    return lines

def report_run(run,dataset,cfg,mode):
    out=run/'publication';out.mkdir(exist_ok=True)
    evaluation=pd.read_csv(run/'evaluation/fidelity_complexity_by_fold.csv')
    avg=evaluation.groupby('method',as_index=False).mean(numeric_only=True)
    primary=avg[avg.method.isin(LABELS)]
    lines=['# 预算约束候选规则：消融与可靠性研究','',
      f'数据：{dataset["dataset_id"]}；模式：{mode}；真实标签身份：{dataset["label_meaning"]}。',
      '工程 smoke 仅检查程序。' if mode=='smoke' else dataset['design_description'],
      'Fidelity比较规则与同折冻结XGBoost；真实标签效用单表。',
      '','## 主要比较（评价折等权均值）','']+tabular(primary)
    lines+=['','## 预定工程目标与失败','']
    criteria=read(run/'evaluation/ENGINEERING_CRITERIA.json')['records']
    for r in criteria:
        failed=[k for k,v in r['checks'].items() if not v]
        lines.append(f'- {r["fold"]} / {LABELS.get(r["method"],r["method"])} vs {LABELS.get(r["reference"],r["reference"])}：通过={r["passed"]}；未通过项={failed}。')
    for fold in dataset['folds']:
        sel=read(run/fold['id']/'development/SELECTION.json')
        lines.append(f'- {fold["id"]} Development选择状态：{sel["status"]}；选定={sel["aliases"]}；空最终模型={sel["zero_final_models"]}。')
    nested=pd.concat([pd.read_csv(run/f['id']/'nested/metrics.csv') for f in dataset['folds']],ignore_index=True)
    nested.to_csv(out/'NESTED_ASSESSMENT_COMPARISON.csv',index=False)
    lines+=['','## 嵌套Development选择程序评价','',
       'Development 内以 Seed 173 固定评估划分。正式模式为三折，每个评估训练范围内部运行三 Seed × 三折，并重建候选、RuleFit 和阈值。',
       '该留出不参加规则学习或选择。固定教师和历史研究接触的不确定性不包含在本评价中。',
       '内层最差Seed用于选择，不等于已经验证最差外层Seed。较小Discovery成员的局部贡献敏感性与全量A主预测分开。',
       '逐窗口/评估折见NESTED_ASSESSMENT_COMPARISON.csv和Fold*/nested/assessment_fold_metrics.csv。']
    summaries=[]
    for p in run.glob('Fold*/nested/assessment*/evidence/*/SUMMARY.json'):
        item=read(p);summaries.append(dict(path=p.relative_to(run).as_posix(),**item))
    write(out/'LOCAL_CONTRIBUTION_STABILITY.json',summaries)
    lines+=['','## 来源、支持选择与赋权消融','',
       '全部固定消融见evaluation/fidelity_complexity_by_fold.csv；不按Evaluation选主方法或最佳预算。',
       'CEGA来源是当前训练重建的Hard4/TreeSHAP解释事务矿池，不冒称完全复现原按方向B25池。',
       '来源差异、支持选择差异和固定Ridge-cost支持下的Independent/OLS/Ridge差异分别比较；后者不是各自最优支持竞赛。',
       '选定支持与非零支持可能不同，范围身份与支持清单保存。',
       '','## 统计与候选审计规则','',
       '正式 Mean/SD 按三个评价折等权汇总。CI 使用固定模型的配对公司 Bootstrap，4 项 AUC 比较族附 Bonferroni 区间。区间反映评价样本的公司抽样变动。',
       '财务单位、公式期间及专家审定未完成；机器规则精度不可直接截断，Top-K附剩余贡献和完整判断。',
       '规则及候选卡：Fold*/development/models和rule_cards；规则正负贡献不是独立真实风险概率。',
       f'本数据正类为{dataset["label_meaning"]}。相对该真实标签的 ROC-AUC、AP 和 Top-K 见 evaluation/audit_utility_by_fold.csv。']
    (out/'REPORT_CN.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    finish(out,mode=mode)

def summarize_runs(root,mode,datasets):
    out=root/'summary'/mode;out.mkdir(parents=True,exist_ok=True)
    tables=[];nested=[];status=[]
    for ds in datasets:
        latest=root/'runs'/ds/mode/'LATEST.json'
        if not latest.exists():status.append(dict(dataset=ds,status='尚未运行'));continue
        run=root/read(latest)['run']
        if not completed(run):status.append(dict(dataset=ds,status='未完成',run=str(run)));continue
        status.append(dict(dataset=ds,status='smoke完成' if mode=='smoke' else 'full完成',run=str(run)))
        t=pd.read_csv(run/'evaluation/fidelity_complexity_by_fold.csv');t['dataset']=ds;tables.append(t)
        t=pd.read_csv(run/'publication/NESTED_ASSESSMENT_COMPARISON.csv');t['dataset']=ds;nested.append(t)
    if tables:pd.concat(tables,ignore_index=True).to_csv(out/'FIDELITY_BY_FOLD.csv',index=False)
    if nested:pd.concat(nested,ignore_index=True).to_csv(out/'NESTED_ASSESSMENT.csv',index=False)
    write(out/'STATUS.json',status)
    text=['# 新增财务数据 JRD 平行实验','',f'模式：{mode}。','']
    text += [f'- {r["dataset"]}：{r["status"]}。' for r in status]
    text += ['','本状态区分代码/测试存在与正式运行完成。详细结果见各run/publication/REPORT_CN.md。']
    (out/'REPORT_CN.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    return out/'REPORT_CN.md'

