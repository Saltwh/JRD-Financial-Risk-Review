def configs(cfg):
 rows=[]
 def add(method,pool,budget,balance='uniform',alpha=10.,**kw):
  token=f"{pool}_{method}_{balance}_{budget}_a{alpha:g}"
  if 'fraction' in kw:token+=f"_en{kw['fraction']}"
  rows.append({'id':token,'method':method,'pool':pool,'budget':budget,'balance':balance,'alpha':alpha,**kw})
 for budget in cfg['budgets']:
  for balance in ['uniform','balanced']:
   for method in ['JOINT_GAIN','JOINT_COST','MARGINAL']:add(method,'TREE_L3',budget,balance,cfg['ridge_alpha'])
   add('JOINT_COST','TREE_L2',budget,balance,cfg['ridge_alpha'])
  for fraction in cfg['enet_alpha_fractions']:
   for method in ['EN_PROJECT','EN_REFIT']:add(method,'TREE_L3',budget,'uniform',cfg['ridge_alpha'],fraction=fraction)
 for alpha in cfg['extra_ridge_alphas']:
  for balance in ['uniform','balanced']:add('JOINT_COST','TREE_L3','B20',balance,alpha)
 return rows
def family(c):
 if c['pool']=='TREE_L2':return 'L2_COST_'+c['budget']
 return c['method']+'_'+c['budget']

