"""Discovery-only exact joint Ridge gains with hard explanation budgets."""
import numpy as np

def _binary(z):
    z=np.asarray(z,dtype=np.float64)
    if z.ndim!=2 or z.shape[0]==0 or not np.isfinite(z).all() or not ((z==0)|(z==1)).all():
        raise ValueError("z must be a nonempty finite binary 2D match matrix")
    return z

def prepare_stats(z,target,teacher_y,balance="uniform"):
    """Weighted centering; activation_cost is always raw unweighted support.
    Balanced weights use frozen teacher classes only, with mean one.
    Gram is not divided by n, preserving the current alpha=10 scale.
    """
    z=_binary(z); target=np.asarray(target,float).reshape(-1)
    teacher_y=np.asarray(teacher_y).reshape(-1); n,p=z.shape
    if len(target)!=n or len(teacher_y)!=n or not np.isfinite(target).all():
        raise ValueError("teacher target rows must match z and be finite")
    if not ((teacher_y==0)|(teacher_y==1)).all():
        raise ValueError("teacher_y must be frozen teacher binary predictions")
    if balance=="uniform": w=np.ones(n)
    elif balance=="balanced":
        counts=np.bincount(teacher_y.astype(int),minlength=2)
        if np.any(counts==0): raise ValueError("balanced weighting requires both teacher classes")
        w=n/(2.*counts[teacher_y.astype(int)]); w/=w.mean()
    else: raise ValueError("balance must be uniform or balanced")
    mu=(w@z)/w.sum()
    sd=np.sqrt(np.maximum((w@((z-mu)**2))/w.sum(),0))
    sd=np.where(sd>1e-12,sd,1.)
    q=np.asfortranarray((z-mu)/sd); mean=float(w@target/w.sum()); yc=target-mean
    gram=q.T@(w[:,None]*q); gram=(gram+gram.T)/2
    return dict(mu=mu,sd=sd,q=q,gram=gram,xty=q.T@(w*yc),target_mean=mean,
                weights=w,activation_cost=z.mean(0),target_ss=float(yc@(w*yc)),balance=balance)

def budget_greedy(stats,z,budget,max_rules,max_active,alpha,mode="gain",boundaries=None,min_relative_gain=1e-8,boundary_cost=.02):
    """Return (selected indices, audit trace), using only Discovery statistics.
    Every prefix obeys sum(raw support)<=budget, count<=max_rules, and
    maximum Discovery row hits<=max_active. Positive alpha is required.
    Selection gain is the PENALIZED objective decrease, not raw SSE decrease.
    cost mode divides gain by support + 0.02 * finite boundaries.
    Cached Schur rank-one updates cost O(p^2) per step and avoid p RHS solves.
    """
    z=_binary(z); n,p=z.shape
    if mode not in ("gain","cost"): raise ValueError("mode must be gain or cost")
    if not np.isfinite(budget) or budget<0: raise ValueError("invalid mean activation budget")
    if not np.isfinite(alpha) or alpha<=0: raise ValueError("positive alpha required")
    if int(max_rules)!=max_rules or max_rules<0 or int(max_active)!=max_active or max_active<0:
        raise ValueError("rule and row-activation limits must be nonnegative integers")
    g=np.asarray(stats["gram"],float); b=np.asarray(stats["xty"],float)
    support=np.asarray(stats["activation_cost"],float)
    if g.shape!=(p,p) or b.shape!=(p,) or support.shape!=(p,):
        raise ValueError("cached statistics have wrong shape")
    if not np.isfinite(g).all() or not np.isfinite(b).all():
        raise ValueError("nonfinite cached statistics")
    if not np.allclose(support,z.mean(0),rtol=0,atol=1e-12):
        raise ValueError("cached support does not match Discovery matrix")
    boundaries=np.ones(p) if boundaries is None else np.asarray(boundaries,float)
    if boundaries.shape!=(p,) or not np.isfinite(boundaries).all() or np.any(boundaries<0):
        raise ValueError("invalid finite-boundary costs")
    if not np.isfinite(min_relative_gain) or min_relative_gain<0: raise ValueError("invalid minimum relative gain")
    if not np.isfinite(boundary_cost) or boundary_cost<0: raise ValueError("invalid boundary cost")
    cost=np.maximum(support+boundary_cost*boundaries,1e-12)
    conditional=g.copy(); conditional.flat[::p+1]+=alpha; rhs=b.copy()
    selected=[]; trace=[]; chosen=np.zeros(p,bool); hits=np.zeros(n,np.int32)
    forbidden=z.any(0) if max_active==0 else np.zeros(p,bool)
    total=0.; inverse=np.empty((0,0)); coef=np.empty(0)
    target_ss=float(stats["target_ss"]); objective=target_ss; sse=target_ss
    gain_tol=min_relative_gain*max(1.,target_ss); budget_tol=1e-10
    for step in range(min(int(max_rules),p)):
        diag=np.diag(conditional).copy()
        ok=(~chosen)&(~forbidden)&(total+support<=budget+budget_tol)
        if np.any(diag[ok]<=0): raise FloatingPointError("nonpositive Ridge Schur diagonal")
        gains=np.zeros(p); gains[ok]=rhs[ok]**2/diag[ok]; ok&=gains>gain_tol
        if not np.any(ok): break
        criterion=gains.copy() if mode=="gain" else gains/cost
        criterion[~ok]=-np.inf; j=int(np.argmax(criterion))
        old_objective=objective; old_sse=sse
        s=float(diag[j]); u=float(rhs[j]); t=u/s
        if selected:
            v=inverse@g[np.asarray(selected),j]
            inv_new=np.empty((len(selected)+1,len(selected)+1))
            inv_new[:-1,:-1]=inverse+np.outer(v,v)/s
            inv_new[:-1,-1]=-v/s; inv_new[-1,:-1]=-v/s; inv_new[-1,-1]=1/s
            coef=np.append(coef-v*t,t); inverse=inv_new
        else: coef=np.array([t]); inverse=np.array([[1/s]])
        selected.append(j); chosen[j]=True
        objective=target_ss-float(b[np.asarray(selected)]@coef)
        sse=objective-alpha*float(coef@coef)
        gain=float(gains[j])
        if not np.isclose(old_objective-objective,gain,rtol=1e-7,atol=1e-9*max(1.,target_ss)):
            raise FloatingPointError("Schur gain differs from exact joint objective")
        cross=conditional[:,j].copy()
        conditional-=np.outer(cross,cross)/s; rhs-=cross*(u/s)
        total+=float(support[j])
        newly_blocked=(z[:,j]>0)&(hits==int(max_active)-1)
        hits+=z[:,j].astype(np.int32)
        if newly_blocked.any(): forbidden|=z[newly_blocked].any(0)
        max_hits=int(hits.max())
        if total>budget+budget_tol or max_hits>max_active:
            raise AssertionError("hard Discovery explanation budget violated")
        trace.append(dict(step=step+1,candidate_index=j,mode=mode,
             joint_ridge_objective_gain=gain,selection_criterion=float(criterion[j]),
             candidate_raw_support=float(support[j]),candidate_finite_boundaries=float(boundaries[j]),
             candidate_cost=float(cost[j]),schur_denominator=s,conditional_target_inner_product=u,
             regularized_objective_before=old_objective,regularized_objective_after=objective,
             weighted_sse_before=old_sse,weighted_sse_after=sse,weighted_sse_gain=old_sse-sse,
             selected_rule_count=len(selected),discovery_mean_active=total,
             discovery_max_active=max_hits,discovery_coverage=float((hits>0).mean()),
             discovery_total_boundaries=float(boundaries[selected].sum())))
    return selected,trace


def deduplicate(z,rules):
    """Remove constants and empirically duplicate Discovery match columns.
    This is a lossy, Discovery-only preprocessing choice, NOT logical equivalence.
    Identical Discovery columns can disagree on Validation/Evaluation. Neither
    teacher targets nor Validation values are consulted to choose representatives.
    Representatives minimize finite boundaries, distinct variables, then the
    complete input-dtype/condition signature; returned indices preserve pool order.
    """
    import json
    z=_binary(z); n,p=z.shape
    if len(rules)!=p: raise ValueError("rules must match the Discovery columns")
    metadata=[]; groups={}; constants={}
    for j,rule in enumerate(rules):
        if not isinstance(rule,dict) or "input_dtype" not in rule or "conditions" not in rule:
            raise ValueError("rule requires input_dtype and conditions")
        conditions=rule["conditions"]
        if any(len(c)!=4 for c in conditions): raise ValueError("each condition must have four fields")
        finite_boundaries=sum(int(c[1] is not None)+int(c[2] is not None) for c in conditions)
        variables=len(set(c[0] for c in conditions))
        ordered=sorted(conditions,key=lambda c:json.dumps(c,separators=(",",":")))
        signature=json.dumps({"input_dtype":rule["input_dtype"],"conditions":ordered},
                             sort_keys=True,separators=(",",":"),ensure_ascii=False)
        metadata.append((finite_boundaries,variables,signature))
        count=int(z[:,j].sum())
        if count in (0,n): constants[j]="constant_zero" if count==0 else "constant_one"
    packed=np.packbits(z.astype(np.uint8),axis=0,bitorder="little")
    for j in range(p):
        if j not in constants: groups.setdefault(packed[:,j].tobytes(),[]).append(j)
    representative={}
    group_size={}
    for members in groups.values():
        keep=min(members,key=lambda j:(*metadata[j],j))
        for j in members: representative[j]=keep; group_size[j]=len(members)
    keep_indices=sorted(set(representative.values()))
    mapping=[]
    for j in range(p):
        rep=representative.get(j); kept=rep==j
        reason=constants.get(j,"representative" if kept else "empirical_duplicate")
        bc,vc,signature=metadata[j]
        mapping.append(dict(original_index=j,representative_index=rep,retained=kept,
                            reason=reason,group_size=group_size.get(j,1),
                            finite_boundaries=bc,variables=vc,signature=signature))
    return keep_indices,mapping

