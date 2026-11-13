"""Finite-est oracle evaluated on independent rollouts; no binary hindsight oracle."""
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from .allocation import optimize,evaluate,minimum_compute
from .analysis import utility_table
from .collection import exclusive
from .deterministic_allocation import independent_stats
from .io import atomic_json,atomic_text,file_hash,read_json
from .router.data import atomic_npz


def compare(est,test,costs,cap,weights,baseline=None):
    q=optimize(est,costs,cap,'oracle')
    point,per_question=evaluate(q,test,costs)
    actual=point['mean_nfe']
    be,bt,bc=(est,test,costs) if baseline is None else baseline
    _,_,mixture=independent_stats(be.mean(0),bc,np.array([actual]))
    p=np.broadcast_to(mixture[0,0],be.shape).copy()
    baseline,base_values=evaluate(p,bt,bc)
    delta=per_question-base_values
    boot_cost=weights@(q@costs)
    _,_,boot_mixture=independent_stats(np.broadcast_to(be.mean(0),(len(weights),len(bc))),bc,boot_cost[:,None])
    gain_draws=weights@per_question-np.sum(boot_mixture[:,0,:]*(weights@bt),axis=1)
    point.update(budget_cap=float(cap),selection_accuracy=float(np.mean(np.sum(q*est,axis=1))),
        accuracy_ci=np.quantile(weights@per_question,[.025,.975]).tolist(),
        accuracy_gain=float(delta.mean()),gain_ci=np.quantile(gain_draws,[.025,.975]).tolist(),
        independent=baseline,comparison_cap=actual)
    return point,q,p,gain_draws


def analyze(cfg,output,*,_locked=False,protocol="stochastic-confidence",primary_budgets=None,grid_name=None):
    primary_budgets = [48,64,80] if primary_budgets is None else list(primary_budgets)
    if not primary_budgets:
        raise ValueError("Oracle analysis needs primary budgets")
    output=Path(output)
    with nullcontext() if _locked else exclusive(output):
        manifest,pools,costs,statuses,flags=utility_table(output)
        expected_sampler = {'stochastic-confidence': 'confidence_categorical', 'duo-ancestral': 'ancestral'}[protocol]
        if (manifest['identity']['generation']['sampler']!=expected_sampler
                or costs.tolist()!=manifest['identity']['generation']['budgets']
                or min(manifest['rollouts'].values())<1):
            raise ValueError('Incomplete stochastic confidence table or actual NFE mismatch')
        if flags.get('prefix_changed',0) or (protocol=='stochastic-confidence' and flags.get('remaining_mask',0)):
            raise RuntimeError('Invalid prefix/confidence outputs')
        ids=np.asarray(manifest['example_ids']);n=len(ids)
        cohort_ids=manifest['identity']['data_manifest']['cohort_ids']
        legacy=np.isin(ids,cohort_ids['legacy'])
        atomic_npz(output/'utility_table.npz',ids=ids,costs=costs,is_legacy=legacy,
                   est=pools['est'],eval=pools['eval'])
        atomic_json(output/'utility_table.json',{'sha256':file_hash(output/'utility_table.npz'),
            'protocol':'stochastic','rollouts':manifest['rollouts'],'statuses':statuses,
            'experiment_id':manifest['experiment_id'],'cohort_ids':cohort_ids})
        report={'protocol':protocol,'backend':manifest['identity']['backend']['kind'],
            'experiment_id':manifest['experiment_id'],'questions':n,'K':costs.tolist(),
            'rollouts':manifest['rollouts'],'statuses':statuses,'flags':flags,'cohorts':{},
            'primary_budgets':primary_budgets,'generation':manifest['identity']['generation'],
            'uncertainty':'Paired question bootstrap conditional on est-selected oracle policies; independent mixtures rematched to each draw actual cost using frozen est means. Not a CI for true oracle headroom.',
            'oracle':'Finite-est approximation evaluated on independent eval, not a perfect-information ceiling.',
            'comparison':f'Common {len(costs)}-action independent is optimized on est under a cap equal to oracle actual mean NFE; its actual cost may be lower if the optimal independent has slack.',
            'inverse':'Descriptive eval envelope; NFE ratios are not measured latency speedups.',
            'analysis_sha256':file_hash(__file__),'analysis_config':cfg['allocation']}
        policies={};arrays={};bootstrap_gains={}
        for index,(name,mask) in enumerate([('legacy',legacy),('new',~legacy),('combined',np.ones(n,bool))]):
            count=int(mask.sum())
            if not count:continue
            rng=np.random.default_rng(cfg['allocation']['seed']+index)
            bootpath=output/f'bootstrap_{name}.npz'
            if bootpath.exists():
                with np.load(bootpath) as z:
                    np.testing.assert_array_equal(z['ids'],ids[mask]);counts=z['counts']
                if counts.shape!=(cfg['allocation']['bootstrap'],count) or not np.all(counts.sum(1)==count):
                    raise ValueError('Bootstrap artifact differs')
            else:
                counts=rng.multinomial(count,np.full(count,1/count),size=cfg['allocation']['bootstrap'])
                atomic_npz(bootpath,ids=ids[mask],counts=counts.astype(np.uint16))
            weights=counts/count;grids={}
            all_est=pools['est'][mask].mean(2);all_test=pools['eval'][mask].mean(2)
            action_grids=[(grid_name,np.arange(len(costs)))] if grid_name else [('k128',np.flatnonzero(costs<=128))]
            if not grid_name and np.any(costs>128):action_grids.append((f'k{int(costs.max())}',np.arange(len(costs))))
            for grid,cols in action_grids:
                if not len(cols):continue
                c=costs[cols];est=pools['est'][mask][:,cols].mean(2);test=pools['eval'][mask][:,cols].mean(2)
                caps=[b for b in cfg['allocation']['budgets'] if c.min()<=b<=c.max()]
                fixed=[{'K':int(k),'mean_nfe':float(k),'accuracy':float(test[:,j].mean()),
                        'selection_accuracy':float(est[:,j].mean()),
                        'accuracy_ci':np.quantile(weights@test[:,j],[.025,.975]).tolist()} for j,k in enumerate(c)]
                frontier=[];independent=[];sensitivity=[]
                for cap in caps:
                    point,q,p,draws=compare(est,test,c,cap,weights,(all_est,all_test,costs))
                    frontier.append(point)
                    _,_,mix=independent_stats(all_est.mean(0),costs,np.array([cap]))
                    ip=np.broadcast_to(mix[0,0],all_est.shape)
                    ind,ival=evaluate(ip,all_test,costs)
                    ind.update(budget_cap=cap,accuracy_ci=np.quantile(weights@ival,[.025,.975]).tolist())
                    independent.append(ind)
                    key=f'{name}_{grid}_B{cap:g}'
                    policies[key+'_oracle']=q;policies[key+'_matched_independent']=p
                    arrays[key+'_gain']=np.sum(q*test,axis=1)-np.sum(p*all_test,axis=1)
                    bootstrap_gains[key]=draws
                sizes=sorted(set([*cfg['allocation']['est_sizes'],pools['est'].shape[2]]))
                for s in sizes:
                    if s>pools['est'].shape[2]:continue
                    estimate=pools['est'][mask][:,cols,:s].mean(2)
                    for cap in [b for b in primary_budgets if b in caps]:
                        point,_,_,_=compare(estimate,test,c,cap,weights,
                            (pools['est'][mask][:,:,:s].mean(2),all_test,costs))
                        sensitivity.append({'est_samples':s,**point})
                marginal=[];half=pools['est'].shape[2]//2
                for j in range(len(c)-1):
                    item={'K_low':int(c[j]),'K_high':int(c[j+1]),
                          'est_mean_gain':float((est[:,j+1]-est[:,j]).mean()),
                          'eval_mean_gain':float((test[:,j+1]-test[:,j]).mean())}
                    if half and count>1:
                        a=pools['est'][mask][:,cols,:half].mean(2)
                        b=pools['est'][mask][:,cols,half:2*half].mean(2)
                        item['independent_half_gain_covariance']=float(np.cov(a[:,j+1]-a[:,j],b[:,j+1]-b[:,j],ddof=1)[0,1])
                    marginal.append(item)
                all_fixed=[{'mean_nfe':float(k),'accuracy':float(all_test[:,j].mean())} for j,k in enumerate(costs)]
                inverse=[];ifamily=independent+all_fixed;ofamily=frontier+fixed
                upper=min(max(p['accuracy'] for p in ifamily),max(p['accuracy'] for p in ofamily))
                for target in np.linspace(min(p['accuracy'] for p in fixed),upper,101):
                    ic=minimum_compute(ifamily,target);oc=minimum_compute(ofamily,target)
                    if ic is not None and oc is not None:
                        inverse.append({'accuracy':float(target),'independent_compute':ic,'oracle_compute':oc,
                                        'compute_savings':1-oc/ic,'nfe_ratio':ic/oc})
                primary=[p for p in frontier if p['budget_cap'] in primary_budgets]
                if not primary:raise ValueError('No primary budgets in analysis grid')
                vals=np.mean([arrays[f'{name}_{grid}_B{p["budget_cap"]:g}_gain'] for p in primary],axis=0)
                draws=np.mean([bootstrap_gains[f'{name}_{grid}_B{p["budget_cap"]:g}'] for p in primary],axis=0)
                grids[grid]={'K':c.tolist(),'fixed':fixed,'frontier':frontier,'independent':independent,
                    'sensitivity':sensitivity,'marginal_gains':marginal,'compute_for_accuracy':inverse,
                    'primary_gain_pp':100*float(vals.mean()),
                    'primary_gain_ci_pp':(100*np.quantile(draws,[.025,.975])).tolist()}
                print(f'Stochastic oracle analysis {name}/{grid}: N={count}',flush=True)
            report['cohorts'][name]={'questions':count,'grids':grids,'bootstrap_counts_sha256':file_hash(bootpath)}
        atomic_npz(output/'policies.npz',ids=ids,**policies)
        atomic_npz(output/'per_question.npz',ids=ids,**arrays)
        atomic_npz(output/'bootstrap_gains.npz',**bootstrap_gains)
        atomic_json(output/'analysis.json',report)
        render(report,output)
        return report


def render(report,output):
    import os,tempfile
    os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'adaptive-text-mpl'))
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    output=Path(output);lines=['# '+('DUO ancestral oracle' if report['protocol']=='duo-ancestral' else 'Stochastic confidence MDLM oracle'),'',report['oracle'],report['uncertainty'],
        report['comparison'],report['inverse'],'',f"Pools: {report['rollouts']}",
        f"Temperature: {report.get('generation',{}).get('temperature','not recorded')}",'',
        '| Cohort | Grid | Questions | Mean gain pp, caps '+str(report.get('primary_budgets',[48,64,80]))+' | 95% CI pp |',
        '|---|---|---:|---:|---|']
    for name,cohort in report['cohorts'].items():
        for grid,data in cohort['grids'].items():
            lines.append(f"| {name} | {grid} | {cohort['questions']} | {data['primary_gain_pp']:.3f} | {data['primary_gain_ci_pp']} |")
            folder=output/'plots'/name/grid;folder.mkdir(parents=True,exist_ok=True)
            def save(fig,name):
                fig.tight_layout();fig.savefig(folder/(name+'.png'),dpi=170);plt.close(fig)
            fig,ax=plt.subplots(figsize=(7,4.5))
            for label,points in [('Independent',data['independent']),('Finite-est oracle',data['frontier'])]:
                x=[p['mean_nfe'] for p in points]
                ax.plot(x,[100*p['accuracy'] for p in points],'.-',label=label)
                ax.fill_between(x,[100*p['accuracy_ci'][0] for p in points],[100*p['accuracy_ci'][1] for p in points],alpha=.15)
            ax.scatter([p['mean_nfe'] for p in data['fixed']],[100*p['accuracy'] for p in data['fixed']],marker='x',c='black',label='Fixed K')
            ax.set(xlabel='Actual mean NFE',ylabel='Eval accuracy (%)',title=f'{name}, N={cohort["questions"]}, {grid}');ax.legend();save(fig,'frontier')
            fig,ax=plt.subplots(figsize=(7,4.5));points=data['frontier'];x=[p['mean_nfe'] for p in points]
            ax.plot(x,[100*p['accuracy_gain'] for p in points])
            ax.fill_between(x,[100*p['gain_ci'][0] for p in points],[100*p['gain_ci'][1] for p in points],alpha=.2)
            ax.axhline(0,color='gray',lw=.7);ax.set(xlabel='Oracle actual mean NFE (independent cap matched)',ylabel='Eval gain (pp)');save(fig,'gain')
            fig,ax=plt.subplots(figsize=(7,4.5))
            for cap in report.get("primary_budgets",[48,64,80]):
                rows=[p for p in data['sensitivity'] if p['budget_cap']==cap]
                ax.plot([p['est_samples'] for p in rows],[100*p['accuracy_gain'] for p in rows],'.-',label=f'B={cap}')
            ax.set(xlabel='Est rollouts per question/K',ylabel='Eval gain (pp)');ax.legend();save(fig,'est_stability')
            fig,axes=plt.subplots(1,2,figsize=(10,4));inverse=data['compute_for_accuracy'];x=[100*p['accuracy'] for p in inverse]
            for field,label in [('independent_compute','Independent'),('oracle_compute','Finite-est oracle')]:axes[0].plot(x,[p[field] for p in inverse],label=label)
            axes[0].set(xlabel='Accuracy (%)',ylabel='Minimum mean NFE');axes[0].legend()
            axes[1].plot(x,[100*p['compute_savings'] for p in inverse]);axes[1].set(xlabel='Accuracy (%)',ylabel='NFE savings (%)')
            fig.suptitle('Descriptive inverse frontier; point estimates, no latency claim');save(fig,'compute_for_accuracy')
            fig,ax=plt.subplots(figsize=(7,4.5))
            for j,k in enumerate(data['K']):ax.plot([p['mean_nfe'] for p in points],[p['allocation'][j] for p in points],label=f'K={k:g}')
            ax.set(xlabel='Actual mean NFE',ylabel='Oracle allocation fraction');ax.legend();save(fig,'allocations')
    if report['backend']=='mock':lines+=['','**MOCK: no scientific inference.**']
    atomic_text(output/'report.md','\n'.join(lines)+'\n')
