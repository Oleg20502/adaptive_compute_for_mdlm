"""Frozen-choice eval, paired question bootstrap and actual total-NFE matching."""
from pathlib import Path
import os
import tempfile
import numpy as np

from .allocation import optimize,minimum_compute
from .deterministic_allocation import independent_stats,oracle_stats
from .deterministic_analysis import atomic_npz
from .io import atomic_json,atomic_text,file_hash
from .stochastic_router_heads import folder,predict_checkpoint,checked
from .mdlm_router_heads import diagnostics
from .router.policy import calibrate,probabilities


def gain_diagnostics(pred,truth,variance):
    from scipy.stats import spearmanr
    result=[]
    pairs=[(0,1),(1,2),(0,2)]
    pairs += [(lo,hi) for lo in range(truth.shape[1]) for hi in range(lo+1,truth.shape[1]) if (lo,hi) not in pairs]
    for lo,hi in pairs:
        a=pred[:,hi]-pred[:,lo];b=truth[:,hi]-truth[:,lo]
        noise=float(np.mean(variance[:,lo]+variance[:,hi]))
        mse=float(np.mean((a-b)**2))
        result.append(dict(low_index=lo,high_index=hi,mse=mse,eval_noise_mse=noise,
            noise_corrected_mse=mse-noise,
            pearson=float(np.corrcoef(a,b)[0,1]) if np.ptp(a)>0 and np.ptp(b)>0 else None,
            spearman=float(spearmanr(a,b).statistic) if np.ptp(a)>0 and np.ptp(b)>0 else None,
            observed_gain_by_predicted_quintile=[float(b[ix].mean()) for ix in
                np.array_split(np.argsort(a,kind='stable'),min(5,len(a)))]))
    return result


def evaluate(s,data,output,identity,selection):
    output=Path(output)
    if not (output/'selection.json').exists():raise ValueError('Freeze selection before evaluation')
    caps=np.asarray(s['budgets'],float);primary=[list(caps).index(b) for b in s['primary_budgets']]
    greedy=s.get('protocol')=='greedy'
    costs=data['costs'];truth=data['test'];baseline_costs=data.get('baseline_costs',costs)
    baseline_truth=data.get('baseline_test',truth);ind_est=data.get('baseline_legacy',data['legacy']).mean(0)
    aliases={};selected={};predictions={};export={}
    for name,choice in selection['choices'].items():
        uid=choice['group']+f'_e{choice["epoch"]}';aliases[name]=uid
        if uid in selected:continue
        mm=[]
        for seed in choice['seeds']:
            path=folder(output,choice['group'],seed,choice['epoch'])
            pred=predict_checkpoint(path,np.concatenate([data['arrays']['legacy'],data['arrays']['new']]),s['device'],identity)
            with np.load(path/'predictions.npz',allow_pickle=False) as z:cal=z['calibration'].copy()
            policies=[calibrate(cal,costs,float(cap),1) for cap in caps]
            q=np.asarray([probabilities(p,pred,costs) for p in policies])
            predictions[f'{uid}_seed{seed}']=pred
            mm.append(dict(seed=seed,q=q,accuracy=np.sum(q*truth[None],2),cost=q@costs+1,pred=pred,policies=policies))
        selected[uid]=dict(choice=choice,members=mm)
        export[uid]=dict(choice=choice,extra_mdlm_nfe=1,members=[dict(seed=m['seed'],policies=m['policies'],
            checkpoint=str(folder(output,choice['group'],m['seed'],choice['epoch']).relative_to(output)),
            weights_sha256=checked(folder(output,choice['group'],m['seed'],choice['epoch']),identity)['weights_sha256']) for m in mm])
    atomic_npz(output/'selected_predictions.npz',ids=data['ids'],**predictions)
    atomic_json(output/'selected_routers.json',dict(aliases=aliases,routers=export,
        normalization_sha256=file_hash(output/'normalization.npz'),selection_sha256=file_hash(output/'selection.json'),
        seed_protocol='Average metrics across separately deployed seed routers; not a prediction ensemble or best-seed selection.'))
    report=dict(protocol='stochastic-confidence-router-T1',aliases=aliases,selection=selection['choices'],
        budgets=caps.tolist(),K=costs.tolist(),cohorts={},candidates=selection['candidates'],notes=[
        'Base MDLM frozen. Same checkpoint, question-only features, T1 decoder and K32/64/128.',
        'Train4096/S64; legacy512 est64 selects hyperparameters/epochs averaged over three fixed seeds.',
        'New1536 eval128 is read only after selection.json is frozen. This remains development evidence, not official test.',
        'Calibration512 uses predictions only, no gold; all router costs include one MDLM feature NFE.',
        'Independent fits fixed legacy est means and is rematched at each actual total NFE, including bootstrap draws.',
        'Oracle fits per-question dev est64 and is scored on independent eval128; finite-est approximation, no feature overhead.',
        'Calibration caps can drift on dev; observed mean NFE is reported and used for comparisons.',
        'Paired question bootstrap conditional on trained heads, seeds, selection and calibration; no seed/rollout pseudoreplication.',
        'Direct gains are signed; scores [0,d1,d1+d2], no sigmoid, monotonicity or consistency penalty.',
        'Feature standardization uses train only; no new generation or feature extraction.',
        'Inverse curves are descriptive. NFE savings/ratios are not measured latency speedups.'])
    if greedy:
        report['protocol']='greedy-confidence-expanded-router'
        report['notes']=[
            'Frozen MDLM greedy confidence decoder; exact binary train4096 outcomes, one output per question/K.',
            'Same standardized question features, 120 variants, three seeds and epochs as the broad stochastic sweep.',
            'Legacy512 selects hyperparameters; calibration512 uses predictions only; new1536 outcomes loaded after selection.',
            'Common four-action independent fits legacy binary means; comparisons rematch actual NFE including +1 feature NFE.',
            'Oracle is a retrospective binary perfect-information ceiling on the cohort, not a learned out-of-sample policy.',
            'Paired question bootstrap conditional on heads, seeds, selection/calibration; seeds are separately deployed, not ensembled.',
            'Greedy has no rollout-estimation noise; eval noise floor is zero. These remain development data; official test untouched.',
            'Inverse curves are descriptive; independent/oracle include fixed-K references. NFE ratios are not latency speedups.']
    raw={}
    for offset,(cohort,mask) in enumerate([('legacy',data['is_legacy']),('new',~data['is_legacy']),('combined',np.ones(len(truth),bool))]):
        n=int(mask.sum())
        if not n:continue
        t=truth[mask];est=data['est'][mask]
        path=output/f'bootstrap_{cohort}.npz'
        if path.exists():
            with np.load(path,allow_pickle=False) as z:
                np.testing.assert_array_equal(z['ids'],data['ids'][mask]);counts=z['counts'].copy()
            if counts.shape!=(s['bootstrap'],n) or not np.all(counts.sum(1)==n):raise ValueError('Bootstrap differs')
        else:
            counts=np.random.default_rng(s['bootstrap_seed']+offset).multinomial(n,np.full(n,1/n),size=s['bootstrap'])
            atomic_npz(path,counts=counts.astype(np.uint16),ids=data['ids'][mask])
        w=counts/n;baseline_t=baseline_truth[mask];boot_t=w@baseline_t;curves={};draws={};diags={}
        for uid,item in selected.items():
            mm=item['members'];ac=np.stack([m['accuracy'][:,mask] for m in mm]);co=np.stack([m['cost'][:,mask] for m in mm])
            seeds,b,_=ac.shape
            ba=(w@ac.reshape(seeds*b,n).T).reshape(s['bootstrap'],seeds,b)
            bc=(w@co.reshape(seeds*b,n).T).reshape(s['bootstrap'],seeds,b)
            _,_,mix=independent_stats(np.broadcast_to(ind_est,(s['bootstrap'],len(baseline_costs))),baseline_costs,bc.reshape(s['bootstrap'],seeds*b))
            base=np.sum(mix*boot_t[:,None],2).reshape(s['bootstrap'],seeds,b)
            boot=(ba-base).mean(1);draws[uid]=boot
            points=[];gain_vectors=[]
            for j,cap in enumerate(caps):
                gains=[];baselines=[]
                for k,m in enumerate(mm):
                    actual=float(co[k,j].mean())
                    _,_,mixture=independent_stats(ind_est,baseline_costs,np.array([actual]))
                    baseline=baseline_t@mixture[0,0];baselines.append(float(baseline.mean()))
                    gains.append(ac[k,j]-baseline)
                gain_vectors.append(np.mean(gains,axis=0))
                points.append(dict(budget_cap=float(cap),mean_nfe=float(co[:,j].mean()),accuracy=float(ac[:,j].mean()),
                    accuracy_ci=np.quantile(ba[:,:,j].mean(1),[.025,.975]).tolist(),
                    gain_pp=100*float(np.mean(gains)),gain_ci_pp=(100*np.quantile(boot[:,j],[.025,.975])).tolist(),
                    matched_independent_accuracy=float(np.mean(baselines)),
                    fractions=np.mean([m['q'][j,mask].mean(0) for m in mm],0).tolist(),
                    seed_mean_nfe=co[:,j].mean(1).tolist(),
                    mean_nfe_ci=np.quantile(bc[:,:,j].mean(1),[.025,.975]).tolist()))
            gv=np.asarray(gain_vectors)
            primary_draws=100*boot[:,primary].mean(1)
            curves[uid]=dict(frontier=points,mean_gain_pp=100*float(gv[primary].mean()),
                gain_ci_pp=np.quantile(primary_draws,[.025,.975]).tolist())
            raw[f'{cohort}_{uid}_gain']=gv;raw[f'{cohort}_{uid}_accuracy']=ac.mean(0);raw[f'{cohort}_{uid}_cost']=co.mean(0)
            v=item['choice']['variant'];absolute=v['head']!='ridge' and not v['loss'].startswith('direct_') and v['loss']!='gain'
            diags[uid]=[dict(seed=m['seed'],**diagnostics(m['pred'][mask],t,absolute),
                pairs=gain_diagnostics(m['pred'][mask],t,data['eval_variance'][mask])) for m in mm]
        fixed=[dict(K=int(k),mean_nfe=float(k),accuracy=float(baseline_t[:,j].mean()),
                    accuracy_ci=np.quantile(boot_t[:,j],[.025,.975]).tolist()) for j,k in enumerate(baseline_costs)]
        _,_,imix=independent_stats(ind_est,baseline_costs,caps)
        independent=[dict(mean_nfe=float(imix[0,j]@baseline_costs),accuracy=float(baseline_t.mean(0)@imix[0,j])) for j in range(len(caps))]
        oracle=[]
        for cap in caps:
            if greedy:
                oa,oc,_=oracle_stats(t,np.full(n,1/n),costs,np.array([cap]))
                oracle.append(dict(budget_cap=float(cap),mean_nfe=float(oc[0,0]),accuracy=float(oa[0,0])))
            else:
                q=optimize(est,costs,float(cap),'oracle')
                oracle.append(dict(budget_cap=float(cap),mean_nfe=float(np.mean(q@costs)),accuracy=float(np.mean(np.sum(q*t,1)))))
        best=aliases['selected'];reference=aliases['linear_utility'];contrasts=[]
        for label,uid in aliases.items():
            delta=100*(draws[uid][:,primary]-draws[reference][:,primary]).mean(1)
            contrasts.append(dict(name=label+'_vs_linear_utility',change_gain_pp=curves[uid]['mean_gain_pp']-curves[reference]['mean_gain_pp'],
                                  ci_pp=np.quantile(delta,[.025,.975]).tolist()))
        inverse=[]
        methods={'independent':independent+fixed,'oracle':oracle+fixed,
                 'router':curves[best]['frontier']}
        lower=max(min(p['accuracy'] for p in pts) for pts in methods.values())
        upper=min(max(p['accuracy'] for p in pts) for pts in methods.values())
        for target in np.linspace(lower,upper,101) if upper>=lower else []:
            values={name:minimum_compute(pts,float(target)) for name,pts in methods.items()}
            if any(v is None for v in values.values()):continue
            inverse.append(dict(accuracy=float(target),**{name+'_nfe':v for name,v in values.items()},
                router_savings=1-values['router']/values['independent'],oracle_savings=1-values['oracle']/values['independent']))
        report['cohorts'][cohort]=dict(questions=n,models=curves,diagnostics=diags,fixed=fixed,
            independent=independent,oracle=oracle,contrasts=contrasts,compute_for_accuracy=inverse)
        print(f'Frozen router evaluation: {cohort}, N={n}',flush=True)
    atomic_npz(output/'per_question.npz',ids=data['ids'],is_legacy=data['is_legacy'],**raw)
    atomic_json(output/'analysis.json',report)
    render(report,output)
    return report


def render(report,output):
    os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'adaptive-text-mpl'))
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    directory=output/'plots';directory.mkdir(exist_ok=True)
    aliases=report['aliases']
    for cohort,data in report['cohorts'].items():
        fig,axes=plt.subplots(1,3,figsize=(17,4.5))
        for name in ['independent','oracle']:
            pts=data[name];axes[0].plot([p['mean_nfe'] for p in pts],[100*p['accuracy'] for p in pts],label=name,ls='--')
        seen=set()
        for label,uid in aliases.items():
            if uid in seen:continue
            seen.add(uid);row=data['models'][uid];pts=row['frontier']
            axes[0].plot([p['mean_nfe'] for p in pts],[100*p['accuracy'] for p in pts],label=label)
            axes[1].plot([p['mean_nfe'] for p in pts],[p['gain_pp'] for p in pts],label=label)
        inv=data['compute_for_accuracy']
        for name in ['independent','oracle','router']:
            axes[2].plot([100*p['accuracy'] for p in inv],[p[name+'_nfe'] for p in inv],label=name)
        for ax in axes:ax.legend(fontsize=7);ax.grid(alpha=.2)
        axes[0].set(xlabel='Actual mean NFE incl. features',ylabel='Accuracy (%)')
        axes[1].set(xlabel='Actual mean NFE incl. features',ylabel='Matched-cost gain (pp)');axes[1].axhline(0,color='gray',ls=':')
        axes[2].set(xlabel='Accuracy (%)',ylabel='Mean NFE (descriptive inverse)')
        fig.suptitle(cohort);fig.tight_layout();fig.savefig(directory/f'{cohort}_frontier.png',dpi=170);plt.close(fig)
        winner=data['models'][aliases['selected']]['frontier']
        fig,axes=plt.subplots(1,2,figsize=(11,4))
        fractions=np.array([p['fractions'] for p in winner])
        axes[0].stackplot([p['mean_nfe'] for p in winner],fractions.T,labels=[f'K{int(k)}' for k in report.get('K',[32,64,128])])
        axes[0].set(xlabel='Actual mean NFE',ylabel='Fraction of questions');axes[0].legend()
        pairs=data['diagnostics'][aliases['selected']]
        for j,pair in enumerate(pairs[0]['pairs']):
            kk=report.get('K',[32,64,128]);label=f'{int(kk[pair["low_index"]])}→{int(kk[pair["high_index"]])}'
            bins=np.mean([m['pairs'][j]['observed_gain_by_predicted_quintile'] for m in pairs],0)
            axes[1].plot(np.arange(1,len(bins)+1),100*bins,'.-',label=label)
        axes[1].set(xlabel='Predicted gain quintile',ylabel='Observed eval gain (pp)');axes[1].legend();axes[1].grid(alpha=.2)
        fig.tight_layout();fig.savefig(directory/f'{cohort}_allocations_diagnostics.png',dpi=170);plt.close(fig)
    # Selection trajectories use legacy only, not final new eval.
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    candidates=report.get('candidates',[])
    for label,choice in report['selection'].items():
        if choice['variant']['head']=='ridge':continue
        rows=sorted([r for r in candidates if r['group']==choice['group']],key=lambda r:r['epoch'])
        if not rows:continue
        axes[0].plot([r['epoch'] for r in rows],[r['legacy_gain_pp'] for r in rows],'.-',label=label)
        axes[1].plot([r['epoch'] for r in rows],[r['legacy_pair_mse'] for r in rows],'.-',label=label)
    for ax in axes:ax.set_xscale('log');ax.set_xlabel('Epoch');ax.legend(fontsize=7);ax.grid(alpha=.2)
    axes[0].set_ylabel('Legacy matched-cost gain (pp)');axes[1].set_ylabel('Legacy pair MSE')
    fig.tight_layout();fig.savefig(directory/'selection_trajectories.png',dpi=170);plt.close(fig)
    lines=['# '+('Greedy MDLM expanded router sweep' if report['protocol'].startswith('greedy') else 'Stochastic MDLM T1 router sweep'),'',*report['notes'],'',
           '| Cohort | Router family | Mean gain pp | Conditional 95% CI pp |',
           '|---|---|---:|---|']
    for cohort,data in report['cohorts'].items():
        for label,uid in aliases.items():
            row=data['models'][uid];lines.append(f'| {cohort} | {label} | {row["mean_gain_pp"]:.3f} | {row["gain_ci_pp"]} |')
    atomic_text(output/'report.md','\n'.join(lines)+'\n')
