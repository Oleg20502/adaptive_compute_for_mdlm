"""Small reproducible heads, fixed checkpoints, legacy-only model selection."""
from copy import deepcopy
from pathlib import Path
import time

import numpy as np

from .deterministic_allocation import independent_stats
from .io import atomic_json, file_hash, fingerprint, read_json
from .router import models
from .router.data import atomic_npz
from .router.policy import calibrate, probabilities

GRIDS={'k128':[0,1,2],'k256':[0,1,2,3]}


def variants(settings):
    result=[]
    def add(head,loss,wd,hidden=0,dropout=0.):
        spec={'head':head,'loss':loss,'weight_decay':wd,'hidden_size':hidden,'dropout':dropout}
        spec['group']=f'{head}_{loss}_h{hidden}_p{dropout:g}_wd{wd:g}'
        result.append(spec)
    for decay in settings['linear_bce_decays']:add('linear','bce',decay)
    for loss in settings['other_losses']:add('linear',loss,settings['linear_other_decay'])
    for hidden in settings['mlp_hidden_sizes']:
        for dropout in settings['mlp_dropouts']:add('mlp','bce',settings['mlp_decay'],hidden,dropout)
    for loss in settings['other_losses']:
        add('mlp',loss,settings['mlp_decay'],max(settings['mlp_hidden_sizes']),max(settings['mlp_dropouts']))
    return result


def loss_weights(name,alpha):
    return {'bce_weight':float(name in {'bce','bce_gain'}),
            'alpha':float(alpha if name in {'bce_gain','gain'} else 0),
            'utility_mse_weight':float(name=='mse')}


def checkpoint(output,grid,group,seed,epoch):
    return Path(output)/'heads'/grid/group/f'seed_{seed}'/f'epoch_{epoch}'


def checked(folder,identity):
    desc=read_json(folder/'model.json')
    if desc['identity']!=identity:raise ValueError('MDLM head identity differs')
    for key,extension in [('weights','npz'),('predictions','npz'),('policies','json')]:
        if file_hash(folder/f'{key}.{extension}')!=desc[key+'_sha256']:
            raise ValueError('Corrupt MDLM head '+key)
    return desc


def diagnostics(pred,truth,absolute=True):
    pairs=np.triu_indices(truth.shape[1],1)
    differences=(pred[:,pairs[1]]-pred[:,pairs[0]])-(truth[:,pairs[1]]-truth[:,pairs[0]])
    result={'pair_mse':float(np.mean(differences**2)),
            'pair_mse_by_pair':np.mean(differences**2,axis=0).tolist()}
    if absolute:
        p=np.clip(pred.astype(float),1e-9,1-1e-9)
        result.update(bce=float(np.mean(-truth*np.log(p)-(1-truth)*np.log1p(-p))),
                      utility_mse=float(np.mean((pred-truth)**2)))
    return result


def train(cfg,data,output,identity):
    import torch
    torch.use_deterministic_algorithms(True)
    settings=cfg['mdlm_router'];r=cfg['router'];epochs=settings['checkpoints'];index=[]
    for grid,columns in GRIDS.items():
        for variant in variants(settings):
            for seed in r['seeds']:
                folders=[checkpoint(output,grid,variant['group'],seed,e) for e in epochs]
                complete=True
                for folder in folders:
                    if not (folder/'model.json').exists():complete=False
                    else:checked(folder,identity)
                if not complete:
                    local=deepcopy(r)
                    local.update(epochs=epochs[-1],patience=epochs[-1]+1,hidden_size=variant['hidden_size'],
                                 dropout=variant['dropout'],weight_decay=variant['weight_decay'])
                    spec={'kind':'neural','encoder':data['kind'],'head':variant['head'],'seed':seed,
                          **loss_weights(variant['loss'],settings['gain_alpha'])}
                    started=time.perf_counter()
                    def save(epoch,model,history):
                        if epoch not in epochs:return
                        folder=checkpoint(output,grid,variant['group'],seed,epoch)
                        weights={k:v.detach().cpu().numpy().copy() for k,v in model.state_dict().items()}
                        if (folder/'model.json').exists():
                            checked(folder,identity)
                            with np.load(folder/'weights.npz',allow_pickle=False) as old:
                                if any(not np.array_equal(weights[k],old[k]) for k in weights):
                                    raise RuntimeError('Restarted training did not reproduce saved checkpoint')
                            return
                        desc={**spec,**variant,'identity':identity,'epoch':epoch,'outputs':len(columns),
                            'K':data['costs'][columns].astype(int).tolist(),'columns':columns,
                            'network':{'hidden_size':variant['hidden_size'],'dropout':variant['dropout']},
                            'extra_dlm_nfe':data['overhead'],'feature_sha256':data['feature_sha256'],
                            'train_questions':len(data['targets']),'rollouts':1,
                            'parameter_count':sum(p.numel() for p in model.parameters()),
                            'history':list(history),'elapsed_seconds':time.perf_counter()-started,
                            'absolute_probability_calibrated':variant['loss']!='gain'}
                        predictions={name:models.predict(weights,desc,data['arrays'][name],r['device'])
                                     for name in ['train','legacy','calibration']}
                        policies=[calibrate(predictions['calibration'],data['costs'][columns],b,data['overhead'])
                                  for b in r['primary_budgets']]
                        if any(p is None for p in policies):raise ValueError('Infeasible MDLM training cap')
                        desc['train_diagnostics']=diagnostics(predictions['train'],data['targets'][:,columns],variant['loss']!='gain')
                        desc['legacy_diagnostics']=diagnostics(predictions['legacy'],data['legacy'][:,columns],variant['loss']!='gain')
                        atomic_npz(folder/'weights.npz',**weights)
                        atomic_npz(folder/'predictions.npz',**predictions)
                        atomic_json(folder/'policies.json',policies)
                        for key,ext in [('weights','npz'),('predictions','npz'),('policies','json')]:
                            desc[key+'_sha256']=file_hash(folder/f'{key}.{ext}')
                        atomic_json(folder/'model.json',desc)
                        print(f'MDLM router {grid} {variant["group"]} seed={seed} epoch={epoch}',flush=True)
                    # Fixed trajectory, no dev-best restoration or early stopping.
                    models.neural_fit(data['arrays']['train'],data['targets'][:,columns],1,
                        data['arrays']['legacy'],data['legacy'][:,columns],1,spec,local,checkpoint_callback=save)
                index.append({'grid':grid,'columns':columns,'variant':variant,'seed':seed})
    atomic_json(Path(output)/'model_index.json',index)
    return index


def members(output,grid,choice,seeds):
    result=[]
    for seed in seeds:
        folder=checkpoint(output,grid,choice['group'],seed,choice['epoch'])
        desc=read_json(folder/'model.json')
        for key,ext in [('weights','npz'),('predictions','npz'),('policies','json')]:
            if file_hash(folder/f'{key}.{ext}')!=desc[key+'_sha256']:raise ValueError('Corrupt selected MDLM head')
        with np.load(folder/'predictions.npz',allow_pickle=False) as f:p={k:f[k] for k in f.files}
        result.append({'seed':seed,'folder':folder,'description':desc,'scores':p,'policies':read_json(folder/'policies.json')})
    return result


def selection_score(member,data,columns):
    values=[]
    for policy in member['policies']:
        q=probabilities(policy,member['scores']['legacy'],data['costs'][columns])
        budget=float(np.mean(q@data['costs'][columns]))+data['overhead']
        _,_,mix=independent_stats(data['legacy'].mean(0),data['costs'],np.array([budget]))
        difference=np.sum(q*data['legacy'][:,columns],axis=1)-data['legacy']@mix[0,0]
        values.append(float(difference.mean()))
    return float(np.mean(values))


def select(cfg,data,output):
    settings=cfg['mdlm_router'];selected={};all_candidates={}
    def ranking(row):
        return (-row['legacy_gain_pp'],row['epoch'],row['parameter_count'],-row['weight_decay'],-row['dropout'],row['group'])
    for grid,columns in GRIDS.items():
        candidates=[]
        for variant in variants(settings):
            for epoch in settings['checkpoints']:
                row={**variant,'epoch':epoch}
                mm=members(output,grid,row,cfg['router']['seeds'])
                row.update(parameter_count=mm[0]['description']['parameter_count'],
                    legacy_gain_pp=100*float(np.mean([selection_score(m,data,columns) for m in mm])),
                    legacy_pair_mse=float(np.mean([m['description']['legacy_diagnostics']['pair_mse'] for m in mm])))
                candidates.append(row)
        choices={}
        for family in sorted({v['head']+'_'+v['loss'] for v in candidates}):
            choices[family]=min([v for v in candidates if v['head']+'_'+v['loss']==family],key=ranking)
        choices['linear']=min([v for v in candidates if v['head']=='linear'],key=ranking)
        choices['mlp']=min([v for v in candidates if v['head']=='mlp'],key=ranking)
        choices['selected']=min(candidates,key=ranking)
        choices['linear_control']=next(v for v in candidates if v['head']=='linear' and v['loss']=='bce'
            and v['weight_decay']==min(settings['linear_bce_decays']) and v['epoch']==settings['checkpoints'][-1])
        selected[grid]=choices;all_candidates[grid]=candidates
    result={'choices':selected,'candidates':all_candidates,
        'rule':'Mean legacy-only matched-compute gain over seeds and primary caps; earlier epoch/smaller head/stronger regularization break ties.',
        'baseline':'Common four-action independent selected only on legacy; actual total NFE includes frozen encoder.',
        'evaluation':'New cohort does not choose hyperparameters; all results remain development evidence.'}
    path=Path(output)/'selection.json'
    if path.exists():
        saved=read_json(path)
        for grid in GRIDS:
            for old,new in zip(saved['candidates'][grid],result['candidates'][grid]):
                if old['group']!=new['group'] or old['epoch']!=new['epoch'] or not np.isclose(old['legacy_gain_pp'],new['legacy_gain_pp'],atol=1e-12,rtol=0):
                    raise ValueError('Frozen MDLM router selection changed')
            for name,row in saved['choices'][grid].items():
                if (row['group'],row['epoch'])!=(selected[grid][name]['group'],selected[grid][name]['epoch']):
                    raise ValueError('Frozen MDLM router winner changed')
        return saved
    atomic_json(path,result)
    return result
