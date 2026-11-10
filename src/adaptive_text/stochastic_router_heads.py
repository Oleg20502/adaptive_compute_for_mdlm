"""Fixed neural trajectories and signed ridge controls for stochastic MDLM."""
from pathlib import Path
import time
import numpy as np

from .io import atomic_json, file_hash, read_json
from .deterministic_analysis import atomic_npz
from .mdlm_router_heads import diagnostics
from .router.models import make_head, gain_loss
from .router.direct_gain import ridge_path, relative_scores


def variants(s):
    result=[]
    def add(head,loss,decay,hidden=0,dropout=0.,alpha=0.):
        item=dict(head=head,loss=loss,weight_decay=decay,hidden_size=hidden,dropout=dropout,alpha=alpha)
        item['group']=f'{head}_{loss}_a{alpha:g}_h{hidden}_p{dropout:g}_wd{decay:g}'
        result.append(item)
    for decay in s['linear_decays']:
        for loss in ['bce','mse','gain','direct_adjacent','direct_all_pairs']:
            add('linear',loss,decay)
        for alpha in [.25,1.,4.]:add('linear','bce_gain',decay,alpha=alpha)
    for hidden in s['mlp_hidden']:
        for dropout in s['mlp_dropout']:
            for decay in s['mlp_decays']:
                for loss in ['bce','mse','bce_gain']:
                    add('mlp',loss,decay,hidden,dropout,alpha=float(loss=='bce_gain'))
    for hidden in [h for h in s['mlp_hidden'] if h in [16,32]]:
        for dropout in sorted({min(s['mlp_dropout']),max(s['mlp_dropout'])}):
            for decay in s['mlp_decays']:
                for loss in ['direct_adjacent','direct_all_pairs']:
                    add('mlp',loss,decay,hidden,dropout)
    return result


def is_direct(v):return v['loss'].startswith('direct_')


def scores(logits,v):
    import torch
    if is_direct(v):
        return torch.cat([torch.zeros_like(logits[:,:1]),logits.cumsum(1)],dim=1)
    return torch.sigmoid(logits)


def objective(logits,y,v):
    import torch
    from torch.nn import functional as F
    if is_direct(v):
        error=logits-torch.diff(y,dim=1)
        if v['loss']=='direct_all_pairs':error=torch.cat([error,error.sum(1,keepdim=True)],1)
        return (error**2).mean()
    if v['loss']=='mse':return ((torch.sigmoid(logits)-y)**2).mean()
    if v['loss']=='gain':return gain_loss(torch.sigmoid(logits),y)
    return F.binary_cross_entropy_with_logits(logits,y)+v['alpha']*gain_loss(torch.sigmoid(logits),y)


def folder(output,group,seed,epoch):
    return Path(output)/'heads'/group/f'seed_{seed}'/f'epoch_{epoch}'


def checked(path,identity):
    desc=read_json(path/'model.json')
    if desc['identity']!=identity:raise ValueError('Head identity differs: '+str(path))
    for name in ['weights','predictions']:
        if file_hash(path/f'{name}.npz')!=desc[name+'_sha256']:
            raise ValueError('Corrupt router artifact: '+str(path))
    return desc


def fit_one(s,data,output,identity,v,seed):
    import torch
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    if s['device']=='cuda':torch.cuda.manual_seed_all(seed)
    epochs=s['checkpoints']
    paths=[folder(output,v['group'],seed,e) for e in epochs]
    if all((p/'model.json').exists() for p in paths):
        for p in paths:checked(p,identity)
        return
    x={k:torch.as_tensor(a,device=s['device']) for k,a in data['arrays'].items() if k!='new'}
    y=torch.as_tensor(data['train'],dtype=torch.float32,device=s['device'])
    model=make_head(x['train'].shape[1],2 if is_direct(v) else 3,v['head'],v).to(s['device'])
    opt=torch.optim.AdamW(model.parameters(),lr=s['learning_rate'],weight_decay=v['weight_decay'])
    started=time.perf_counter();history=[]
    for epoch in range(1,max(epochs)+1):
        model.train();order=torch.randperm(len(y),device=s['device'])
        for at in range(0,len(y),s['batch_size']):
            ix=order[at:at+s['batch_size']]
            loss=objective(model(x['train'][ix]),y[ix],v)
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if epoch not in epochs:continue
        model.eval()
        with torch.inference_mode():
            pred={k:scores(model(a),v).cpu().numpy() for k,a in x.items()}
        absolute=not is_direct(v) and v['loss']!='gain'
        diag={k:diagnostics(pred[k],data[k],absolute) for k in ['train','legacy']}
        if any(not np.isfinite(value).all() for value in pred.values()):
            raise RuntimeError('Nonfinite router predictions')
        history.append(dict(epoch=epoch,**diag))
        path=folder(output,v['group'],seed,epoch)
        weights={k:a.detach().cpu().numpy().copy() for k,a in model.state_dict().items()}
        if (path/'model.json').exists():
            checked(path,identity)
            with np.load(path/'weights.npz',allow_pickle=False) as z:
                if set(z.files)!=set(weights) or any(not np.array_equal(z[k],a) for k,a in weights.items()):
                    raise RuntimeError('Restarted trajectory differs from saved checkpoint')
            continue
        atomic_npz(path/'weights.npz',**weights)
        atomic_npz(path/'predictions.npz',legacy=pred['legacy'],calibration=pred['calibration'])
        atomic_json(path/'model.json',dict(identity=identity,variant=v,seed=seed,epoch=epoch,
            parameter_count=sum(p.numel() for p in model.parameters()),
            seconds=time.perf_counter()-started,diagnostics=diag,history=list(history),
            weights_sha256=file_hash(path/'weights.npz'),predictions_sha256=file_hash(path/'predictions.npz')))
        print(f'{v["group"]} seed={seed} epoch={epoch}',flush=True)


def ridge_controls(s,data,output,identity):
    for result in ridge_path(data['arrays']['train'],np.diff(data['train'],axis=1),s['ridge_lambdas']):
        group=f'ridge_{result["family"]}_{result["ridge_lambda"]:g}'
        path=folder(output,group,0,0)
        if (path/'model.json').exists():checked(path,identity);continue
        pred={k:relative_scores(a@result['coef']+result['intercept']) for k,a in data['arrays'].items() if k!='new'}
        atomic_npz(path/'weights.npz',coef=result['coef'],intercept=result['intercept'])
        atomic_npz(path/'predictions.npz',legacy=pred['legacy'],calibration=pred['calibration'])
        atomic_json(path/'model.json',dict(identity=identity,variant=dict(head='ridge',loss=result['family'],
            group=group,weight_decay=result['ridge_lambda']),seed=0,epoch=0,
            parameter_count=int(result['coef'].size+result['intercept'].size),
            diagnostics={k:diagnostics(pred[k],data[k],False) for k in ['train','legacy']},
            weights_sha256=file_hash(path/'weights.npz'),predictions_sha256=file_hash(path/'predictions.npz')))


def predict_checkpoint(path,x,device,identity):
    desc=checked(path,identity);v=desc['variant']
    with np.load(path/'weights.npz',allow_pickle=False) as z:
        weights={k:z[k].copy() for k in z.files}
    if v['head']=='ridge':return relative_scores(x@weights['coef']+weights['intercept'])
    import torch
    # Prediction must not advance any training RNG stream.
    model=make_head(x.shape[1],2 if is_direct(v) else 3,v['head'],v)
    model.load_state_dict({k:torch.as_tensor(a) for k,a in weights.items()})
    model.to(device).eval()
    with torch.inference_mode():return scores(model(torch.as_tensor(x,device=device)),v).cpu().numpy()
