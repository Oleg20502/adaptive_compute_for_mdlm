"""Count-supervised utility models and reproducible learning-curve training."""
from pathlib import Path
import time
import hashlib

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from ..io import atomic_json, file_hash, fingerprint, read_json
from .data import atomic_npz
from .features import text_matrix, full_precision
from . import features as feature_module


def linear_fit(x,targets,regularization):
    """Convex soft-label logistic regression; sparse X remains sparse."""
    y=np.asarray(targets,float)
    if y.ndim==1:y=y[:,None]
    n,d=x.shape
    coefficients=[];intercepts=[]
    for j in range(y.shape[1]):
        def objective(v):
            z=np.asarray(x@v[:-1]).ravel()+v[-1]
            loss=np.mean(np.logaddexp(0,z)-y[:,j]*z)+regularization*np.dot(v[:-1],v[:-1])/2
            residual=(expit(z)-y[:,j])/n
            grad=np.r_[np.asarray(x.T@residual).ravel()+regularization*v[:-1],residual.sum()]
            return loss,grad
        initial=np.zeros(d+1)
        prior=np.clip(y[:,j].mean(),1e-5,1-1e-5)
        initial[-1]=np.log(prior/(1-prior))
        result=minimize(objective,initial,jac=True,method='L-BFGS-B',options={'maxiter':500,'ftol':1e-10})
        if not result.success and result.status!=1:
            raise RuntimeError('Logistic optimization failed: '+result.message)
        coefficients.append(result.x[:-1]);intercepts.append(result.x[-1])
    return {'coef':np.asarray(coefficients).T,'intercept':np.asarray(intercepts)}


def linear_predict(weights,x):
    return expit(np.asarray(x@weights['coef'])+weights['intercept'])


def make_head(d,m,head,r):
    import torch.nn as nn
    if head=='linear':return nn.Linear(d,m)
    return nn.Sequential(nn.LayerNorm(d),nn.Linear(d,r['hidden_size']),nn.GELU(),
                         nn.Dropout(r['dropout']),nn.Linear(r['hidden_size'],m))


def binomial_loss(logits,successes,trials):
    import torch
    import torch.nn.functional as F
    counts=torch.as_tensor(trials,dtype=logits.dtype,device=logits.device)
    return (F.binary_cross_entropy_with_logits(logits,successes/counts,reduction='none')*counts).sum()/counts.expand_as(logits).sum()


def gain_loss(probabilities,targets):
    import torch
    pairs=torch.triu_indices(probabilities.shape[1],probabilities.shape[1],offset=1,device=probabilities.device)
    if not pairs.shape[1]:return probabilities.sum()*0
    return ((probabilities[:,pairs[1]]-probabilities[:,pairs[0]]-
             targets[:,pairs[1]]+targets[:,pairs[0]])**2).mean()


def training_loss(logits,successes,trials,spec):
    """Default is the original BCE + alpha gain objective."""
    import torch
    bce_weight=spec.get('bce_weight',1.)
    mse_weight=spec.get('utility_mse_weight',0.)
    if bce_weight<0 or spec['alpha']<0 or mse_weight<0 or bce_weight+spec['alpha']+mse_weight==0:
        raise ValueError('Training loss requires nonnegative, nonzero weights')
    loss=(bce_weight*binomial_loss(logits,successes,trials)
          +spec['alpha']*gain_loss(torch.sigmoid(logits),successes/trials))
    if mse_weight:
        loss=loss+mse_weight*((torch.sigmoid(logits)-successes/trials)**2).mean()
    return loss


def neural_fit(x,counts,trials,dev_x,dev_counts,dev_trials,spec,r,checkpoint_callback=None):
    import torch
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.manual_seed(spec['seed'])
    if r['device']=='cuda':torch.cuda.manual_seed_all(spec['seed'])
    device=r['device']
    arrays=[torch.as_tensor(a,dtype=torch.float32,device=device) for a in [x,counts,dev_x,dev_counts]]
    a,y,dx,dy=arrays
    model=make_head(x.shape[1],counts.shape[1],spec['head'],r).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=r['learning_rate'],weight_decay=r['weight_decay'])
    best=float('inf');best_state=None;best_epoch=0;stale=0;history=[]
    for epoch in range(r['epochs']):
        model.train();total=0.
        order=torch.randperm(len(a),device=device)
        for at in range(0,len(a),r['batch_size']):
            ix=order[at:at+r['batch_size']]
            logits=model(a[ix])
            loss=training_loss(logits,y[ix],trials,spec)
            optimizer.zero_grad();loss.backward();optimizer.step()
            total+=float(loss.detach())*len(ix)
        model.eval()
        with torch.inference_mode():val=float(binomial_loss(model(dx),dy,dev_trials))
        history.append({'epoch':epoch+1,'train_loss':total/len(a),'dev_binomial_nll':val})
        if val<best-r['min_delta']:
            best=val;best_state={k:v.detach().cpu().numpy().copy() for k,v in model.state_dict().items()}
            best_epoch=epoch+1;stale=0
        else:stale+=1
        if checkpoint_callback is not None:
            # Diagnostic predictions may instantiate heads; preserve the training RNG.
            devices=[torch.cuda.current_device()] if r['device']=='cuda' else []
            with torch.random.fork_rng(devices=devices):
                checkpoint_callback(epoch+1,model,history)
        if stale>=r['patience']:break
    return best_state,{'best_epoch':best_epoch,'best_dev_nll':best,'history':history}


def predict(weights,description,x,device='cpu'):
    kind=description['kind']
    if kind=='difficulty':
        score=linear_predict({'coef':weights['first_coef'],'intercept':weights['first_intercept']},x).ravel()
        return linear_predict({'coef':weights['coef'],'intercept':weights['intercept']},np.c_[score,score**2])
    if kind in {'numeric','tfidf'}:return linear_predict(weights,x)
    import torch
    model=make_head(x.shape[1],description['outputs'],description['head'],description['network'])
    model.load_state_dict({k:torch.as_tensor(v.copy()) for k,v in weights.items()})
    model.to(device).eval()
    with torch.inference_mode(),full_precision():
        return torch.sigmoid(model(torch.as_tensor(x,dtype=torch.float32,device=device))).cpu().numpy()


def load_run(directory):
    directory=Path(directory)
    desc=read_json(directory/'model.json')
    if desc['weights_sha256']!=file_hash(directory/'weights.npz'):
        raise ValueError('Corrupt router checkpoint')
    with np.load(directory/'weights.npz',allow_pickle=False) as f:weights={k:f[k] for k in f.files}
    return desc,weights


def feature_arrays(cfg,output,kind,n,preprocessing=None):
    output=Path(output)
    if kind in {'numeric','tfidf'}:
        rows=read_json(output/'questions.json')
        train,preprocessing=text_matrix(kind,[x['question'] for x in rows['train'][:n]],preprocessing,cfg)
        dev,_=text_matrix(kind,[x['question'] for x in rows['dev']],preprocessing,cfg)
        cal,_=text_matrix(kind,[x['question'] for x in rows['calibration']],preprocessing,cfg)
        return {'train':train,'dev':dev,'calibration':cal},preprocessing
    cache=output/'features'/kind
    if read_json(cache/'metadata.json')['sha256']!=file_hash(cache/'features.npz'):
        raise ValueError('Corrupt feature cache')
    with np.load(cache/'features.npz',allow_pickle=False) as f:
        rows=read_json(output/'questions.json')
        for name in rows:
            if f[name+'_ids'].tolist()!=[v['example_id'] for v in rows[name]]:
                raise ValueError('Feature/question ID alignment differs')
        return {'train':f['train'][:n],'dev':f['dev'],'calibration':f['calibration']},None


def difficulty_fit(x,targets,spec,r):
    rng=np.random.default_rng(spec['seed'])
    folds=np.array_split(rng.permutation(len(x)),min(r['difficulty_folds'],len(x)))
    scores=np.zeros(len(x))
    for held in folds:
        train=np.setdiff1d(np.arange(len(x)),held)
        first=linear_fit(x[train],targets[train,0],r['weight_decay'])
        scores[held]=linear_predict(first,x[held]).ravel()
    final_first=linear_fit(x,targets[:,0],r['weight_decay'])
    second=linear_fit(np.c_[scores,scores**2],targets,r['weight_decay'])
    return {**second,'first_coef':final_first['coef'],'first_intercept':final_first['intercept']}


def train(cfg,output):
    output=Path(output);r=cfg['router']
    if file_hash(output/'labels/labels.npz')!=read_json(output/'labels/labels.json')['sha256']:
        raise ValueError('Corrupt verified training labels')
    with np.load(output/'labels/labels.npz',allow_pickle=False) as f:
        outcomes=f['outcomes'];ids=f['ids']
    rows=read_json(output/'questions.json')
    if ids.tolist()!=[x['example_id'] for x in rows['train']]:raise ValueError('Label/question alignment differs')
    if outcomes.shape[2]<r['rollouts']:raise ValueError('Incomplete training rollouts')
    with np.load(output/'dev.npz',allow_pickle=False) as f:dev=f['est']
    specs=[]
    for n in r['train_sizes']:
        for s in r['sample_sizes']:
            for kind in ['numeric','tfidf']:
                specs.append(dict(kind=kind,encoder=kind,head='linear',n=n,s=s,seed=r['runtime_seed'],alpha=0.))
            for kind in r['encoders']:
                for head in r['heads']:
                    for seed in r['seeds']:
                        specs.append(dict(kind='neural',encoder=kind,head=head,n=n,s=s,seed=seed,alpha=0.))
    for encoder in r['encoders']:
        for seed in r['seeds']:
            if 'mlp' in r['heads']:
                for alpha in r['gain_alphas']:
                    specs.append(dict(kind='neural',encoder=encoder,head='mlp',n=r['questions'],s=r['rollouts'],seed=seed,alpha=alpha))
            specs.append(dict(kind='difficulty',encoder=encoder,head='linear',n=r['questions'],s=r['rollouts'],seed=seed,alpha=0.))
    index=[]
    # Early stopping may inspect dev-est, never dev-eval.
    dev_hash=hashlib.sha256(dev.tobytes()).hexdigest()
    feature_cache={}
    for at,spec in enumerate(specs):
        encoder=spec['encoder'];key=(encoder,spec['n'])
        if key not in feature_cache:feature_cache[key]=feature_arrays(cfg,output,encoder,spec['n'])
        features,preprocessing=feature_cache[key]
        feature_hash=(file_hash(output/'features'/encoder/'features.npz') if encoder in r['encoders']
                      else fingerprint(preprocessing))
        data_hash=hashlib.sha256(outcomes[:spec['n'],:,:spec['s']].tobytes()).hexdigest()
        training={k:r[k] for k in ['device','epochs','patience','min_delta','batch_size','learning_rate',
                     'weight_decay','hidden_size','dropout','difficulty_folds']}
        identity=fingerprint({'spec':spec,'training':training,'labels':data_hash,'dev':dev_hash,
                              'features':feature_hash,'feature_code':file_hash(feature_module.__file__),
                              'code':file_hash(__file__)})
        run_id=identity[:24];target=output/'models'/run_id
        marker=target/'model.json'
        if marker.exists():
            desc,_=load_run(target)
            if desc['identity']!=identity:raise ValueError('Model identity mismatch')
            if file_hash(target/'predictions.npz')!=desc['predictions_sha256']:
                raise ValueError('Corrupt saved predictions')
        else:
            started=time.perf_counter();n,s=spec['n'],spec['s']
            counts=outcomes[:n,:,:s].sum(2).astype(np.float32)
            stats={}
            if spec['kind']=='neural':
                weights,stats=neural_fit(features['train'],counts,s,features['dev'],dev.sum(2),dev.shape[2],spec,r)
            elif spec['kind']=='difficulty':weights=difficulty_fit(features['train'],counts/s,spec,r)
            else:weights=linear_fit(features['train'],counts/s,r['weight_decay'])
            desc={**spec,'outputs':counts.shape[1],'identity':identity,'run_id':run_id,
                  'feature_code_sha256':file_hash(feature_module.__file__),
                  'optimizer':training,'label_subset_sha256':data_hash,'feature_sha256':feature_hash,
                  'network':{k:r[k] for k in ['hidden_size','dropout']},'preprocessing':preprocessing,
                  'extra_dlm_nfe':int(encoder=='dlm'),'seconds':time.perf_counter()-started,'training':stats}
            atomic_npz(target/'weights.npz',**weights)
            predictions={name:predict(weights,desc,features[name],r['device']) for name in ['dev','calibration']}
            atomic_npz(target/'predictions.npz',**predictions)
            desc.update(weights_sha256=file_hash(target/'weights.npz'),predictions_sha256=file_hash(target/'predictions.npz'))
            atomic_json(marker,desc)
        index.append({'run_id':run_id,'spec':spec,'model_sha256':file_hash(marker)})
        print(f"router training {at+1}/{len(specs)}: {spec} -> {run_id}",flush=True)
    atomic_json(output/'train_index.json',index)
    return index
