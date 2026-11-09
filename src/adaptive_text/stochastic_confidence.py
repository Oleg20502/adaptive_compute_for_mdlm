"""Irreversible confidence decoding with temperature-scaled token proposals.

Each masked position proposes a fresh token. Positions are ranked by the
unperturbed model probability of that sampled token, not by noisy scores or
maximum token probability. Float64 Gumbel-max uses bounded position chunks.
"""
import torch
import math


def proposals(log_probs, masked, mask_id, *, chunk_size=256, use_float64=True, generator=None,temperature=1.):
    if type(temperature) not in {int,float} or not math.isfinite(temperature) or temperature<=0:
        raise ValueError('Categorical temperature must be finite and positive')
    if type(chunk_size) is not int or chunk_size<1:
        raise ValueError('Invalid categorical position chunk size')
    flat=log_probs.reshape(-1,log_probs.shape[-1])
    indices=masked.flatten().nonzero().flatten()
    tokens=torch.zeros(masked.numel(),dtype=torch.long,device=log_probs.device)
    confidence=torch.full((masked.numel(),),-torch.inf,dtype=log_probs.dtype,device=log_probs.device)
    dtype=torch.float64 if use_float64 else torch.float32
    for start in range(0,len(indices),chunk_size):
        ix=indices[start:start+chunk_size]
        scores=flat[ix].to(dtype)
        scores[:,mask_id]=-torch.inf
        noise=torch.empty_like(scores).exponential_(generator=generator)
        noise.clamp_min_(torch.finfo(dtype).tiny).log_()
        # argmax(log p + T*Gumbel) samples softmax(log p / T).
        # Keep T=1 on the exact old numerical path and rank by original log p.
        if temperature!=1.:noise.mul_(temperature)
        scores.sub_(noise)
        token=scores.argmax(dim=-1)
        tokens[ix]=token
        confidence[ix]=flat[ix,token]
    if not torch.isfinite(confidence[masked.flatten()]).all() or torch.any(tokens[masked.flatten()]==mask_id):
        raise RuntimeError('Invalid categorical log probabilities or MASK proposal')
    return tokens.reshape(masked.shape),confidence.reshape(masked.shape)


def sample(model,prefix_tokens,prefix_lengths,length,steps,*,chunk_size=256,use_float64=True,generator=None,temperature=1.):
    if (type(steps) is not int or steps<1 or prefix_tokens.ndim!=2 or len(prefix_tokens)==0
            or prefix_lengths.shape!=(len(prefix_tokens),)):
        raise ValueError('Invalid categorical confidence prefix/steps')
    if torch.any(prefix_lengths<1) or torch.any(prefix_lengths>=length):
        raise ValueError('Confidence prefix must leave a nonempty suffix')
    suffix=length-prefix_lengths
    if torch.any(suffix<steps):raise ValueError('Confidence K exceeds masked suffix length')
    if prefix_tokens.shape[1]<int(prefix_lengths.max()):raise ValueError('Prefix tensor too short')
    if getattr(model,'training',False):raise ValueError('Confidence requires model eval mode')
    mask=model.mask_index
    xt=torch.full((len(prefix_tokens),length),mask,dtype=torch.long,device=prefix_tokens.device)
    for i,size in enumerate(prefix_lengths.tolist()):xt[i,:size]=prefix_tokens[i,:size]
    prefix_mask=torch.arange(length,device=xt.device)[None,:]<prefix_lengths[:,None]
    if torch.any(xt[prefix_mask]==mask):raise ValueError('Conditional prefix contains MASK')
    initial=xt.clone();base,remainder=suffix//steps,suffix%steps
    sigma=torch.zeros(len(xt),device=xt.device)
    with torch.inference_mode():
        for step in range(steps):
            masked=xt==mask;previous=xt.clone()
            log_probs=model.forward(xt=xt,sigma=sigma)
            if log_probs.ndim!=3 or log_probs.shape[:2]!=xt.shape:
                raise RuntimeError('Confidence denoiser output shape mismatch')
            proposal,confidence=proposals(log_probs,masked,mask,chunk_size=chunk_size,
                                          use_float64=use_float64,generator=generator,temperature=temperature)
            order=torch.argsort(confidence,dim=-1,descending=True,stable=True)
            quotas=base+(step<remainder).long()
            for i,count in enumerate(quotas.tolist()):
                positions=order[i,:count]
                if not masked[i,positions].all():raise RuntimeError('Selected committed position')
                xt[i,positions]=proposal[i,positions]
            if not torch.equal(xt[prefix_mask],initial[prefix_mask]):raise RuntimeError('Conditional prefix changed')
            if not torch.equal(xt[~masked],previous[~masked]):raise RuntimeError('Committed token changed')
            del log_probs
    if torch.any(xt==mask):raise RuntimeError('Confidence left final MASK tokens')
    return xt,{'nfe':steps}


def probe(backend,prompts,k,seed):
    def generate(value):
        rows,_=backend.generate(prompts,k,value)
        if any(r['actual_nfe']!=k or not r['prefix_preserved'] or r['contains_mask'] for r in rows):
            raise RuntimeError('Stochastic confidence prefix/MASK/NFE probe failed')
        return [(r['output'],r['generated_token_ids']) for r in rows]
    first=generate(seed);repeat=generate(seed);other=generate(seed+1)
    if first!=repeat:raise RuntimeError('Same-job stochastic generation is not seed reproducible')
    return {'same_seed_reproduces':True,'different_seed_changes_output':first!=other,
            'seed':seed,'alternative_seed':seed+1,'K':k,'questions':len(prompts),
            'note':'Different-seed diversity is diagnostic, not a mathematical guarantee for every prompt.'}
