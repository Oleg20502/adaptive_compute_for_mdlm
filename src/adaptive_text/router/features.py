"""Gold-free frozen encoders, safe text features, and atomic feature caches."""
from contextlib import contextmanager, nullcontext
from pathlib import Path
import re
import time

import numpy as np

from ..io import atomic_json, file_hash, fingerprint, read_json
from .data import atomic_npz


@contextmanager
def full_precision():
    """Encoder/head math must not inherit the denoiser's TF32 preference."""
    import torch
    previous=torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('highest')
    try:yield
    finally:torch.set_float32_matmul_precision(previous)


def numeric_features(questions):
    return np.log1p(np.asarray([[len(q), len(q.split()), len(re.findall(r'\d+(?:[.,]\d+)?',q)),
                                len(re.findall(r'[+*/=−-]',q))] for q in questions], dtype=np.float32))


class Encoder:
    """One model load per worker. Inputs consist exclusively of questions."""
    def __init__(self, cfg, kind, backend=None):
        self.cfg, self.kind = cfg, kind
        self.device = cfg['router']['device']
        self.backend = backend
        self.metadata = {'kind':kind, 'extra_dlm_nfe':int(kind=='dlm')}
        if kind == 'mock':
            if cfg['backend']['kind'] != 'mock':
                raise ValueError('Mock features are allowed only for mock studies')
            return
        import torch
        if self.device == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('Router encoder requires CUDA; use the mock CPU smoke locally')
        if kind == 'e5':
            from transformers import AutoTokenizer, AutoModel
            r=cfg['router']
            self.tokenizer=AutoTokenizer.from_pretrained(r['e5_model'],revision=r['e5_revision'])
            self.model=AutoModel.from_pretrained(r['e5_model'],revision=r['e5_revision'],
                                                 attn_implementation='eager').to(self.device).eval()
            self.model.requires_grad_(False)
            self.metadata.update(model=r['e5_model'],revision=r['e5_revision'],pooling='masked-mean-l2',prefix='query: ')
        elif kind == 'dlm':
            from ..backends import SFLMBackend
            self.backend=backend or SFLMBackend(cfg['backend'],cfg['generation'])
            if self.backend.cfg.algo.time_conditioning:
                raise ValueError('DLM feature recipe is defined for the frozen time-independent checkpoint')
            self.metadata.update(checkpoint=self.backend.metadata['checkpoint_sha256'],
                                 upstream=self.backend.metadata['upstream'],pooling='question-only-final-hidden-l2')
        else:
            raise ValueError('Unknown encoder: '+kind)

    def encode(self, prompts):
        if any(set(p) != {'question','example_id'} for p in prompts):
            raise ValueError('Encoder inputs must contain only example_id and question')
        if not prompts:
            raise ValueError('Empty encoder batch')
        questions=[p['question'] for p in prompts]
        if self.kind == 'mock':
            a=numeric_features(questions)
            # Stable prompt-only features; never synthesize features from labels.
            b=np.asarray([[int(fingerprint(q)[j:j+4],16)/65535 for j in range(0,32,4)] for q in questions],dtype=np.float32)
            return np.concatenate([a,b],axis=1)
        import torch
        from torch.nn import functional as F
        if self.kind == 'e5':
            texts=['query: '+q for q in questions]
            if any(len(self.tokenizer(t,add_special_tokens=True).input_ids)>512 for t in texts):
                raise ValueError('E5 input exceeds 512 tokens; no silent truncation')
            tokens=self.tokenizer(texts,padding=True,truncation=False,return_tensors='pt').to(self.device)
            with torch.inference_mode(),full_precision():
                hidden=self.model(**tokens).last_hidden_state
                mask=tokens['attention_mask'].unsqueeze(-1).to(hidden.dtype)
                value=(hidden*mask).sum(1)/mask.sum(1)
                return F.normalize(value.float(),p=2,dim=1).cpu().numpy()
        b=self.backend
        sep=b.tokenizer(self.cfg['generation']['separator'],add_special_tokens=False).input_ids
        qs=[b.tokenizer(q.strip(),add_special_tokens=False).input_ids for q in questions]
        ids=[[b.tokenizer.bos_token_id]+q+sep for q in qs]
        length=self.cfg['generation']['length']
        if any(not q for q in qs) or any(len(x)>=length for x in ids):
            raise ValueError('DLM feature prompt is empty or fills context')
        xt=torch.full((len(ids),length),b.model.mask_index,dtype=torch.long,device='cuda')
        for i,row in enumerate(ids):
            xt[i,:len(row)]=torch.tensor(row,device='cuda')
        captured=[]
        def capture(module,args):
            hidden=args[0]
            captured.append(torch.stack([hidden[i,1:1+len(q)].float().mean(0) for i,q in enumerate(qs)]))
        calls=[0]
        def count(*args): calls[0]+=1
        hook=b.model.backbone.output_layer.linear.register_forward_pre_hook(capture)
        counter=b.model.backbone.register_forward_pre_hook(count)
        from torch.nn.attention import SDPBackend, sdpa_kernel
        kernels=[SDPBackend.MATH]
        if self.cfg['backend']['sdpa_backend']=='flash_math':kernels.insert(0,SDPBackend.FLASH_ATTENTION)
        sdpa=sdpa_kernel(kernels) if self.cfg['backend']['sdpa_backend']!='auto' else nullcontext()
        try:
            with torch.inference_mode(),sdpa:
                b.model.forward(xt=xt,sigma=torch.zeros(len(ids),device='cuda'))
            if calls[0]!=1 or len(captured)!=1:
                raise RuntimeError('DLM features must use exactly one backbone call')
            return F.normalize(captured[0],p=2,dim=1).cpu().numpy()
        finally:
            hook.remove();counter.remove()


def feature_identity(cfg, kind, parts, source):
    return fingerprint({'kind':kind,'rows':parts,'source':source['experiment_id'],
        'backend':source['source_backend'],'generation':cfg['generation'],
        'model':[cfg['router']['e5_model'],cfg['router']['e5_revision']],
        'batch':cfg['router']['feature_batch_size'],'device':cfg['router']['device'],
        'code':file_hash(__file__)})


def cache_one(cfg, output, kind, parts, identity):
    output=Path(output)
    target=output/'features'/kind
    target.mkdir(parents=True,exist_ok=True)
    marker=target/'metadata.json'
    if marker.exists():
        saved=read_json(marker)
        if saved['identity']!=identity or saved['sha256']!=file_hash(target/'features.npz'):
            raise ValueError('Feature cache changed/corrupt; use a new study output')
        return saved
    # Check dependencies before spending GPU-hours collecting labels.
    import sklearn
    encoder=Encoder(cfg,kind)
    values={}
    start=time.perf_counter()
    for name,rows in parts.items():
        batches=[]
        size=cfg['router']['feature_batch_size']
        for at in range(0,len(rows),size):
            batches.append(encoder.encode(rows[at:at+size]))
        values[name]=np.concatenate(batches)
        values[name+'_ids']=np.asarray([x['example_id'] for x in rows])
    if any(not np.isfinite(values[k]).all() for k in parts):
        raise ValueError('Nonfinite encoder features')
    atomic_npz(target/'features.npz',**values)
    saved={'identity':identity,'encoder':encoder.metadata,'seconds':time.perf_counter()-start,
           'dimension':int(values['train'].shape[1]),'sha256':file_hash(target/'features.npz'),
           'sklearn_version':sklearn.__version__}
    from importlib.metadata import version, PackageNotFoundError
    saved['versions']={}
    for package in ['numpy','torch','transformers','scikit-learn']:
        try:saved['versions'][package]=version(package)
        except PackageNotFoundError:saved['versions'][package]=None
    if cfg['router']['device']=='cuda':
        import torch
        saved['gpu']=torch.cuda.get_device_name(0)
        saved['cuda']=torch.version.cuda
    atomic_json(marker,saved)
    return saved


def cache_features(cfg,output):
    import os
    import subprocess
    import sys
    output=Path(output).resolve()
    raw=read_json(output/'questions.json')
    parts={k:[{'example_id':x['example_id'],'question':x['question']} for x in v] for k,v in raw.items()}
    for kind in cfg['router']['encoders']:
        request=output/f'features_{kind}_request.json'
        identity=feature_identity(cfg,kind,parts,read_json(output/'source.json'))
        atomic_json(request,{'cfg':cfg,'output':str(output),'kind':kind,'parts':parts,'identity':identity})
        env=dict(os.environ)
        env['PYTHONPATH']=str(Path(__file__).resolve().parents[2])+os.pathsep+env.get('PYTHONPATH','')
        python=cfg['router']['python'] or cfg['backend']['python'] or sys.executable
        subprocess.run([python,'-u','-m','adaptive_text.router.feature_worker',str(request)],env=env,check=True)


def text_matrix(kind,questions,fit=None,cfg=None):
    """TF-IDF uses JSON vocabulary/IDF, never executable pickle artifacts."""
    if kind=='numeric':
        a=numeric_features(questions)
        state=fit or {'mean':a.mean(0).tolist(),'scale':np.maximum(a.std(0),1e-6).tolist()}
        return (a-np.asarray(state['mean']))/np.asarray(state['scale']),state
    from sklearn.feature_extraction.text import TfidfVectorizer
    r=cfg['router']
    vectorizer=TfidfVectorizer(ngram_range=(1,2),min_df=r['tfidf_min_df'],
        max_features=r['tfidf_max_features'],sublinear_tf=True,dtype=np.float64,
        vocabulary=fit['vocabulary'] if fit else None)
    if fit:
        vectorizer.fit(['placeholder'])
        vectorizer.idf_=np.asarray(fit['idf'])
        a=vectorizer.transform(questions)
        return a,fit
    a=vectorizer.fit_transform(questions)
    return a,{'vocabulary':{k:int(v) for k,v in vectorizer.vocabulary_.items()},'idf':vectorizer.idf_.tolist()}
