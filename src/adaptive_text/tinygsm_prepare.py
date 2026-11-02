"""CPU-only TinyGSM sampling and confined numeric-reference preparation on Linux."""
from collections import Counter
import math
from pathlib import Path
import random
import re
import urllib.request
import json

from .collection import exclusive
from .config import load
from .data import normalize
from .io import atomic_json,atomic_jsonl,file_hash,fingerprint,read_json,read_jsonl
from .scoring import scorer_path
from .sandbox_client import run as confined


def grams(text):
    # Same broad decontamination idea as TinyGSM: words after dropping numbers/punctuation.
    words=re.findall(r'[^\W\d_]+',normalize(text),flags=re.UNICODE)
    return {fingerprint(words[i:i+13]) for i in range(len(words)-12)}


def protection(root):
    paths=[root/f'{part}.jsonl' for part in ['train','dev','calibration','unused','test']]
    exact=set();ng=set()
    for p in paths:
        for row in read_jsonl(p):
            exact.add(fingerprint(normalize(row['question'])));ng.update(grams(row['question']))
    return exact,ng,{str(p):file_hash(p) for p in paths}


def prepare(cfg,output,local_path=None):
    output=Path(output).resolve()
    with exclusive(output):
        frozen=load(cfg['source_config'])
        if frozen['scoring']['executor']!='landlock':raise ValueError('Reference preparation requires Linux Landlock+seccomp')
        official=scorer_path(frozen)
        # Fail before downloading a large dataset if confinement is unavailable.
        confined(frozen['scoring'],{},probe=True)
        exact,ng,protected_hashes=protection(Path(cfg['protected_data']))
        from transformers import AutoTokenizer
        tokenizer=AutoTokenizer.from_pretrained(frozen['backend']['tokenizer'])
        tokenizer_hash=fingerprint(tokenizer.backend_tokenizer.to_str())
        sep=tokenizer(frozen['generation']['separator'],add_special_tokens=False).input_ids
        provenance_path=output/'dataset_source.json'
        if local_path:
            rows=read_jsonl(local_path);source={'kind':'local','sha256':file_hash(local_path),'rows':len(rows)}
        else:
            if provenance_path.exists():source=read_json(provenance_path)
            else:
                with urllib.request.urlopen('https://huggingface.co/api/datasets/TinyGSM/TinyGSM',timeout=60) as response:
                    revision=json.load(response)['sha']
                source={'kind':'huggingface','dataset':'TinyGSM/TinyGSM','revision':revision}
            from datasets import load_dataset
            rows=load_dataset(source['dataset'],revision=source['revision'],split='train')
            source={**source,'rows':len(rows),'fingerprint':rows._fingerprint}
        if provenance_path.exists() and read_json(provenance_path)!=source:raise ValueError('Dataset changed')
        atomic_json(provenance_path,source)
        recipe={'config':cfg,'source':source,'protected':protected_hashes,'scorer_sha256':file_hash(official),
                'tokenizer_sha256':tokenizer_hash,'code_sha256':file_hash(Path(__file__)),
                'sandbox_code':{name:file_hash(Path(__file__).with_name(name)) for name in
                                ['sandbox.py','sandbox_runner.py','sandbox_client.py','container_runner.py']},
                'scoring':frozen['scoring'],'generation':frozen['generation']}
        identity=fingerprint(recipe)
        if (output/'identity.json').exists() and read_json(output/'identity.json')['identity']!=identity:
            raise ValueError('Preparation recipe changed; use a new output')
        atomic_json(output/'identity.json',{'identity':identity,'recipe':recipe})
        if (output/'bundle/manifest.json').exists():
            from .tinygsm_audit import audit_rows
            audit_rows(output/'bundle')
            return read_json(output/'preparation_report.json')
        indices=random.Random(cfg['seed']).sample(range(len(rows)),min(len(rows),cfg['max_candidates_checked']))
        selected=[];references=[];seen=set();rejected=Counter();checked=0
        for index in indices:
            checked+=1;row=rows[index];question=row.get('question');code=row.get('code')
            if not isinstance(question,str) or not question.strip() or not isinstance(code,str):
                rejected['invalid_record']+=1;continue
            question=question.strip();qid=fingerprint(normalize(question))
            if qid in exact:rejected['protected_exact']+=1;continue
            if qid in seen:rejected['candidate_duplicate']+=1;continue
            seen.add(qid)
            if grams(question)&ng:rejected['protected_13gram']+=1;continue
            prefix=1+len(tokenizer(question,add_special_tokens=False).input_ids)+len(sep)
            if prefix>=frozen['generation']['length']:rejected['prefix_fills_context']+=1;continue
            cache=output/'internal/references'/f'{qid}.json'
            if cache.exists():
                result=read_json(cache)
                if result['identity']!=identity or result['code_sha256']!=fingerprint(code):raise ValueError('Reference cache differs')
            else:
                checks=[]
                for _ in range(2):
                    value,protection_info=confined(frozen['scoring'],{'output':code,'gold_answer':'0'},official)
                    checks.append(value)
                values=[v.get('parsed_answer') for v in checks]
                valid=all(type(v) in {int,float} and math.isfinite(v) for v in values)
                stable=valid and values[0]==values[1]
                result={'identity':identity,'code_sha256':fingerprint(code),'checks':checks,
                        'sandbox':protection_info,'valid':valid,'stable':stable,'answer':values[0] if stable else None}
                atomic_json(cache,result)
            if not result['valid']:rejected['reference_non_numeric_or_execution_error']+=1;continue
            if not result['stable']:rejected['reference_unstable']+=1;continue
            selected.append({'example_id':qid,'question':question,'source_row':index,'code_sha256':fingerprint(code),'prefix_tokens':prefix})
            references.append({'example_id':qid,'answer':result['answer'],'source_row':index,'code_sha256':fingerprint(code)})
            if len(selected)%100==0:print(f'TinyGSM preparation: {len(selected)}/{cfg["candidate_questions"]} accepted',flush=True)
            if len(selected)==cfg['candidate_questions']:break
        if len(selected)<cfg['candidate_questions']:raise ValueError('Not enough eligible candidates in fixed draw; increase max_candidates_checked with new output')
        pool=selected[:cfg['train_questions']]
        audit=random.Random(cfg['seed']+2).sample(pool,cfg['audit_questions'])
        bundle=output/'bundle'
        atomic_jsonl(bundle/'candidates.jsonl',selected);atomic_jsonl(bundle/'references.jsonl',references)
        atomic_jsonl(bundle/'audit.jsonl',[{k:r[k] for k in ['example_id','question']} for r in audit])
        summary={'complete':True,'checked':checked,'eligible':len(selected),'prospective_train':len(pool),'audit_questions':len(audit),
                 'rejections':dict(rejected),'note':'Uniform random row draw without replacement, then technical/overlap filtering; audit random within prospective train. No mathematical filtering.'}
        atomic_json(bundle/'manifest.json',{'identity':identity,'source':source,'summary':summary,
            'artifacts':{name:file_hash(bundle/name) for name in ['candidates.jsonl','references.jsonl','audit.jsonl']},
            'notes':['Safe transfer bundle: questions/numeric references only, no Python programs.',
                     'First train_questions candidates are prospective train; rest replacements, not silently substituted after audit.',
                     'Decontamination removes exact and 13-word matches after removing numbers/punctuation; paraphrase overlap not certified.',
                     'Reference execution uses upstream scalar conversion, may include values parsed from printed output.',
                     'Official-test answers are not used; only question text is used for overlap exclusion.']})
        atomic_json(output/'preparation_report.json',summary)
        return summary
