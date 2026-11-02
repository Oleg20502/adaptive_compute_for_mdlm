from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest

from adaptive_text.io import atomic_json,atomic_jsonl,file_hash,read_json
from adaptive_text.tinygsm_audit import settings,solve,number,parse_answer
from adaptive_text.tinygsm_prepare import grams


@pytest.fixture
def audit(tmp_path,monkeypatch):
    cfg=settings('configs/tinygsm_audit.yaml');cfg.update(audit_questions=3,train_questions=3,candidate_questions=4,agreement_checks=1)
    root=tmp_path/'bundle';rows=[{'example_id':str(i),'question':f'What is {i}+1?'} for i in range(3)]
    atomic_jsonl(root/'audit.jsonl',rows)
    atomic_jsonl(root/'references.jsonl',[{'example_id':str(i),'answer':i+1} for i in range(3)])
    atomic_jsonl(root/'candidates.jsonl',rows)
    atomic_json(root/'manifest.json',{'artifacts':{n:file_hash(root/n) for n in ['audit.jsonl','references.jsonl','candidates.jsonl']}})
    monkeypatch.setenv('OPENROUTER_API_KEY','not-a-real-key-never-log')
    return cfg,root,tmp_path/'result'


def responder(calls,cost=.001):
    def call(endpoint,key,body=None):
        if endpoint=='/key':return {'data':{'limit':10,'limit_remaining':10,'limit_reset':None}}
        assert key=='not-a-real-key-never-log'
        assert all('answer' not in json.loads(m['content']) for m in body['messages'] if m['role']=='user')
        question=json.loads(body['messages'][1]['content'])['question'];i=int(question.split()[2].split('+')[0])
        calls.append(body)
        # Both independent models disagree with reference on one example.
        answer=99 if i==1 else i+1
        return {'id':str(len(calls)),'model':body['model'],'usage':{'cost':cost,'prompt_tokens':50,'completion_tokens':30},
                'choices':[{'finish_reason':'stop','message':{'content':json.dumps({'status':'solved','answer':str(answer),'reasoning':'independent math'})}}]}
    return call


def test_audit_blind_secondary_resume_and_budget_ledger(audit):
    cfg,bundle,out=audit;calls=[];call=responder(calls)
    counts=solve(cfg,bundle,out,call=call)
    assert counts['suspected_reference_error']==1
    assert counts['three_way_agreement']==1
    assert counts['single_model_agreement']==1
    assert len(calls)==5
    solve(cfg,bundle,out,call=call);assert len(calls)==5
    assert read_json(out/'state.json')['complete']
    assert len(read_json(out/'ledger.json')['entries'])==5
    assert sum(e['charged_or_reserved_usd'] for e in read_json(out/'ledger.json')['entries'])==pytest.approx(.005)
    assert not any('not-a-real-key-never-log' in p.read_text() for p in out.rglob('*') if p.is_file())
    cfg=deepcopy(cfg);cfg['max_tokens']+=1
    with pytest.raises(ValueError,match='recipe changed'):solve(cfg,bundle,out,call=call)


def test_audit_reserves_before_timeout_and_does_not_resend(audit):
    cfg,bundle,out=audit;call=responder([])
    def timeout(endpoint,key,body=None):
        if endpoint=='/key':return call(endpoint,key,body)
        assert read_json(out/'ledger.json')['entries'][0]['state']=='reserved'
        raise TimeoutError('uncertain request')
    with pytest.raises(TimeoutError):solve(cfg,bundle,out,call=timeout)
    assert read_json(out/'ledger.json')['entries'][0]['charged_or_reserved_usd']>0
    with pytest.raises(ValueError,match='Unresolved in-flight'):solve(cfg,bundle,out,call=call)


def test_audit_budget_reservation_and_provider_cap(audit):
    cfg,bundle,out=audit;calls=[]
    cfg['max_tokens']=1_000_000
    counts=solve(cfg,bundle,out,call=responder(calls))
    assert not calls and counts['pending']==3
    assert read_json(out/'state.json')['phase']=='budget_limit'
    cfg['max_tokens']=1024
    def uncapped(endpoint,key,body=None):return {'data':{'limit':None,'limit_remaining':None,'limit_reset':None}}
    with pytest.raises(ValueError,match='dedicated OpenRouter key'):solve(cfg,bundle,out.parent/'uncapped',call=uncapped)


def test_audit_numeric_parsing_never_executes():
    assert number('1/3')==pytest.approx(1/3)
    assert number('1e3')==1000
    for value in ['__import__("os").system("whoami")','NaN','Infinity','1/0',True]:assert number(value) is None
    assert parse_answer({'choices':[{'finish_reason':'length','message':{'content':'{}'}}]})['status']=='unparsed'
    assert grams('one two three four five six seven eight nine ten eleven twelve thirteen 100')==grams('one two three four five six seven eight nine ten eleven twelve thirteen 200')


def test_server_prepare_safe_bundle_resume_and_no_math_filter(tmp_path,monkeypatch):
    from adaptive_text import tinygsm_prepare as prep
    cfg=settings('configs/tinygsm_audit.yaml');cfg.update(candidate_questions=4,train_questions=3,audit_questions=2,max_candidates_checked=10)
    protected=tmp_path/'protected'
    for split in ['train','dev','calibration','unused','test']:
        atomic_jsonl(protected/f'{split}.jsonl',[{'question':f'Protected {split} question 100'}])
    official=tmp_path/'scorer.py';official.write_text('# trusted fixture only')
    source_cfg=tmp_path/'source.yaml';source_cfg.write_text(f'scoring:\n  executor: landlock\n  upstream_scorer: {official}\n')
    cfg.update(source_config=str(source_cfg),protected_data=str(protected))
    data=tmp_path/'tiny.jsonl'
    atomic_jsonl(data,[{'question':f'Question {i}: calculate {i}+1.','code':'not executed in test'} for i in range(10)])
    class Tokenizer:
        backend_tokenizer=SimpleNamespace(to_str=lambda:'fixture')
        def __call__(self,text,**kw):return SimpleNamespace(input_ids=text.split())
    monkeypatch.setitem(sys.modules,'transformers',SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=lambda _:Tokenizer())))
    calls=[]
    def confined(*args,**kwargs):
        if kwargs.get('probe'):return {'status':'correct','parsed_answer':42},{'landlock':True,'seccomp':True}
        calls.append(args)
        return {'status':'wrong_answer','parsed_answer':42,'correct':False},{'landlock':True,'seccomp':True}
    monkeypatch.setattr(prep,'confined',confined)
    out=tmp_path/'prepared';report=prep.prepare(cfg,out,data)
    assert report['eligible']==4 and len(calls)==8
    bundle=out/'bundle'
    assert set(read_json(bundle/'manifest.json')['artifacts'])=={'audit.jsonl','candidates.jsonl','references.jsonl'}
    assert all('not executed' not in p.read_text() for p in bundle.iterdir())
    monkeypatch.setattr(prep,'confined',lambda *a,**kw: ({}, {}) if kw.get('probe') else pytest.fail('re-executed cached reference'))
    assert prep.prepare(cfg,out,data)==report


def test_provider_error_never_resends_and_high_cost_is_retained(audit):
    cfg,bundle,out=audit;calls=[];normal=responder(calls)
    def api_error(endpoint,key,body=None):
        if endpoint=='/key':return normal(endpoint,key,body)
        calls.append(body)
        return {'error':{'message':'not logged'},'usage':{'cost':.001}}
    with pytest.raises(ValueError,match='API error'):solve(cfg,bundle,out,call=api_error)
    with pytest.raises(ValueError,match='Cached API error'):solve(cfg,bundle,out,call=api_error)
    assert len(calls)==1
    other=out.parent/'highcost'
    with pytest.raises(ValueError,match='exceeded reservation'):solve(cfg,bundle,other,call=responder([],cost=.1))
    assert read_json(other/'ledger.json')['entries'][0]['charged_or_reserved_usd']==.1


def test_existing_key_retains_local_budget_and_resume(audit):
    cfg,bundle,out=audit;calls=[];normal=responder(calls)
    def existing(endpoint,key,body=None):
        if endpoint=='/key':return {'data':{'limit':None,'limit_remaining':None,'limit_reset':None}}
        return normal(endpoint,key,body)
    # A previous preflight failure must not force a new output or lose accounting.
    with pytest.raises(ValueError,match='dedicated OpenRouter key'):solve(cfg,bundle,out,call=existing)
    counts=solve(cfg,bundle,out,call=existing,allow_uncapped_key=True)
    assert counts['suspected_reference_error']==1 and len(calls)==5
    solve(cfg,bundle,out,call=existing,allow_uncapped_key=True)
    assert len(calls)==5
    assert read_json(out/'identity.json')['recipe']['allow_uncapped_key'] is True
    small=deepcopy(cfg);small['budget_usd']=.001
    other=out.parent/'small_budget'
    counts=solve(small,bundle,other,call=existing,allow_uncapped_key=True)
    assert counts['pending']==3 and len(calls)==5
    assert read_json(other/'state.json')['phase']=='budget_limit'


def test_truncated_model_content_is_preserved_for_diagnostics(audit):
    cfg,bundle,out=audit;normal=responder([])
    def truncated(endpoint,key,body=None):
        if endpoint=='/key':return normal(endpoint,key,body)
        assert body['response_format']['json_schema']['strict'] is True
        assert list(body['response_format']['json_schema']['schema']['properties'])==['status','reasoning','answer']
        return {'id':'truncated','model':body['model'],'usage':{'cost':.001},
                'choices':[{'finish_reason':'length','message':{'content':'{"status":"solved","reasoning":"unfinished','reasoning':'partial calculation'}}]}
    counts=solve(cfg,bundle,out,call=truncated)
    assert counts['primary_unsolved_or_ambiguous']==3
    saved=read_json(out/'responses/primary/0.json')
    assert saved['parsed']['status']=='unparsed'
    assert saved['finish_reason']=='length'
    assert saved['model_output']['content'].endswith('unfinished')
    assert saved['model_output']['reasoning']=='partial calculation'
