import hashlib
import json
from pathlib import Path
import sys

import tokenizers
import transformers

sys.path.insert(0, str(Path('outputs/text_backend_validation/s-flm').resolve()))
import dataloader
from omegaconf import OmegaConf

tok = dataloader.get_tokenizer(OmegaConf.create({
    'data': {'tokenizer_name_or_path': 'HuggingFaceTB/SmolLM-135M'}}))
serialized = tok.backend_tokenizer.to_str()
fingerprint = hashlib.sha256(json.dumps(serialized, sort_keys=True,
    allow_nan=False, separators=(',', ':')).encode()).hexdigest()
reference = json.loads(Path('outputs/text_train_factorial/new_questions/backend.json').read_text())
assert fingerprint == reference['tokenizer_sha256'], (fingerprint, reference['tokenizer_sha256'])
cache = Path.home()/'.cache/huggingface/hub/models--HuggingFaceTB--SmolLM-135M'
print(json.dumps({'tokenizer_json': serialized, 'metadata': {
    'repo_id': 'HuggingFaceTB/SmolLM-135M',
    'cache_ref_main': (cache/'refs/main').read_text().strip(),
    'runtime_tokenizer_sha256': fingerprint,
    'bos_token_id': tok.bos_token_id,
    'eos_token_id': tok.eos_token_id,
    'pad_token_id': tok.pad_token_id,
    'vocab_size': len(tok),
    'transformers_version': transformers.__version__,
    'tokenizers_version': tokenizers.__version__,
    'source': 'upstream dataloader.get_tokenizer; HF offline; matches saved generation metadata'
}}, ensure_ascii=False))
