import hashlib
import io
from pathlib import Path

import pytest

from adaptive_text.backends import SFLMBackend
from adaptive_text.io import atomic_json
from adaptive_text.mdlm_checkpoint import ensure_checkpoint, verify_checkpoint


@pytest.fixture
def pinned(tmp_path):
    payload = b'Pinned fixture bytes; never deserialized'
    spec = {'repo_id': 'fixture/mdlm', 'revision': 'a'*40, 'filename': 'tinygsm/mdlm.ckpt',
        'sha256': hashlib.sha256(payload).hexdigest(), 'size_bytes': len(payload),
        'download_url': 'https://huggingface.co/fixture/mdlm/resolve/'+'a'*40+'/tinygsm/mdlm.ckpt',
        'model_kind': 'undistilled_mdlm', 'tokenizer': 'fixture/tokenizer',
        'tokenizer_revision': 'b'*40, 'tokenizer_content_hash': 'c'*64, 'backend_commit': 'd'*40}
    path = tmp_path/'manifest.json';atomic_json(path, spec)
    backend = {'checkpoint_manifest': str(path), 'checkpoint': str(tmp_path/'weights.ckpt'),
        'tokenizer': spec['tokenizer'], 'tokenizer_revision': spec['tokenizer_revision'],
        'upstream_commit': spec['backend_commit']}
    return backend, payload


def test_hash_failure_precedes_any_model_loading_and_never_overwrites(pinned, monkeypatch):
    backend, payload = pinned
    target = Path(backend['checkpoint']);target.write_bytes(b'corrupt')
    import adaptive_text.backends as module
    monkeypatch.setattr(module.importlib, 'import_module', lambda *a: pytest.fail('model import before hash check'))
    with pytest.raises(ValueError, match='checksum/size mismatch'):
        SFLMBackend(backend, {'sampler': 'confidence_argmax'})
    with pytest.raises(ValueError, match='checksum/size mismatch'):
        ensure_checkpoint(backend, download=True)
    assert target.read_bytes() == b'corrupt'


def test_pinned_download_atomic_success_failure_and_no_network_on_existing(pinned, monkeypatch):
    backend, payload = pinned
    from adaptive_text import mdlm_checkpoint as module
    monkeypatch.setattr(module.urllib.request, 'urlopen', lambda *a, **kw: io.BytesIO(payload[:-1]))
    with pytest.raises(ValueError, match='checksum/size mismatch'):
        ensure_checkpoint(backend, download=True)
    assert not Path(backend['checkpoint']).exists()
    assert not list(Path(backend['checkpoint']).parent.glob('*.partial'))
    monkeypatch.setattr(module.urllib.request, 'urlopen', lambda *a, **kw: io.BytesIO(payload))
    identity = ensure_checkpoint(backend, download=True)
    assert identity['sha256'] == hashlib.sha256(payload).hexdigest()
    monkeypatch.setattr(module.urllib.request, 'urlopen', lambda *a, **kw: pytest.fail('unnecessary download'))
    assert verify_checkpoint(backend) == ensure_checkpoint(backend, download=True)
    backend['tokenizer_revision'] = 'wrong'
    with pytest.raises(ValueError, match='tokenizer/revision'):
        verify_checkpoint(backend)
