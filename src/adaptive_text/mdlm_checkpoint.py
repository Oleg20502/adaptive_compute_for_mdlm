"""Pinned public checkpoint identity and atomic, opt-in study preparation."""

import fcntl
import hashlib
import os
from pathlib import Path
import tempfile
import urllib.request

from .io import file_hash, read_json


def manifest(backend):
    path = backend.get('checkpoint_manifest')
    if not path:
        raise ValueError('Pinned diffusion study requires backend.checkpoint_manifest')
    spec = read_json(path)
    for name, size in [('sha256', 64), ('revision', 40), ('tokenizer_content_hash', 64)]:
        value = spec.get(name)
        if not isinstance(value, str) or len(value) != size or any(c not in '0123456789abcdef' for c in value):
            raise ValueError('Invalid checkpoint manifest '+name)
    expected_url = f"https://huggingface.co/{spec['repo_id']}/resolve/{spec['revision']}/{spec['filename']}"
    if (spec.get('download_url') != expected_url or spec.get('size_bytes', 0) <= 0
            or spec.get('model_kind') not in {'undistilled_mdlm', 'undistilled_duo'}):
        raise ValueError('Invalid pinned diffusion download specification')
    if backend['tokenizer'] != spec['tokenizer'] or backend.get('tokenizer_revision') != spec['tokenizer_revision']:
        raise ValueError('Configured tokenizer/revision differs from pinned diffusion manifest')
    if backend['upstream_commit'] != spec['backend_commit']:
        raise ValueError('Configured upstream commit differs from pinned diffusion manifest')
    return spec


def verify_checkpoint(backend):
    spec = manifest(backend)
    path = Path(backend['checkpoint'])
    if not path.is_file():
        raise ValueError(f'Diffusion checkpoint missing: {path}; run study preparation first')
    if path.stat().st_size != spec['size_bytes'] or file_hash(path) != spec['sha256']:
        raise ValueError(f'Diffusion checkpoint checksum/size mismatch: {path}; existing file was not modified')
    return {key: spec[key] for key in ['repo_id', 'revision', 'filename', 'sha256', 'size_bytes',
                                      'tokenizer', 'tokenizer_revision', 'tokenizer_content_hash']}


def ensure_checkpoint(backend, download=False):
    spec = manifest(backend)
    target = Path(backend['checkpoint']).resolve()
    if target.exists():
        return verify_checkpoint(backend)
    if not download:
        raise ValueError(f'Diffusion checkpoint missing: {target}; enable the study checkpoint download or place verified weights there')
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(str(target)+'.download.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if target.exists():
            return verify_checkpoint(backend)
        fd, temporary = tempfile.mkstemp(prefix=target.name+'.', suffix='.partial', dir=target.parent)
        try:
            digest, size = hashlib.sha256(), 0
            print(f"Downloading pinned diffusion checkpoint {spec['repo_id']}/{spec['filename']} ({spec['size_bytes']} bytes)", flush=True)
            with os.fdopen(fd, 'wb') as output:
                with urllib.request.urlopen(spec['download_url'], timeout=60) as response:
                    while block := response.read(1024*1024):
                        size += len(block)
                        if size > spec['size_bytes']:
                            raise ValueError('Pinned checkpoint download exceeds expected size')
                        output.write(block); digest.update(block)
                output.flush(); os.fsync(output.fileno())
            if size != spec['size_bytes'] or digest.hexdigest() != spec['sha256']:
                raise ValueError('Pinned checkpoint download checksum/size mismatch')
            os.replace(temporary, target)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
    return verify_checkpoint(backend)
