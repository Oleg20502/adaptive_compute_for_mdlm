"""Verified, node-local copies of the existing confined scorer runtime.

Only trusted setup runs here. Each completion still goes through the unchanged
sandbox_client watchdog and the unchanged Landlock/seccomp runner in a fresh
process. No code, answers or results are stored in the runtime cache.
"""
from copy import deepcopy
import fcntl
from functools import lru_cache
import json
import importlib.machinery
import importlib.util
import os
from pathlib import Path
import re
import shlex
import shutil
import stat
import subprocess
import tempfile
from threading import RLock

from .io import atomic_json, file_hash, fingerprint, read_json

POLICY_FILES = ('__init__.py', 'sandbox.py', 'sandbox_runner.py',
                'sandbox_checks.py', 'container_runner.py', 'sandbox_client.py')
_LOCK = RLock()
_INFO = '''import json, sys, sysconfig, numpy
print(json.dumps(dict(executable=sys.executable, base_prefix=sys.base_prefix,
    stdlib=sysconfig.get_path("stdlib"), python_version=sys.version,
    version=list(sys.version_info[:2]), numpy_file=numpy.__file__,
    numpy_version=numpy.__version__)))'''


def enabled():
    value = os.environ.get('MDLM_SCORING_LOCAL_RUNTIME', '0')
    if value not in {'0', '1'}:
        raise ValueError('MDLM_SCORING_LOCAL_RUNTIME must be 0 or 1')
    return value == '1'


def _private_directory(path):
    path = Path(path).absolute()
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = path.lstat()
    if (not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid()
            or stat.S_IMODE(info.st_mode) & 0o077):
        raise ValueError('Scorer cache must be a private, owned directory, not a symlink: '+str(path))
    return path


def _tree(root, destination, files, exclude=()):
    root = Path(root)
    for folder, dirs, names in os.walk(root, followlinks=False):
        dirs[:] = sorted(d for d in dirs if d not in exclude and not (Path(folder)/d).is_symlink())
        for name in sorted(names):
            source = Path(folder)/name
            if source.is_file():
                key = (Path(destination)/source.relative_to(root)).as_posix()
                files[key] = source.resolve()


def _dependencies(paths):
    """Resolve trusted extension dependencies using the same original rpaths."""
    result = {}
    for path in paths:
        proc = subprocess.run(['ldd', str(path)], capture_output=True, text=True, timeout=30,
                              env={'PATH': os.defpath, 'LANG': 'C'})
        if 'not found' in proc.stdout:
            raise RuntimeError('Unresolved original scorer dependency: '+proc.stdout)
        if proc.returncode and 'not a dynamic executable' not in proc.stderr+proc.stdout:
            raise RuntimeError('Cannot inspect scorer dependencies: '+proc.stderr)
        for line in proc.stdout.splitlines():
            match = re.search(r'(?:=>\s*)?(/\S+)\s+\(', line)
            if match:
                source = Path(match.group(1)).resolve()
                # System libraries remain at the same absolute paths on this
                # node. Copy dependencies from conda/wheels into local lib.
                if not str(source).startswith(('/usr/lib/', '/lib/')):
                    name = Path(match.group(1)).name
                    if name in result and file_hash(result[name]) != file_hash(source):
                        raise RuntimeError('Conflicting scorer library basename: '+name)
                    result[name] = source
    return result


def _inventory(python, scorer):
    env = {'PATH': os.defpath, 'LANG': 'C.UTF-8', 'OPENBLAS_NUM_THREADS': '1',
           'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'PYTHONNOUSERSITE': '1'}
    proc = subprocess.run([python, '-B', '-s', '-c', _INFO], capture_output=True,
                          text=True, check=True, timeout=120, env=env, cwd='/tmp')
    info = json.loads(proc.stdout)
    if os.name != 'posix' or not Path('/proc/self').exists():
        raise RuntimeError('Local Landlock scorer runtime requires Linux')
    version = '.'.join(map(str, info['version']))
    files = {'bin/python'+version: Path(python).resolve()}
    _tree(info['stdlib'], 'lib/python'+version, files,
          exclude=('site-packages', '__pycache__', 'test', 'tests', 'idlelib', 'tkinter', 'ensurepip'))
    numpy = Path(info['numpy_file']).parent
    _tree(numpy, 'site-packages/numpy', files, exclude=('__pycache__', 'tests'))
    if (numpy.parent/'numpy.libs').is_dir():
        _tree(numpy.parent/'numpy.libs', 'site-packages/numpy.libs', files)
    archive = Path(info['base_prefix'])/'lib'/('python'+version.replace('.', '')+'.zip')
    if archive.exists():
        files['lib/'+archive.name] = archive.resolve()
    for name in POLICY_FILES:
        files['src/adaptive_text/'+name] = Path(__file__).with_name(name).resolve()
    files['official_scorer.py'] = Path(scorer).resolve()
    binaries = [source for key, source in files.items() if key.startswith('bin/') or '.so' in source.name]
    for name, source in _dependencies(binaries).items():
        files['lib/'+name] = source
    hashes = {key: file_hash(source) for key, source in sorted(files.items())}
    identity = {'format': 1, 'python': str(Path(python).resolve()), 'scorer': str(Path(scorer).resolve()),
                'info': info, 'files': hashes, 'builder_sha256': file_hash(__file__)}
    return identity, files


def _copy_checked(source, target, expected):
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    if file_hash(target) != expected:
        raise RuntimeError('Scorer source changed while copying: '+str(source))
    target.chmod(0o500 if target.parent.name == 'bin' else 0o400)


def _verify(directory, identity):
    directory = Path(directory)
    if directory.is_symlink() or not directory.is_dir():
        raise RuntimeError('Invalid scorer cache directory')
    if read_json(directory/'manifest.json') != identity:
        raise RuntimeError('Scorer runtime manifest mismatch')
    for name, digest in identity['files'].items():
        path = directory/name
        if path.is_symlink() or not path.is_file() or file_hash(path) != digest:
            raise RuntimeError('Scorer runtime checksum mismatch: '+name)
    wrapper = directory/'python'
    if wrapper.is_symlink() or wrapper.read_text() != _wrapper(directory, identity['info']['version']):
        raise RuntimeError('Scorer runtime launcher mismatch')


def _wrapper(directory, version):
    quote = lambda path: shlex.quote(str(path))
    executable = directory/'bin'/('python'+'.'.join(map(str, version)))
    return ('#!/bin/sh\nexport PYTHONHOME='+quote(directory)+'\n'
            'export PYTHONPATH='+quote(str(directory/'src')+os.pathsep+str(directory/'site-packages'))+'\n'
            'export LD_LIBRARY_PATH='+quote(directory/'lib')+'\n'
            'cd '+quote(directory)+' || exit 70\n'
            'exec '+quote(executable)+' -S "$@"\n')


class _SourceOnlyLoader(importlib.machinery.SourceFileLoader):
    # Ignore all .pyc files: only SHA-verified source may become parent code.
    def get_code(self, fullname):
        return self.source_to_code(self.get_data(self.path), self.path)


class LocalRuntime:
    def __init__(self, directory, identity):
        self.directory = Path(directory)
        self.metadata = {'mode': 'verified-node-local', 'path': str(directory),
            'manifest_sha256': file_hash(self.directory/'manifest.json'),
            'python_version': identity['info']['python_version'],
            'numpy_version': identity['info']['numpy_version'],
            'files': len(identity['files']), 'builder_sha256': identity['builder_sha256']}
        # The watchdog resolves its own __file__ on every completion. Load the
        # byte-identical local copy once, avoiding NFS stat/readlink calls in
        # that hot path too. This imports trusted, verified watchdog code;
        # completion text still reaches only the confined child via stdin.
        path = self.directory/'src/adaptive_text/sandbox_client.py'
        loader = _SourceOnlyLoader('adaptive_text._local_sandbox_watchdog', str(path))
        spec = importlib.util.spec_from_loader(loader.name, loader)
        self._client = importlib.util.module_from_spec(spec)
        loader.exec_module(self._client)

    def run(self, scoring, request, scorer=None, probe=False):
        local = deepcopy(scoring)
        local['python'] = str(self.directory/'python')
        return self._client.run(local, request, self.directory/'official_scorer.py', probe=probe)


@lru_cache(maxsize=8)
def _prepare(python, scorer, cache):
    identity, files = _inventory(python, scorer)
    base = _private_directory(cache)
    directory = base/fingerprint(identity)
    with (base/'build.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not directory.exists():
            print('Preparing verified node-local scorer runtime: '+str(directory), flush=True)
            staging = Path(tempfile.mkdtemp(prefix='.build-', dir=base))
            try:
                for name, source in files.items():
                    _copy_checked(source, staging/name, identity['files'][name])
                # The wrapper uses the final location, never the staging path.
                (staging/'python').write_text(_wrapper(directory, identity['info']['version']))
                (staging/'python').chmod(0o500)
                atomic_json(staging/'manifest.json', identity)
                os.rename(staging, directory)
            finally:
                if staging.exists():
                    shutil.rmtree(staging)  # only our unique private /tmp build
        _verify(directory, identity)  # a corrupt cache is an error, never a fallback
    runtime = LocalRuntime(directory, identity)
    proc = subprocess.run([str(directory/'python'), '-B', '-s', '-c', _INFO],
                          capture_output=True, text=True, check=True, timeout=60,
                          env={'PATH': os.defpath, 'LANG': 'C.UTF-8', 'OPENBLAS_NUM_THREADS': '1',
                               'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'})
    actual = json.loads(proc.stdout)
    for key in ['python_version', 'version', 'numpy_version']:
        if actual[key] != identity['info'][key]:
            raise RuntimeError('Relocated scorer differs in '+key)
    return runtime


def get(scoring, scorer):
    if not enabled():
        return None
    cache = os.environ.get('MDLM_SCORING_RUNTIME_DIR', '/tmp/adaptive-text-scorer-'+str(os.getuid()))
    # Build once before the first completion, including under concurrent calls.
    with _LOCK:
        return _prepare(str(Path(scoring['python']).absolute()), str(Path(scorer).absolute()), cache)


def run(cfg, request, scorer=None, probe=False):
    from .sandbox_client import run as original
    from .scoring import scorer_path
    if not enabled():
        return original(cfg['scoring'], request, scorer=scorer, probe=probe)
    runtime = get(cfg['scoring'], scorer if scorer is not None else scorer_path(cfg))
    return runtime.run(cfg['scoring'], request, scorer=scorer, probe=probe)
