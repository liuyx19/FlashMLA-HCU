"""Assemble the replay runtime with this checkout's editable attention code."""

import hashlib
import json
import shutil
from pathlib import Path


def stage_chain_runtime(bundle, work, chain):
    manifest = json.loads((chain/'manifest.json').read_bytes())
    if manifest['schema'] != 1:
        raise ValueError('Unsupported attention source manifest')
    files = manifest['files']
    required = {
        'sglang/srt/models/deepseek_v4.py',
        'sglang/srt/layers/attention/deepseek_v4_backend.py',
        'sglang/srt/layers/attention/dsv4/compressor.py',
        'sglang/srt/layers/attention/dsv4/indexer.py',
        'sglang/srt/mem_cache/cp_cache_layer_split/deepseek_v4_pool.py',
        'sglang/srt/layers/linear.py',
        'sglang/kernels/ops/gemm/dsv41_int8.py',
        'overlay/subchain_entry.py',
        'overlay/r14_attention_live_entry.py',
    }
    missing = required - files.keys()
    if missing:
        raise ValueError(f'Incomplete chain source checkout: {sorted(missing)}')

    # Keep package and file layout identical for pickle and the retained
    # import transforms. JIT paths computed from __file__ then see the
    # staged headers as well as compiled dependencies from the bundle.
    vendor = work/'vendor'
    overlay = work/'overlay'
    controls = work/'controls'
    ignored = shutil.ignore_patterns('__pycache__', '*.pyc')
    shutil.copytree(bundle/'runtime/vendor/sglang', vendor/'sglang', ignore=ignored)
    shutil.copytree(bundle/'runtime/overlay-p', overlay, ignore=ignored)
    routes = {'sglang': vendor/'sglang', 'overlay': overlay,
              'plugins': controls/'plugins'}
    plan_path = controls/'suite-plan.json'
    plan = json.loads(plan_path.read_bytes())
    plugins = {p['file']: p for p in plan['plugins'].values()}
    if set(plugins) != {name.split('/', 1)[1] for name in files if name.startswith('plugins/')}:
        raise ValueError('Checkout plugins do not match this data bundle')

    edited = []
    digests = {}
    for name, baseline in sorted(files.items()):
        family, relative = name.split('/', 1)
        path = Path(relative)
        if path.is_absolute() or '..' in path.parts:
            raise ValueError(f'Invalid chain path: {name}')
        if family == 'native':
            continue  # Native reference source is compiled separately.
        raw = (chain/name).read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        digests[name] = digest
        if digest != baseline['sha256']:
            edited.append(name)
        target = routes[family]/path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
        if family == 'plugins':
            plugins[relative]['sha256'] = digest
    plan_path.write_text(json.dumps(plan, indent=2)+'\n', encoding='utf-8')

    source_sha = hashlib.sha256(json.dumps(digests, sort_keys=True).encode()).hexdigest()
    identity = {'files': len(digests), 'sha256': source_sha, 'edited': edited}
    (work/'chain-source-identity.json').write_text(json.dumps(identity, indent=2)+'\n', encoding='utf-8')
    return identity


def require_chain_module(obj, staged_vendor):
    """Fail if a restored model or backend imports from another installation."""
    import sys

    module = sys.modules[type(obj).__module__]
    path = Path(module.__file__).resolve()
    if not path.is_relative_to(staged_vendor):
        raise RuntimeError(f'Replay loaded {module.__name__} from outside the staged checkout: {path}')
    return module.__name__
