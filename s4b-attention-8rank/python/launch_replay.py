"""Launch the captured CP8 attention chain with private, relocatable controls."""

import argparse
import hashlib
from importlib.util import find_spec
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from stage_chain_runtime import stage_chain_runtime


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def bundle_path(root, name):
    relative = Path(name)
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError(f'Expected a bundle-relative path: {name}')
    path = (root / relative).resolve(strict=True)
    if not path.is_relative_to(root):
        raise ValueError(f'Path escapes the bundle: {name}')
    return path


def verified_layout(bundle):
    for relative in ('cases', 'blobs', 'runtime/vendor/sglang', 'runtime/overlay-p', 'fixtures'):
        if not bundle_path(bundle, relative).is_dir():
            raise ValueError(f'Missing bundle directory: {relative}')
    portable = bundle_path(bundle, 'runtime/standalone')
    manifest = read_json(portable / 'manifest.json')
    if manifest['schema'] != 1:
        raise ValueError('Unsupported standalone manifest version')
    case_manifest = bundle_path(bundle, 'case-manifest.json')
    if sha256(case_manifest) != manifest['case_manifest_sha256']:
        raise ValueError('Case manifest does not match the portable bundle')
    for relative, expected in manifest['files'].items():
        if sha256(bundle_path(portable, relative)) != expected:
            raise ValueError(f'Portable file hash mismatch: {relative}')
    return portable, manifest


def check_case_layout(bundle, manifest, selected):
    cases = read_json(bundle/'case-manifest.json')['rows']
    if len(cases) != manifest['cases']:
        raise ValueError('Unexpected case count in the bundle')
    checked = 0
    for row in cases:
        name = f"length-{row['length']}-v6/layer{row['layer']}"
        if selected is not None and name != selected:
            continue
        ranks = row['ranks']
        if sorted(r['rank'] for r in ranks) != list(range(8)):
            raise ValueError(f'{name} does not contain eight paired rank snapshots')
        for rank in ranks:
            expected_path = f"cases/{name}/rank{rank['rank']}"
            if rank['path'] != expected_path:
                raise ValueError(f'Unexpected snapshot directory for {expected_path}')
            folder = bundle_path(bundle, expected_path)
            for file in ('input.pkl', 'runtime.pkl', 'metadata.json', 'expected.pt', 'expected_state.pkl'):
                path = bundle_path(folder, file)
                if path.stat().st_size != rank['files'][file]['bytes']:
                    raise ValueError(f'Snapshot file size mismatch: {expected_path}/{file}')
        checked += 1
    if not checked:
        raise ValueError(f'Case {selected!r} is not listed in case-manifest.json')
    return checked


def write_controls(work, bundle, portable, manifest, library, digest, capture_topology, custom_library):
    # The overlay opens these mmaps with r+b. Use a fresh copy per invocation,
    # so separate users/runs can mount the same bundle read-only.
    controls = work/'controls'
    controls.mkdir()
    shutil.copytree(portable/'plugins', controls/'plugins')
    shutil.copytree(portable/'settings', controls/'settings')
    shutil.copyfile(portable/'suite-control.bin', controls/'suite-control.bin')
    environment = {name: str(bundle_path(controls, relative))
                   for name, relative in manifest['environment'].items()}
    environment['SCNET_SUBCHAIN_ROOT'] = str(controls)
    # Request metadata is never looked up by the selected MQALayer cases.
    environment['SCNET_FIVE_REQUESTS'] = str(bundle/'fixtures')
    if capture_topology:
        environment['NCCL_TOPO_FILE'] = str(controls/'settings/capture-topology.xml')
    plan = read_json(portable/'plan.json')
    plan['flashmla_r20'].update(library=str(library), library_sha256=digest)
    if custom_library:
        plan['flashmla_r20']['source_revision'] = 'local-sha256:'+digest
    plan['three'].update(dir=str(portable/'dg-three'), mhc_dir=str(portable/'dg-three'))
    (controls/'suite-plan.json').write_text(json.dumps(plan, indent=2)+'\n', encoding='utf-8')
    (work/'environment.json').write_text(json.dumps(environment)+'\n', encoding='utf-8')


def visible_devices(environment):
    # HIP/CUDA masks apply after ROCR enumeration. Keep the allocation's
    # device ordering when each worker is pinned to its own device.
    rocr = environment.get('ROCR_VISIBLE_DEVICES')
    hip = environment.get('HIP_VISIBLE_DEVICES', environment.get('CUDA_VISIBLE_DEVICES'))
    if rocr is not None:
        devices = rocr.split(',')
        if hip is not None:
            indices = [int(index) for index in hip.split(',')]
            if any(index < 0 or index >= len(devices) for index in indices):
                raise ValueError('HIP/CUDA device mask is invalid within the ROCR device mask')
            devices = [devices[index] for index in indices]
    elif hip is not None:
        devices = hip.split(',')
    else:
        devices = [str(i) for i in range(8)]
    if len(devices) != 8 or len(set(devices)) != 8 or not all(devices):
        raise ValueError('Replay requires eight unique DCU devices in the allocation')
    return devices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle', type=Path, help='Root of the standalone runtime and real-case bundle')
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--case', default='length-4096-v6/layer0')
    selection.add_argument('--suite', action='store_true')
    parser.add_argument('--warmup', type=int, default=0)
    parser.add_argument('--repeats', type=int, default=1)
    parser.add_argument('--output', default='prototype-replay')
    parser.add_argument('--flashmla-library', type=Path, help='Compatible .so built with this branch')
    parser.add_argument('--indexer-score-library', type=Path,
                        help='Optional compatible dg_hist_score shared library')
    parser.add_argument('--capture-topology', action='store_true', help='Use the archived RCCL topology XML')
    parser.add_argument('--check-only', action='store_true', help='Check bundle files without importing Torch')
    args = parser.parse_args()
    if args.warmup < 0 or args.repeats < 1:
        parser.error('warmup must be nonnegative and repeats must be positive')
    if Path(args.output).name != args.output or args.output in ('', '.', '..'):
        parser.error('output must be a single new run name')

    root = Path(__file__).resolve().parents[1]
    bundle = args.bundle.resolve(strict=True)
    portable, manifest = verified_layout(bundle)
    checked = check_case_layout(bundle, manifest, None if args.suite else args.case)
    captured = read_json(portable/'plan.json')['flashmla_r20']
    library = (args.flashmla_library.resolve(strict=True) if args.flashmla_library else
               bundle_path(bundle, captured['library']))
    digest = sha256(library)
    if args.flashmla_library is None and digest != captured['library_sha256']:
        raise ValueError('Bundle FlashMLA library differs from the captured version')
    print(json.dumps({'bundle': str(bundle), 'cases': checked, 'rank_shards': checked * 8,
                      'flashmla_library': str(library), 'flashmla_sha256': digest}), flush=True)
    result_root = Path(os.environ.get('RESULT_ROOT', root/'results')).resolve()
    environment = dict(os.environ)
    with TemporaryDirectory(prefix='flashmla-cp8-') as directory:
        work = Path(directory).resolve()
        write_controls(work, bundle, portable, manifest, library, digest,
                       args.capture_topology, args.flashmla_library is not None)
        if args.indexer_score_library:
            score = args.indexer_score_library.resolve(strict=True)
            score_dir = work/'dg-three'
            score_dir.mkdir()
            target = score_dir/'score.so'
            shutil.copyfile(score, target)
            plan_path = work/'controls/suite-plan.json'
            plan = read_json(plan_path)
            plan['three']['dir'] = str(score_dir)
            plan['three']['hash']['score.so'] = sha256(target)
            plan_path.write_text(json.dumps(plan, indent=2)+'\n', encoding='utf-8')
        identity = stage_chain_runtime(bundle, work, root/'chain_source')
        print('CHAIN_SOURCE', json.dumps(identity), flush=True)
        if args.check_only:
            return 0
        if (result_root/args.output).exists():
            raise FileExistsError(f'Use a new output name: {result_root/args.output}')
        environment['FLASHMLA_REPLAY_DEVICES'] = ','.join(visible_devices(environment))
        environment['FLASHMLA_REPLAY_ENV_FILE'] = str(work/'environment.json')
        environment.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
        # The DTK image's first AITER import may populate a shared JIT cache.
        # Do it in one process before the eight workers can race on it.
        if find_spec('aiter') is not None:
            subprocess.run([sys.executable, '-c', 'import aiter'], env=environment, check=True)
        launch = [sys.executable, '-m', 'torch.distributed.run', '--nnodes=1', '--nproc-per-node=8',
                  '--master-addr=127.0.0.1', '--master-port='+environment.get('MASTER_PORT', '29916'),
                  str(root/'python/replay_suite_v7.py'), '--repository', str(bundle),
                  '--result-root', str(result_root), '--output', args.output,
                  '--warmup', str(args.warmup), '--repeats', str(args.repeats)]
        launch.extend(['--suite'] if args.suite else ['--case', args.case])
        return subprocess.call(launch, env=environment)


if __name__ == '__main__':
    sys.exit(main())
