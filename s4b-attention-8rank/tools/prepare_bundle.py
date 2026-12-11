"""Seal the relocation dependencies next to the existing S4b attention snapshots."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile


def read_json(path):
    return json.loads(path.read_bytes())


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def checked_copy(source, target, expected=None):
    digest = sha256(source)
    if expected is not None and digest != expected:
        raise ValueError(f'Hash mismatch for {source}: {digest} != {expected}')
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    return digest


def seal(bundle):
    runtime = bundle / 'runtime'
    destination = runtime / 'standalone'
    if destination.exists():
        raise FileExistsError(f'Portable package already exists at {destination}')
    cases = read_json(bundle / 'case-manifest.json')
    external = read_json(bundle / 'delivery/external-controls.json')
    original = read_json(runtime / 'controls/suite-plan.json')
    flash = dict(original['flashmla_r20'])
    three = dict(original['three'])
    plugins = {name: original['plugins'][name] for name in ('FLASHMLA-R20', 'DG-THREE')}
    with tempfile.TemporaryDirectory(prefix='.seal-', dir=runtime) as work:
        stage = Path(work) / 'standalone'
        stage.mkdir()
        copied = {}
        environment = {}

        def copy(source, relative, expected=None):
            digest = checked_copy(Path(source), stage / relative, expected)
            copied[relative] = digest

        for item in external:
            relative = f"settings/{item['environment']}"
            if item['environment'] in ('SCNET_F1_CONTROL', 'SCNET_F25_CONTROL'):
                # These controls are opened by the import overlay. Their live
                # counters refer to MoE calls outside MQALayer.forward.
                path = stage/relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(bytes(4096))
                copied[relative] = sha256(path)
            else:
                copy(item['path'], relative, item['sha256'])
            environment[item['environment']] = relative

        # These files were present in the capture image. Use the captured
        # WoA solver plans by default and make the recorded topology optional.
        copy('/opt/dtk/gemm_asm_gfx936_80cu_20261111/wo_a_algo.json', 'settings/wo_a_algo.json')
        copy('/usr/local/built-in-508-topo-input-tj-default.xml', 'settings/capture-topology.xml')
        environment['SGLANG_DSV41_INT8_BLASLT_ALGO_CONFIG'] = 'settings/wo_a_algo.json'

        for descriptor in plugins.values():
            name = descriptor['file']
            copy(runtime/'controls/plugins'/name, f'plugins/{name}', descriptor['sha256'])
        copy(runtime/'controls/suite-control.bin', 'suite-control.bin')
        copy(Path(three['dir'])/'score.so', 'dg-three/score.so', three['hash']['score.so'])
        copy(Path(three['mhc_dir'])/three['mhc'], f"dg-three/{three['mhc']}", three['hash'][three['mhc']])

        original_library = runtime/'flashmla/candidate.so'
        if sha256(original_library) != flash['library_sha256']:
            raise ValueError('Captured FlashMLA binary hash mismatch')
        # The worker installs only the standalone attention and score hooks.
        # Training, MoE installation, request audits, and service controls
        # are outside this replay boundary.
        flash.pop('parent_plan', None)
        flash.update(library='runtime/flashmla/candidate.so', install_ack=None,
                     library_ack=None, witness=None, allow_library_load=False)
        for key in ('mhc_parent', 'mhc_dir', 'out'):
            three.pop(key, None)
        three['dir'] = 'dg-three'
        plan = {'plugins': plugins, 'flashmla_r20': flash, 'three': three}
        (stage/'plan.json').write_text(json.dumps(plan, indent=2)+'\n')
        copied['plan.json'] = sha256(stage/'plan.json')

        # Check every capture for paths that this portable layout cannot supply.
        redirected = {'SCNET_FIVE_REQUESTS', 'SCNET_SUBCHAIN_ROOT'}
        removed = {'SCNET_SEVEN_ROOT', 'SCNET_C1_ROUTE_DIR', 'NCCL_TOPO_FILE'}
        runtime_paths = {'HIP_PATH'}
        expected_paths = set(environment) | redirected | removed | runtime_paths
        for row in cases['rows']:
            for rank in row['ranks']:
                folder = bundle/rank['path']
                metadata = read_json(folder/'metadata.json')
                for name, info in rank['files'].items():
                    if (folder/name).stat().st_size != info['bytes']:
                        raise ValueError(f'Snapshot file size mismatch: {folder/name}')
                unknown = {key for key, value in metadata['environment'].items()
                           if value.startswith('/') and key not in expected_paths}
                if unknown:
                    raise ValueError(f'Unknown captured path settings in {folder}: {sorted(unknown)}')

        manifest = {'schema': 1, 'cases': cases['cases'], 'rank_shards': cases['rank_shards'],
                    'case_manifest_sha256': sha256(bundle/'case-manifest.json'),
                    'files': copied, 'environment': environment}
        (stage/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
        os.rename(stage, destination)
    print(json.dumps({'bundle': str(bundle), 'standalone_files': len(copied),
                      'cases': cases['cases'], 'rank_shards': cases['rank_shards'],
                      'manifest_sha256': sha256(destination/'manifest.json')}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle', type=Path)
    seal(parser.parse_args().bundle.resolve(strict=True))
