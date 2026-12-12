"""Regenerate the current native source closure from exact Git and reference wheel.

Qualification only; never install, download, train or publish. Changing the lock
also requires updating the product cohort's bound identity and fresh review.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tomllib
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
COMMIT = 'e61aea24da8bbc427b04c779f0d628afd45303ed'
PREFIX = 'packages/particle-sliders-core/'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--core-repo', type=Path, required=True)
    parser.add_argument('--core-wheel', type=Path, required=True)
    args = parser.parse_args(argv)
    def git(*items):
        return subprocess.check_output(['git', '-C', str(args.core_repo), *items])
    closure = {}
    for name in git('ls-tree', '-r', '--name-only', COMMIT, PREFIX + 'src').decode().splitlines():
        relative = name.removeprefix(PREFIX + 'src/')
        if relative.split('/')[0] in ('particle_sliders', 'concept_slider_core'):
            closure[relative] = hashlib.sha256(git('show', COMMIT + ':' + name)).hexdigest()
    with ZipFile(args.core_wheel) as archive:
        packaged = {name: hashlib.sha256(archive.read(name)).hexdigest() for name in archive.namelist()
                    if name.startswith(('particle_sliders/', 'concept_slider_core/')) and not name.endswith('/')}
    if not packaged or any(closure.get(name) != digest for name, digest in packaged.items()):
        raise SystemExit('built core wheel contains sources outside the verified Git tree')
    expected = set(json.loads((ROOT / 'profiles/native-candidate.lock.json').read_text())['source_sha256'])
    if set(packaged) != expected:
        raise SystemExit('built core wheel inventory changed; review its packaging first')
    pyproject = git('show', COMMIT + ':' + PREFIX + 'pyproject.toml')
    metadata = tomllib.loads(pyproject.decode())['project']
    path = ROOT / 'profiles/native-candidate.lock.json'
    lock = json.loads(path.read_text())
    # The current core gets its backend via HyperGAN. Bind that exact
    # dependency edge, then verify the release embedded in the wheel.
    host = 'hypergan[components] @ git+https://github.com/HyperGAN/HyperGAN.git@' + lock['hypergan_commit']
    with ZipFile(args.core_wheel) as archive:
        release = json.loads(archive.read('particle_sliders/engine_release.json'))
    if (host not in metadata['dependencies']
            or release['version'] != lock['particlegan_version']
            or release['wheel_sha256'] != lock['particlegan_wheel_sha256']):
        raise SystemExit('core backend differs from the selected native cohort')
    lock.update(commit=COMMIT, version=metadata['version'],
                shared_wheel_sha256=hashlib.sha256(args.core_wheel.read_bytes()).hexdigest(),
                source_sha256=dict(sorted(packaged.items())),
                source_roots=['concept_slider_core', 'particle_sliders'],
                source_closure_schema='recursive-package-files-v1',
                core_git_tree=git('rev-parse', COMMIT + '^{tree}').decode().strip(),
                core_pyproject_sha256=hashlib.sha256(pyproject).hexdigest())
    path.write_text(json.dumps(lock, indent=2) + '\n')
    print(json.dumps(dict(commit=COMMIT, files=len(closure), lock_sha256=hashlib.sha256(path.read_bytes()).hexdigest())))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
