"""CPU check that this product imports the pinned winning-formulation stamp."""

import json
import hashlib
import subprocess
import sys
from importlib.metadata import distribution
from pathlib import Path

import pytest

from importlib.metadata import version

from particle_sliders import gmix_formulation, joint2

from comfy_ming import MingParticleSlider
from ming.constants import PAIRED_PG_RELEASES
from ming.surfaces import (
    BASE_MODEL_ID,
    HUB_MODEL_ID,
    HUB_PUBLISHED,
    stamp,
)

ROOT = Path(__file__).resolve().parents[1]
# ParticleGAN 0.16.2/0.18.1 route train/infer/Comfy to the paired joint2 game;
# the gmix metadata scaffold answers on other releases.
PAIRED = version("particlegan") in PAIRED_PG_RELEASES
CORE_LOCK = json.loads((ROOT / "core.lock.json").read_text())
PIN = (
    "particle-sliders-core @ git+https://github.com/HyperGAN/particle-sliders.git"
    f"@{CORE_LOCK['commit']}"
    "#subdirectory=packages/particle-sliders-core"
)


def test_requirements_pin_the_shared_core():
    text = (ROOT / "requirements.txt").read_text()
    assert PIN in text
    assert "ParticleGAN.git" not in text
    assert "mikkel/sliders-conceptmod" not in text


def test_import_stamp_from_the_installed_package():
    # Core 0.18.1's winning_formulation() is joint2; the scaffold stamp is the
    # core's gmix_formulation(), which builds a fresh stamp on every call.
    loaded = gmix_formulation()
    stamped = stamp()
    assert type(stamped) is type(loaded) and stamped.as_dict() == loaded.as_dict()
    assert loaded.architecture_id == "gmix"
    assert loaded.formulation_id == "particle-gmix-1600-v2-raw"
    # Core 0.18.1 marks only its current (joint2) overlay provisional.
    assert loaded.formulation_provisional is False
    assert loaded.spec["critic"] == "gmix"
    loaded.require(loaded.as_dict())
    origin = Path(gmix_formulation.__code__.co_filename).resolve()
    installed = distribution("particle-sliders-core")
    assert origin == Path(installed.locate_file("particle_sliders/formulation.py")).resolve()
    assert "site-packages" in origin.parts
    assert installed.version == CORE_LOCK["version"]
    assert distribution("particlegan").version == CORE_LOCK["particlegan_version"]


def test_hub_placeholder_is_unpublished():
    assert BASE_MODEL_ID == "inclusionAI/Ming-Image-0.1-Design-Layer"
    assert HUB_MODEL_ID == "ntc-ai/ming-particle-sliders"
    assert HUB_PUBLISHED is False
    readme = (ROOT / "README.md").read_text()
    formulation = (ROOT / "FORMULATION.md").read_text()
    assert HUB_MODEL_ID in readme
    assert "not published" in readme.lower()
    assert "winning_formulation()" in formulation


def test_installed_core_matches_locked_source_identity():
    # Multiple candidate wheels share version 0.6.0. Version checks alone
    # must not qualify a superseded wheel or an editable source checkout.
    installed = distribution("particle-sliders-core")
    direct_url = json.loads(installed.read_text("direct_url.json"))
    if "vcs_info" in direct_url:
        assert direct_url["vcs_info"]["commit_id"] == CORE_LOCK["commit"]
    else:
        assert direct_url["archive_info"]["hashes"]["sha256"] == CORE_LOCK["shared_wheel_sha256"]
    for name, expected in CORE_LOCK["source_sha256"].items():
        assert hashlib.sha256(Path(installed.locate_file(name)).read_bytes()).hexdigest() == expected


def test_comfy_node_refuses_unpublished_weights():
    node = MingParticleSlider()
    try:
        node.load(model=object(), adapter_name="missing", strength=1.0)
    except RuntimeError as exc:
        message = str(exc)
    else:
        raise AssertionError("unpublished Hub weights must not load")
    assert HUB_MODEL_ID in message
    from importlib.metadata import version
    expected = "particle-joint2-r16-v1" if version("particlegan") in ("0.16.2", "0.17.0", "0.18.0", "0.18.1") else "gmix"
    assert expected in message


def test_train_and_infer_dry_run_import_the_stamp():
    for script in ("scripts/train_ming.py", "scripts/infer_ming.py"):
        completed = subprocess.run(
            [sys.executable, script, "--dry-run"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        if PAIRED:
            assert completed.stdout == json.dumps(joint2.geometry(), sort_keys=True) + "\n"
            assert '"formulation": "particle-joint2-r16-v1"' in completed.stdout
            continue
        assert "architecture_id=gmix" in completed.stdout
        assert "formulation_id=particle-gmix-1600-v2" in completed.stdout
        assert f"hub={HUB_MODEL_ID}" in completed.stdout
        assert "hub_published=False" in completed.stdout
        assert "execution=scaffold-only" in completed.stdout


@pytest.mark.parametrize("module", ["ming.train", "ming.infer"])
def test_module_entrypoints_check_metadata_and_refuse_live_execution(module):
    checked = subprocess.run(
        [sys.executable, "-m", module, "--dry-run"],
        cwd=ROOT, capture_output=True, text=True,
    )
    assert checked.returncode == 0, checked.stderr
    if PAIRED:
        assert checked.stdout == json.dumps(joint2.geometry(), sort_keys=True) + "\n"
    else:
        assert "execution=scaffold-only" in checked.stdout
    refused = subprocess.run(
        [sys.executable, "-m", module], cwd=ROOT, capture_output=True, text=True,
    )
    assert refused.returncode != 0
    if PAIRED:
        assert "--config" in refused.stderr and "are required" in refused.stderr
    else:
        assert "is not wired" in refused.stderr


def test_all_surfaces_validate_the_shared_stamp(monkeypatch, capsys):
    from ming import infer, surfaces, train

    if PAIRED:
        # Paired releases answer every surface from the core joint2 profile.
        train.main(["--dry-run"])
        infer.main(["--dry-run"])
        assert capsys.readouterr().out == (json.dumps(joint2.geometry(), sort_keys=True) + "\n") * 2
        with pytest.raises(RuntimeError, match="not published") as refused:
            MingParticleSlider().load(object(), "missing", 1.0)
        assert f"architecture_id={joint2.GENERATOR} formulation_id={joint2.PROFILE}" in str(refused.value)
        return
    loaded = gmix_formulation()
    validated = []

    class ObservedStamp:
        def __getattr__(self, name):
            return getattr(loaded, name)

        def require(self, recipe):
            validated.append(recipe)
            return loaded.require(recipe)

    monkeypatch.setattr(surfaces, "winning_formulation", ObservedStamp)
    train.main(["--dry-run"])
    infer.main(["--dry-run"])
    with pytest.raises(RuntimeError, match="not published"):
        MingParticleSlider().load(object(), "missing", 1.0)
    assert validated == [loaded.as_dict()] * 3


@pytest.mark.parametrize("strength", [float("nan"), float("inf"), -0.1, 1.1])
def test_comfy_rejects_invalid_strength(strength):
    with pytest.raises(ValueError, match="outside"):
        MingParticleSlider().load(object(), "missing", strength)


def test_hub_flag_alone_cannot_enable_unimplemented_comfy_execution(monkeypatch):
    import comfy_ming

    monkeypatch.setattr(comfy_ming, "HUB_PUBLISHED", True)
    with pytest.raises(RuntimeError, match="execution is not wired"):
        MingParticleSlider().load(object(), "missing", 1.0)


def test_comfy_loads_as_a_custom_node_package_from_outside_checkout(tmp_path):
    # Comfy loads custom-node directories as packages without adding each
    # directory to sys.path. A top-level `from ming` breaks that mode.
    probe = """
import importlib.util
import sys
from pathlib import Path
root = Path(sys.argv[1])
assert str(root) not in sys.path
spec = importlib.util.spec_from_file_location(
    'ming_custom_node', root / '__init__.py',
    submodule_search_locations=[str(root)],
)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
node = module.NODE_CLASS_MAPPINGS['MingParticleSlider']()
assert node.__class__.__module__ == 'ming_custom_node.comfy_ming'
try:
    node.load(object(), 'missing', 1.0)
except RuntimeError as exc:
    assert 'not published' in str(exc)
else:
    raise AssertionError('scaffold must refuse live adapter execution')
"""
    checked = subprocess.run(
        [sys.executable, "-I", "-c", probe, str(ROOT)],
        cwd=tmp_path, capture_output=True, text=True,
    )
    assert checked.returncode == 0, checked.stderr


def test_zero_comfy_strength_still_refuses_an_unimplemented_adapter():
    with pytest.raises(RuntimeError, match='not published'):
        MingParticleSlider().load(object(), 'missing', 0.)
