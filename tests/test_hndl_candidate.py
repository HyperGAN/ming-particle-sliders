"""Explicit candidate lane: real installed HyperGAN develop/HNDL graphs on CPU."""
from copy import deepcopy
from importlib.metadata import version

import pytest
import torch

from tests.test_native import fixture, row, equal, NATIVE, COHORT, PROFILE
MingHNDLCritic, build_hndl_game = NATIVE.MingHNDLCritic, NATIVE.build_hndl_game

pytestmark = pytest.mark.skipif(COHORT.product_identity()['namespace'] != 'ming_native',
                                reason='separate exact core0.18/PG0.18.0/HyperGAN/HNDL environment required')


def test_training_rejects_teacher_bank_with_only_neutral_responses():
    from dataclasses import replace

    _, _, adapter = fixture(profile=PROFILE)
    prepared = [adapter.prepare(row(offset)) for offset in (0., .3)]
    controls = [replace(item, target=item.neutral.clone()) for item in prepared]
    with pytest.raises(ValueError, match='teacher response different from its neutral'):
        build_hndl_game(adapter, controls, torch.ones(2, 1), total_steps=4)


def game():
    model, lora, adapter = fixture(profile=PROFILE)
    rows = [adapter.prepare(row(offset)) for offset in (0., .3)]
    conditions = torch.tensor([[0., .25], [.3, .25]])  # actual fixture embedding/time features
    return model, adapter, build_hndl_game(adapter, rows, conditions,
        total_steps=4, critic_width=4)


def test_explicit_learning_rates_bind_real_optimizers_and_resume():
    def configured(lr=.001):
        _,_,adapter=fixture(profile=PROFILE)
        rows=[adapter.prepare(row(offset)) for offset in (0.,.3)]
        conditions=torch.tensor([[0.,.25],[.3,.25]])
        return build_hndl_game(adapter,rows,conditions,total_steps=4,critic_width=4,
                               lr=lr,d_lr_mult=2.)
    current=configured()
    assert current.prior is None
    assert current.base_lrs[0] and set(current.base_lrs[0])=={.001}
    assert current.base_lrs[1] and set(current.base_lrs[1])=={.002}
    current.step()
    packet=deepcopy(current.state_dict())
    restored=configured()
    restored.load_state_dict(packet)
    equal(current.step(),restored.step())
    equal(current.state_dict(),restored.state_dict())
    with pytest.raises(ValueError,match='original pinned'):
        configured(.002).load_state_dict(packet)


@pytest.mark.parametrize('options', [dict(lr=0),dict(lr=True),dict(lr=float('nan')),
    dict(d_lr_mult=-1),dict(d_lr_mult=float('inf')),dict(prior_lr_mult=1.)])
def test_invalid_learning_rates_refuse_before_graph(options,monkeypatch):
    def forbidden(*args,**kwargs):raise AssertionError('must refuse before graph allocation')
    monkeypatch.setattr(NATIVE,'MingHNDLCritic',forbidden)
    with pytest.raises(ValueError,match='positive|particle bank'):
        NATIVE.build_hndl_game(None,[],None,total_steps=4,**options)


def test_real_hypergan_hndl_shared_game_step_restore_and_synthetic_header_corruption(monkeypatch):
    torch.set_num_threads(1)
    initial_rng = torch.get_rng_state().clone()
    model, adapter, current = game()
    assert torch.equal(initial_rng, torch.get_rng_state())
    base = deepcopy(model.state_dict())
    before = deepcopy(adapter.network.state_dict())
    critic_before = deepcopy(current.critic.state_dict())
    identity = current.critic.critic._identity
    assert identity['profile'] == 'hypergan-hndl-v2'
    assert identity['hypergan_commit'] == 'ea6e227fbe63b26b0129390d2589ea6ab1316ee7'
    assert identity['hndl_version'] == '0.10.0'
    def forbidden(*a, **kw):
        raise AssertionError('no MSE training fallback')
    monkeypatch.setattr(torch.nn.functional, 'mse_loss', forbidden)
    metrics = current.step()
    assert metrics['g_loss'] == pytest.approx(metrics['g_adv'] + metrics['prior_regularization'])
    assert metrics['d_loss'] == pytest.approx(metrics['d_adv'] + metrics['d_pen'])
    assert any(not torch.equal(v, adapter.network.state_dict()[k]) for k, v in before.items())
    assert any(not torch.equal(v, current.critic.state_dict()[k]) for k, v in critic_before.items())
    equal(base, model.state_dict())
    assert all(p.grad is None for p in model.parameters())
    packet = deepcopy(current.state_dict())
    _, _, restored = game()
    restored.load_state_dict(packet)
    equal(current.step(), restored.step())
    equal(current.state_dict(), restored.state_dict())
    unchanged = deepcopy(restored.state_dict())
    # Synthetic corruption only. The original cross-cohort packet evidence remains in the archived checkout.
    bad = deepcopy(packet)
    bad['config']['pg_version'] = '0.11.0'
    with pytest.raises(ValueError, match='original pinned'):
        restored.load_state_dict(bad)
    equal(unchanged, restored.state_dict())


def test_candidate_declares_its_own_namespace_and_refuses_public_profile():
    import importlib.util
    from importlib.resources import files
    assert importlib.util.find_spec('ming') is None
    assert COHORT.product_identity()['namespace'] == 'ming_native'
    assert not files('ming_native').joinpath('native-candidate.lock.json').is_file()
    assert not files('ming_native').joinpath('surfaces.py').is_file()
    with pytest.raises(ValueError, match='declares native-current-engine'):
        COHORT.require_cohort('public-current-engine')


def test_multiframe_field_is_refused_without_flattening():
    with pytest.raises(ValueError, match='one genuine latent frame'):
        MingHNDLCritic((1, 2, 3, 8, 8), 2)


@pytest.mark.parametrize('damage', ['hndl-version', 'hg-version', 'hg-origin', 'constraint'])
def test_candidate_checks_actual_hg_hndl_and_declared_constraints(monkeypatch, damage):
    from importlib.metadata import distribution
    cohort = COHORT
    class Changed:
        def __init__(self, name): self.actual = distribution(name); self.name = name
        @property
        def version(self):
            if (damage == 'hndl-version' and self.name == 'hndl' or
                    damage == 'hg-version' and self.name == 'hypergan'): return '0.0.0'
            return self.actual.version
        @property
        def requires(self):
            return ['torch>=999'] if damage == 'constraint' and self.name == 'hypergan' else self.actual.requires
        def read_text(self, name):
            return '{}' if damage == 'hg-origin' and self.name == 'hypergan' else self.actual.read_text(name)
        def locate_file(self, name): return self.actual.locate_file(name)
    monkeypatch.setattr(cohort, 'distribution', Changed)
    with pytest.raises(RuntimeError, match='HyperGAN|constraint|Git dependency'):
        cohort.require_cohort(PROFILE)


def test_candidate_checks_actual_hndl_source_closure(monkeypatch, tmp_path):
    import hndl
    require_cohort = COHORT.require_cohort
    fake = tmp_path / '__init__.py'
    fake.write_text('# modified same-version HNDL implementation\n')
    monkeypatch.setattr(hndl, '__file__', str(fake))
    with pytest.raises(COHORT.CohortError, match='HNDL source closure'):
        require_cohort(PROFILE)


@pytest.mark.parametrize('damage', ['list', 'nan', 'rows', 'requires-grad', 'integer', 'rank'])
def test_invalid_game_conditions_refuse_before_graph_allocation(monkeypatch, damage):
    native = NATIVE
    _, _, adapter = fixture(profile=PROFILE)
    rows = [adapter.prepare(row(o)) for o in (0., .3)]
    conditions = torch.ones(2, 2)
    if damage == 'list': conditions = [[1., 1.], [1., 1.]]
    elif damage == 'nan': conditions[0, 0] = float('nan')
    elif damage == 'rows': conditions = conditions[:1]
    elif damage == 'requires-grad': conditions.requires_grad_(True)
    elif damage == 'integer': conditions = conditions.long()
    else: conditions = conditions.flatten()
    def forbidden(*a, **kw): raise AssertionError('critic must not allocate')
    monkeypatch.setattr(native, 'MingHNDLCritic', forbidden)
    with pytest.raises(ValueError, match='finite frozen FP32'):
        build_hndl_game(adapter, rows, conditions, total_steps=4)


def test_candidate_wheel_metadata_matches_its_runtime():
    from importlib.metadata import distribution
    from packaging.requirements import Requirement
    product = distribution('ming-particle-sliders-native')
    assert product.version == '0.2.0.dev3'
    assert not list(product.entry_points)
    requirements = {r.name: r for r in map(Requirement, product.requires) if r.marker is None}
    assert requirements['particle-sliders-core'].url == (
        'git+https://github.com/HyperGAN/particle-sliders.git@'
        '9700a8efb031fb0f52380578ab9a4ec8e9c1393a#subdirectory=packages/particle-sliders-core')
    assert str(requirements['particlegan'].specifier) == '==0.18.0'
    assert str(requirements['hndl'].specifier) == '==0.10.0'
    assert requirements['hypergan'].url.endswith('ea6e227fbe63b26b0129390d2589ea6ab1316ee7')


@pytest.mark.parametrize('damage', ['one-row', 'target-grad', 'neutral-nan', 'target-shape'])
def test_invalid_prepared_rows_refuse_before_graph_allocation(monkeypatch, damage):
    from dataclasses import replace
    native = NATIVE
    _, _, adapter = fixture(profile=PROFILE)
    rows = [adapter.prepare(row(o)) for o in (0., .3)]
    if damage == 'one-row': rows = rows[:1]
    elif damage == 'target-grad': rows[0] = replace(rows[0], target=rows[0].target.requires_grad_())
    elif damage == 'neutral-nan': rows[0].neutral.fill_(float('nan'))
    else: rows[0] = replace(rows[0], target=rows[0].target[:, :, :, :2])
    def forbidden(*a, **kw): raise AssertionError('critic must not allocate')
    monkeypatch.setattr(native, 'MingHNDLCritic', forbidden)
    with pytest.raises(ValueError, match='prepared frozen|finite frozen'):
        build_hndl_game(adapter, rows, torch.ones(len(rows), 2), total_steps=4)


def test_candidate_missing_dependency_is_actionable(monkeypatch):
    from importlib.metadata import distribution, PackageNotFoundError
    def missing(name):
        if name == 'hypergan': raise PackageNotFoundError(name)
        return distribution(name)
    monkeypatch.setattr(COHORT, 'distribution', missing)
    with pytest.raises(COHORT.CohortError, match="missing dependency 'hypergan'.*own environment"):
        COHORT.require_cohort()


@pytest.mark.parametrize('url', [
    'hypergan @ git+https://github.com/HyperGAN/HyperGAN.git@develop',
    'hypergan @ git+https://example.invalid/HyperGAN.git@ea6e227fbe63b26b0129390d2589ea6ab1316ee7',
    'numpy @ git+https://example.invalid/numpy.git@main',
])
def test_candidate_git_requirements_cannot_be_floating_or_unqualified(url):
    from packaging.requirements import Requirement
    lock = COHORT.require_cohort()
    with pytest.raises(COHORT.CohortError, match='Git dependency|unqualified direct dependency'):
        COHORT._validate_requirement(Requirement(url), lock)


def test_native_identity_cannot_redeclare_another_lock_digest(monkeypatch):
    original = COHORT._json
    def changed(text, label):
        result = original(text, label)
        if label == 'product identity': result['lock_sha256'] = '0' * 64
        return result
    monkeypatch.setattr(COHORT, '_json', changed)
    with pytest.raises(COHORT.CohortError, match='identity contradicts'):
        COHORT.product_identity()


@pytest.mark.parametrize('damage', ['changed-data', 'missing-source', 'unexpected-nested-data'])
def test_recursive_modern_core_source_data_closure_refuses_tamper(monkeypatch, tmp_path, damage):
    from importlib.metadata import distribution
    from pathlib import Path
    import shutil
    original = distribution('particle-sliders-core')
    root = tmp_path / 'core'
    for name in ('particle_sliders', 'concept_slider_core'):
        shutil.copytree(original.locate_file(name), root / name)
    if damage == 'changed-data':
        (root / 'particle_sliders/LICENSE').write_text('tampered license data\n')
    elif damage == 'missing-source':
        (root / 'particle_sliders/peft_scaling.py').unlink()
    else:
        extra = root / 'particle_sliders/unexpected/policy.hndl'
        extra.parent.mkdir()
        extra.write_text('unqualified nested data\n')
    class Changed:
        version = original.version
        requires = original.requires
        def read_text(self, name): return original.read_text(name)
        def locate_file(self, name): return root / name
    monkeypatch.setattr(COHORT, 'distribution', lambda n: Changed() if n == 'particle-sliders-core' else distribution(n))
    with pytest.raises(COHORT.CohortError, match='recursive source/data closure'):
        COHORT.require_cohort()


def session(decay):
    # Shared-session software fixture over the product binding. This is not a
    # production Ming EMA/sampler API or pretrained/native qualification.
    from particle_sliders.lifecycle import Binding, SessionConfig
    from particle_sliders.response import ResponseCapabilities, ResponseSession
    from particle_sliders.engine import PG_VERSION, PG_SOURCE_PROFILE
    model, adapter, current = game()
    caps = ResponseCapabilities('adapter_gan', 'image', 'latent_velocity', 'continuous_field',
                                tuple(current.response_shape), PG_VERSION, PG_SOURCE_PROFILE)
    config = SessionConfig('ming-staged-cpu-fixture', PROFILE, ema_decay=decay)
    return model, adapter, ResponseSession(config, caps, Binding(current, adapter.close))


def test_modern_shared_session_off_raw_exports_and_resume():
    decay = None
    _, adapter, current = session(decay)
    _, _, restored = session(decay)
    _, _, inference = session(decay)
    try:
        current.step()
        raw = current.export(selection='raw')
        equal(raw['payload']['adapter']['network'], current.game.network.state_dict())
        inference.load_inference(raw)
        assert torch.equal(current.evaluate(0, seed=17), inference.evaluate(0, seed=17))
        from particle_sliders.lifecycle import UnsupportedOperation
        with pytest.raises(UnsupportedOperation, match='inference-loaded'):
            inference.step()
        assert current.ema.values is None
        with pytest.raises(ValueError, match='raw|RAW'):
            current.export(selection='ema')
        checkpoint = current.checkpoint()
        restored.restore(checkpoint)
        equal(current.step(), restored.step())
        equal(current.checkpoint(), restored.checkpoint())
        before = deepcopy(current.checkpoint())
        rng = torch.get_rng_state().clone()
        output = current.evaluate(0, seed=27)
        assert output.shape == (1, 2, 1, 8, 8) and torch.isfinite(output).all()
        equal(before, current.checkpoint())
        assert torch.equal(rng, torch.get_rng_state())
    finally:
        current.close()
        restored.close()
        inference.close()


def test_modern_shared_session_restore_failure_rolls_back_and_retries():
    from particle_sliders.lifecycle import CheckpointError
    _, _, current = session(None)
    _, _, source = session(None)
    try:
        current.step()
        source.step()
        packet = source.checkpoint()
        before = deepcopy(current.checkpoint())
        flags = [(m, m.training) for m in current.game.network.modules()]
        rng = torch.get_rng_state().clone()
        failed = []
        def fail_once(module, incompatible):
            if not failed:
                failed.append(True)
                module.training = not module.training
                torch.rand(3)
                raise RuntimeError('one-shot live load failure')
        handle = current.game.network.register_load_state_dict_post_hook(fail_once)
        try:
            with pytest.raises(RuntimeError, match='one-shot live load failure'):
                current.restore(packet)
        finally:
            handle.remove()
        equal(before, current.checkpoint())
        assert all(m.training == training for m, training in flags)
        assert torch.equal(rng, torch.get_rng_state())
        current.restore(packet)
        equal(current.step(), source.step())
        equal(current.checkpoint(), source.checkpoint())
    finally:
        current.close()
        source.close()


def test_current_worker_explicit_fixture_check_periodic_checkpoint_raw_and_resume(monkeypatch, tmp_path):
    """Compose the real product binding with installed merged worker software.

    This temporary in-process registration is a software fixture, not a shipped
    Ming native training profile or production loader.
    """
    import json
    import particle_sliders.response as response
    from particle_sliders.execution import resolve_request, execute_resolved_request
    from particle_sliders.execution.session_worker import main
    from particle_sliders.lifecycle import Binding
    from particle_sliders.response import ResponseBackend, ResponseCapabilities
    from particle_sliders.engine import PG_VERSION, PG_SOURCE_PROFILE

    def validate(options):
        if options.get('dummy') is not True:
            raise ValueError('Ming CPU software fixture requires explicit dummy=true')
        COHORT.require_cohort(PROFILE)

    def prepare(options, **staged):
        validate(options)
        _, adapter, current = game()
        return Binding(current, adapter.close)

    caps = ResponseCapabilities('adapter_gan', 'image', 'latent_velocity', 'continuous_field',
                                (1, 2, 1, 8, 8), PG_VERSION, PG_SOURCE_PROFILE)
    backend = ResponseBackend('ming-cpu-software-fixture', caps, prepare, validate)
    monkeypatch.setattr(response, 'response_backend', lambda name: backend)
    config = dict(backend=backend.name, cohort='ming-merged-worker-cpu-only',
                  options=dict(dummy=True, steps=4, ema_decay=None))
    profile = dict(schema='particle-slider-profile-v1', name='ming-cpu-software-fixture',
                   product='ming-particle-sliders-native', config_kind='session', status='fixture',
                   interface='response', backend=backend.name, runtime=dict(device='cpu'))
    request = resolve_request(config, base=tmp_path, profile=profile, output=tmp_path / 'planned',
                              checkpoint_every=1, no_reporting=True)
    assert request['resolved']['target_steps'] == 4
    bad = deepcopy(config)
    bad['options']['dummy'] = False
    with pytest.raises(ValueError, match='dummy'):
        execute_resolved_request(resolve_request(bad, base=tmp_path, profile=profile, output=tmp_path / 'bad', no_reporting=True))
    path = tmp_path / 'config.json'
    path.write_text(json.dumps(config))
    first, second = tmp_path / 'first', tmp_path / 'second'
    common = ['--config', str(path), '--interface', 'response', '--checkpoint-every', '1', '--selection', 'raw']
    assert main([*common, '--output', str(first), '--check']) == 0
    assert not first.exists()
    assert main([*common, '--output', str(first), '--stop-after', '2']) == 0
    assert (first / 'checkpoints/step-000001/training.pt').is_file()
    assert (first / 'checkpoints/step-000002/training.pt').is_file()
    assert main([*common, '--output', str(second), '--resume', str(first / 'checkpoints/step-000002')]) == 0
    assert json.loads((second / 'result.json').read_text())['completed_steps'] == 4
    assert (second / 'checkpoints/step-000003/training.pt').is_file()
    assert (second / 'checkpoints/step-000004/training.pt').is_file()
    exported = torch.load(second / 'adapter.pt', weights_only=True)
    assert exported['payload']['selection'] == 'raw'
    assert torch.cuda.is_initialized() is False
