"""Exercise the tiny native DiT when the pinned Ming source checkout is installed."""
from copy import deepcopy

import pytest
import torch
from particle_sliders import joint2
from particle_sliders.backends import ResponseRow
from particle_sliders.engine import _hash
from particle_sliders.export_v2 import EXPORT_V2, export_weights, verify_receipt

from ming.constants import BASE_MODEL_ID
from ming.native import UPSTREAM_COMMIT
from ming.paired import open_inference, open_training


def native_case(channels, frames, side):
    diffusion = pytest.importorskip("diffusion.transformer")
    generator = pytest.importorskip("diffusion.generator")
    torch.manual_seed(5)
    dit = diffusion.DiffusionTransformer(in_channels=channels, dim=32, n_layers=1, n_refiner_layers=1,
              n_heads=2, n_kv_heads=2, cap_feat_dim=8, axes_dims=[4, 6, 6],
              axes_lens=[64, 64, 64], alignment_padding_mode="learned", multi_frame_output=True)
    # These leaves are filled from a checkpoint by the official loader. Supply
    # deterministic scratch weights for the CPU model.
    with torch.no_grad():
        dit.x_pad_token.normal_(std=.02)
        dit.cap_pad_token.normal_(std=.02)
    model = generator.ConditionedTransformer(dit, use_identity_mlp=True).eval().requires_grad_(False)
    identity = dict(base_model_id=BASE_MODEL_ID, upstream_commit=UPSTREAM_COMMIT,
                    scope="synthetic-software-only", fixture_base_digest=_hash(model.state_dict()))
    def encoded():
        return {"embeds": torch.randn(1, 3, 8), "reference_latents": torch.randn(1,channels,1,side,side)}
    rows = [ResponseRow(encoded(), encoded(), None, torch.randn(1,channels,frames,side,side),
                        timestep=torch.tensor([400.])) for _ in range(2)]
    return model, identity, rows


@pytest.mark.parametrize("channels,frames,side", [(2, 2, 4), (16, 2, 18)], ids=["small", "above-8192"])
def test_tiny_native_ordered_frames_and_raw(tmp_path, channels, frames, side):
    model, identity, rows = native_case(channels, frames, side)
    kwargs = dict(model_identity=identity, fixture=True, steps=2, seed=11)
    with open_training(model, rows, **kwargs) as (game, report):
        assert game.signature["pg_version"] == "0.18.1"
        assert game.signature["formulation"]["formulation"] == report["formulation"] == "particle-joint2-r16-v1"
        assert game.signature["formulation"]["critic"] == "joint2" and hasattr(game.network, "net")
        assert game.network.particles.shape == (256, 4) and len(game.network.names) == 12
        assert game.response_shape == (1, channels, frames * side, side)
        assert game.signature["backend"]["native_response_shape"] == [1, channels, frames, side, side]
        native = game.backend.backend.prepare(rows[0])
        field = game.rows[0]
        assert torch.equal(field.target.reshape_as(native.target), native.target)
        assert torch.equal(field.neutral.reshape_as(native.neutral), native.neutral)
        expected_condition = torch.cat((native.target.flatten(1), native.neutral.flatten(1)), dim=1)
        assert torch.equal(game.conditions[0], expected_condition[0])
        if channels == 16:
            assert field.target[0].numel() > 8192
        game.step()
        full = dict(game=deepcopy(game.state_dict()), initialization=report)
        game.step()
        expected, raw, final = game.evaluate(0), game.export_state_dict(), _hash(game.state_dict())
        assert expected.shape == (1, channels, frames, side, side)
        assert not torch.equal(expected, game.rows[0].neutral.reshape_as(expected))
    with open_training(model, rows, resume=full, **kwargs) as (game, _):
        from ming.paired_cli import save_delivery

        with pytest.raises(ValueError, match="must not replace"):
            save_delivery(game, tmp_path / "FULL.pt", tmp_path / "FULL.pt")
        game.step()
        assert _hash(game.state_dict()) == final
        with export_weights(game, groups=[_hash(row.neutral["embeds"]) for row in rows]):
            delivered = game.evaluate(0)
        assert _hash(game.state_dict()) == final
    with open_inference(model, raw, fixture=True, model_identity=identity) as backend:
        actual = backend.velocity(rows[0].neutral, rows[0].latent, rows[0].timestep)
        assert torch.equal(actual, expected)
    archived = deepcopy(raw)
    config = archived["config"]
    config["pg_version"] = "0.17.0"
    config["backend"]["formulation"] = config["formulation"] = joint2.geometry(pg_version="0.17.0")
    with open_inference(model, archived, fixture=True, model_identity=identity) as backend:
        assert torch.equal(backend.velocity(rows[0].neutral, rows[0].latent, rows[0].timestep), expected)
    config["pg_version"] = "0.18.1"
    with pytest.raises(ValueError, match="architecture"):
        with open_inference(model, archived, fixture=True, model_identity=identity):
            pass
    malformed = deepcopy(raw)
    malformed["config"]["backend"]["native_response_shape"][2] += 1
    with pytest.raises(ValueError, match="geometry disagree"):
        with open_inference(model, malformed, fixture=True, model_identity=identity):
            pass

    # Historical RAW stored native C,F,H,W directly and had no layout marker.
    untagged = deepcopy(raw)
    native_shape = untagged["config"]["backend"].pop("native_response_shape")
    untagged["config"]["backend"].pop("game_field_layout")
    untagged["config"]["response_shape"] = native_shape[1:]
    with open_inference(model, untagged, fixture=True, model_identity=identity) as backend:
        assert torch.equal(backend.velocity(rows[0].neutral, rows[0].latent, rows[0].timestep), expected)
    assert _hash(model.state_dict()) == identity["fixture_base_digest"]
    from contextlib import contextmanager
    from ming.train import main as train_main
    from ming.infer import main as infer_main
    config = tmp_path / "config.json"
    config.write_text('{"seed":11,"steps":2,"batch":2}')
    out = tmp_path / "run"

    @contextmanager
    def staged(_cfg):
        yield dict(model=model, rows=rows, model_identity=identity, fixture=True)

    @contextmanager
    def staged_infer(_cfg):
        yield dict(model=model, row=rows[0], model_identity=identity, fixture=True)

    args = ["--config", str(config), "--out", str(out)]
    assert train_main(args + ["--stop-after", "1"], owner=staged) == 0
    assert verify_receipt(out/"RAW.pt")["completed_steps"] == 1
    assert train_main(args + ["--resume", str(out/"FULL.pt")], owner=staged) == 0
    state = torch.load(out/"FULL.pt", weights_only=True)
    assert _hash(state["game"]) == final and state["export_policy"] == EXPORT_V2
    assert verify_receipt(out/"RAW.pt")["completed_steps"] == 2
    assert infer_main(["--config", str(config), "--out", str(tmp_path/"velocity.pt"),
                       "--raw", str(out/"RAW.pt")], owner=staged_infer) == 0
    assert torch.equal(torch.load(tmp_path/"velocity.pt", weights_only=True), delivered)


def test_paired_entry_points_load_current_full_and_raw(tmp_path, capsys):
    from contextlib import contextmanager

    from ming.infer import main as infer_main
    from ming.train import main as train_main

    assert train_main(["--dry-run"]) == 0
    printed = capsys.readouterr().out
    assert '"preset": "unified_v20"' in printed and '"formulation": "particle-joint2-r16-v1"' in printed
    model, identity, rows = native_case(2, 2, 4)
    kwargs = dict(model_identity=identity, fixture=True, steps=2, seed=11)
    with open_training(model, rows, **kwargs) as (game, report):
        assert game.signature["pg_version"] == "0.18.1"
        assert game.recipe.effective_critic_formulation == "unified_v20"
        expected = game.evaluate(0)
        full = dict(game=deepcopy(game.state_dict()), initialization=report)
        raw = tmp_path / "RAW.pt"
        torch.save(game.export_state_dict(), raw)
    with open_training(model, rows, resume=full, **kwargs) as (game, _):
        assert game.completed_steps == 0 and torch.equal(game.evaluate(0), expected)

    @contextmanager
    def owner(_):
        yield dict(model=model, row=rows[0], model_identity=identity, fixture=True)

    config, output = tmp_path / "config.json", tmp_path / "response.pt"
    config.write_text("{}")
    assert infer_main(["--config", str(config), "--raw", str(raw),
                       "--out", str(output)], owner=owner) == 0
    assert torch.equal(torch.load(output, weights_only=True), expected)


def test_archived_cycle28_full_resumes_and_raw_loads():
    """anima-2b-v2 (cycle28) FULLs and RAWs written before the joint2 port keep working."""
    from particle_sliders import anima_v2
    from ming.paired import MingArchivedPairedGame, MingGameField, attachment

    model, identity, rows = native_case(2, 2, 4)
    with attachment(model, identity, fixture=True, formulation=anima_v2.PROFILE) as backend:
        prepared = [backend.prepare(row) for row in rows]
        field = MingGameField(backend, prepared[0].target.shape)
        fields = [field.fold_row(row) for row in prepared]
        critic = anima_v2.PairedFormCritic(prepared[0].target.shape[1])
        report = anima_v2.initialize_fresh(backend.network, critic, particles=backend.network.particles, seed=11,
                                           cohort_id=anima_v2.PROFILE, source_identity=identity)
        conditions = torch.cat([anima_v2.pair_condition(row.target, row.neutral) for row in fields])
        game = MingArchivedPairedGame(field, fields, critic, particles=backend.network.particles,
                                      conditions=conditions, total_steps=2, seed=11, batch_size=2)
        game.step()
        full = dict(game=deepcopy(game.state_dict()), initialization=report)
        game.step()
        expected, raw = game.evaluate(0), game.export_state_dict()
    kwargs = dict(model_identity=identity, fixture=True, steps=2, seed=11)
    with open_training(model, rows, resume=full, **kwargs) as (game, _):
        assert isinstance(game, MingArchivedPairedGame)
        game.step()
        assert torch.equal(game.evaluate(0), expected)
    with open_inference(model, raw, fixture=True, model_identity=identity) as backend:
        assert torch.equal(backend.velocity(rows[0].neutral, rows[0].latent, rows[0].timestep), expected)
