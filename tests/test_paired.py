"""Exercise the tiny native DiT when the pinned Ming source checkout is installed."""
from copy import deepcopy

import pytest
import torch
from particle_sliders.backends import ResponseRow
from particle_sliders.engine import _hash

from ming.constants import BASE_MODEL_ID
from ming.native import UPSTREAM_COMMIT
from ming.paired import open_inference, open_training


def test_tiny_native_ordered_frames_and_raw(tmp_path):
    diffusion = pytest.importorskip("diffusion.transformer")
    generator = pytest.importorskip("diffusion.generator")
    torch.manual_seed(5)
    dit = diffusion.DiffusionTransformer(in_channels=2, dim=32, n_layers=1, n_refiner_layers=1,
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
        return {"embeds": torch.randn(1, 3, 8), "reference_latents": torch.randn(1,2,1,4,4)}
    rows = [ResponseRow(encoded(), encoded(), None, torch.randn(1,2,2,4,4),
                        timestep=torch.tensor([400.])) for _ in range(2)]
    kwargs = dict(model_identity=identity, fixture=True, steps=2, seed=11)
    with open_training(model, rows, **kwargs) as (game, report):
        assert game.signature["pg_version"] == "0.16.2"
        assert game.network.particles.shape == (256, 4) and len(game.network.names) == 12
        game.step()
        full = dict(game=deepcopy(game.state_dict()), initialization=report)
        game.step()
        expected, raw, final = game.evaluate(0), game.export_state_dict(), _hash(game.state_dict())
        assert expected.shape == (1,2,2,4,4) and not torch.equal(expected, game.rows[0].neutral)
    with open_training(model, rows, resume=full, **kwargs) as (game, _):
        game.step()
        assert _hash(game.state_dict()) == final
    with open_inference(model, raw, fixture=True, model_identity=identity) as backend:
        actual = backend.velocity(rows[0].neutral, rows[0].latent, rows[0].timestep)
        assert torch.equal(actual, expected)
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
    assert train_main(args + ["--resume", str(out/"FULL.pt")], owner=staged) == 0
    assert infer_main(["--config", str(config), "--out", str(tmp_path/"velocity.pt"),
                       "--raw", str(out/"RAW.pt")], owner=staged_infer) == 0
    assert torch.equal(torch.load(tmp_path/"velocity.pt", weights_only=True), expected)
