"""Train cycle28 on staged Ming Design-Layer native ordered-frame velocity."""

from contextlib import ExitStack, contextmanager
from hashlib import file_digest, sha256
from pathlib import Path
import inspect

import torch

from particle_sliders import anima_v2
from particle_sliders.anima_v2_attachment import Cycle28AttentionAdapter, ProjectionSlice
from particle_sliders.anima_v2_game import AnimaV2Game
from particle_sliders.backends import FrozenResponseAdapter, PreparedResponse, bind_native_gradient_checkpointing
from particle_sliders.restoration import native_cleanup

from .constants import BASE_MODEL_ID
from .native import MingResponseAdapter, UPSTREAM_COMMIT, UPSTREAM_SOURCES, _check_condition, require_edit_signal


def projections(wrapper):
    for stack in ("noise_refiner", "context_refiner", "layers"):
        for i, block in enumerate(getattr(wrapper.transformer, stack)):
            for role in ("to_q", "to_k", "to_v", "to_out.0"):
                module = block.attention.get_submodule(role)
                yield ProjectionSlice(f"{stack}.{i}.attention.{role}", module)


def check_model(model, identity, fixture):
    if (not isinstance(identity, dict) or identity.get("base_model_id") != BASE_MODEL_ID or
            identity.get("upstream_commit") != UPSTREAM_COMMIT or
            identity.get("scope") != ("synthetic-software-only" if fixture else "pretrained-native")):
        raise ValueError("Explicit staged Ming Design-Layer model identity required")
    if any(p.requires_grad for p in model.parameters()):
        raise ValueError("Ming base must be frozen")
    devices = {p.device for p in model.parameters()}
    if len(devices) != 1 or (fixture and next(iter(devices)).type != "cpu"):
        raise ValueError("One staged device is required; fixture execution must stay on CPU")
    if not fixture:
        rev = identity.get("revision", "")
        if (len(rev) != 40 or any(c not in "0123456789abcdef" for c in rev) or
                not identity.get("whole_files") or type(model).__name__ != "ConditionedTransformer"):
            raise ValueError("Expected the original staged conditioned model and pinned weights")
        for file in identity["whole_files"]:
            path = Path(file["path"])
            if path.stat().st_size != file["bytes"]:
                raise ValueError("Ming base file size differs")
            with path.open("rb") as stream:
                if file_digest(stream, "sha256").hexdigest() != file["sha256"]:
                    raise ValueError("Ming base file checksum differs")
        for module, key in ((model, "generator"), (model.transformer, "transformer")):
            source = inspect.getfile(type(module))
            if sha256(Path(source).read_bytes()).hexdigest() != UPSTREAM_SOURCES[key]:
                raise ValueError("Ming native source differs: " + key)
    if type(getattr(model.transformer, "multi_frame_output", None)) is not bool:
        raise ValueError("Ming native model requires an explicit frame policy")


class PairedMingResponse(FrozenResponseAdapter):
    family = "ming_design_layer_velocity"
    time_coordinates = MingResponseAdapter.time_coordinates
    # The signed native return and optional reference-frame cropping are product-owned.
    _velocity = MingResponseAdapter._velocity

    def __init__(self, model, adapter, identity):
        self.transformer = model
        self.multi_frame_output = model.transformer.multi_frame_output
        super().__init__(adapter, model_identity=identity)
        bind_native_gradient_checkpointing(model.transformer, adapter)

    def prepare(self, row):
        if (row.guidance != 1 or row.schedule is not None or row.scale != 1 or row.strength != 1 or
                row.latent.ndim != 5 or row.latent.shape[0] != 1 or
                row.latent.shape[-2] % 2 or row.latent.shape[-1] % 2 or
                (not self.multi_frame_output and row.latent.shape[2] != 1)):
            raise ValueError("Expected a matched unipolar Ming native [1,C,F,H,W] timestep")
        if (not row.latent.is_floating_point() or not torch.isfinite(row.latent).all() or row.latent.requires_grad
                or (row.timestep is not None and row.timestep.requires_grad)):
            raise ValueError("Ming teacher latents and timesteps must be finite and frozen")
        for value in (row.neutral, row.positive):
            _check_condition(value, row.latent)
        return super().prepare(row)

    def metadata(self):
        return dict(super().metadata(), formulation=anima_v2.geometry(),
                    attention=list(self.network.names), frame_order="target-frames-before-reference",
                    conditioning="frozen ordered target and neutral velocity",
                    native_velocity_sha256=sha256(Path(inspect.getfile(MingResponseAdapter)).read_bytes()).hexdigest())


@contextmanager
def attachment(model, identity, *, fixture=False):
    check_model(model, identity, fixture)
    if getattr(model, "_ming_paired_active", False):
        raise ValueError("The staged Ming model already has a paired attachment")
    with ExitStack() as stack:
        stack.callback(native_cleanup(model))
        model._ming_paired_active = True
        stack.callback(delattr, model, "_ming_paired_active")
        adapter = Cycle28AttentionAdapter(model, projections(model)).to(next(model.parameters()).device)
        stack.callback(adapter.close)
        yield PairedMingResponse(model, adapter, identity)


@contextmanager
def open_training(model, rows, *, model_identity, seed=7, steps=1600, batch=2, fixture=False, resume=None):
    """Train from matched native rows or exact prepared rows supplied by the model owner."""
    device = next(model.parameters()).device
    with torch.random.fork_rng(devices=[device.index or 0] if device.type == "cuda" else []):
        torch.manual_seed(seed)
        with attachment(model, model_identity, fixture=fixture) as backend:
            prepared = []
            for item in rows:
                cached = isinstance(item, PreparedResponse)
                fresh = backend.prepare(item.row if cached else item)
                if cached and any(not torch.equal(a.cpu(), b.cpu()) for a, b in (
                        (fresh.neutral, item.neutral), (fresh.target, item.target))):
                    raise ValueError("Frozen Ming cached teachers differ from the staged model")
                prepared.append(fresh)
            if len(prepared) < 2:
                raise ValueError("Two or more matched native Ming rows are required")
            require_edit_signal(prepared)
            adapter = backend.network
            critic = anima_v2.PairedFormCritic(prepared[0].target.shape[1]).to(device)
            if resume is None:
                report = anima_v2.initialize_fresh(adapter, critic, particles=adapter.particles, seed=seed,
                                                   cohort_id=anima_v2.PROFILE, source_identity=model_identity)
            else:
                report = resume["initialization"]
                if (not isinstance(report, dict) or report.get("formulation") != anima_v2.PROFILE or
                        report.get("seed") != seed or report.get("source_identity") != model_identity):
                    raise ValueError("Ming FULL has incompatible fresh-initialization lineage")
            game = AnimaV2Game(backend, prepared, critic, particles=adapter.particles,
                               conditions=torch.cat([anima_v2.pair_condition(r.target, r.neutral) for r in prepared]),
                               total_steps=steps, seed=seed, batch_size=batch)
            if resume is not None:
                game.load_state_dict(resume["game"])
            yield game, report


@contextmanager
def open_inference(model, raw, *, model_identity, fixture=False):
    """Open a native RAW model without constructing a critic, prior or optimizer."""
    from particle_sliders.engine import _validate_module
    with attachment(model, model_identity, fixture=fixture) as backend:
        config = raw["config"]
        if (raw.get("schema") != "conditional-engine-adapter-v1" or
                config.get("formulation") != anima_v2.geometry() or
                config["backend"]["model_identity"] != model_identity or
                config["backend"]["attention"] != list(backend.network.names)):
            raise ValueError("Ming RAW has a different architecture, projection list or model")
        _validate_module(backend.network, raw["network"])
        backend.network.load_state_dict(raw["network"], strict=True)
        yield backend
