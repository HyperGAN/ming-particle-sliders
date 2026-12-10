"""Train the joint2 winner on staged Ming Design-Layer native ordered-frame velocity.

Fresh fits use ``particle-joint2-r16-v1`` (shared-net branches, one shared
mixing net, joint2 critic, Joint2Game). Archived ``anima-2b-v2`` (cycle28 +
paired-form critic) FULLs and RAWs keep their original classes.
"""

from contextlib import ExitStack, contextmanager
from dataclasses import replace
from hashlib import file_digest, sha256
from pathlib import Path
import inspect

import torch

from particle_sliders import anima_v2, joint2
from particle_sliders.anima_v2_attachment import Cycle28AttentionAdapter, ProjectionSlice
from particle_sliders.anima_v2_game import AnimaV2Game
from particle_sliders.joint2_attachment import SharedNetAttentionAdapter
from particle_sliders.joint2_game import Joint2Game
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


# formulation -> (core profile, attention adapter, critic)
_PROFILES = {
    joint2.PROFILE: (joint2, SharedNetAttentionAdapter, joint2.JointComparatorCritic),
    anima_v2.PROFILE: (anima_v2, Cycle28AttentionAdapter, anima_v2.PairedFormCritic),
}


def _profile(formulation):
    if formulation not in _PROFILES:
        raise ValueError(f"Unknown Ming paired formulation {formulation!r}")
    return _PROFILES[formulation]


class PairedMingResponse(FrozenResponseAdapter):
    family = "ming_design_layer_velocity"
    time_coordinates = MingResponseAdapter.time_coordinates
    # The signed native return and optional reference-frame cropping are product-owned.
    _velocity = MingResponseAdapter._velocity

    def __init__(self, model, adapter, identity, *, formulation=joint2.PROFILE):
        self.source = _profile(formulation)[0]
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
        return dict(super().metadata(), formulation=self.source.geometry(),
                    attention=list(self.network.names), frame_order="target-frames-before-reference",
                    conditioning="frozen ordered target and neutral velocity",
                    native_velocity_sha256=sha256(Path(inspect.getfile(MingResponseAdapter)).read_bytes()).hexdigest())


@contextmanager
def attachment(model, identity, *, fixture=False, formulation=joint2.PROFILE):
    adapter_type = _profile(formulation)[1]
    check_model(model, identity, fixture)
    if getattr(model, "_ming_paired_active", False):
        raise ValueError("The staged Ming model already has a paired attachment")
    with ExitStack() as stack:
        stack.callback(native_cleanup(model))
        model._ming_paired_active = True
        stack.callback(delattr, model, "_ming_paired_active")
        adapter = adapter_type(model, projections(model)).to(next(model.parameters()).device)
        stack.callback(adapter.close)
        yield PairedMingResponse(model, adapter, identity, formulation=formulation)


class MingGameField:
    """View ordered native frames as a four-dimensional image at the PG boundary."""

    def __init__(self, native, shape):
        self.backend = native
        self.network = native.network
        self.native_shape = tuple(shape)
        if len(shape) != 5 or shape[0] != 1 or any(n < 1 for n in shape):
            raise ValueError("Expected a native Ming [1,C,F,H,W] velocity")

    def fold_row(self, prepared):
        if tuple(prepared.target.shape) != self.native_shape or tuple(prepared.neutral.shape) != self.native_shape:
            raise ValueError("All Ming teachers must have identical native channel, frame and spatial dimensions")
        return replace(prepared, target=prepared.target.flatten(2, 3), neutral=prepared.neutral.flatten(2, 3))

    def generated(self, prepared):
        # The native adapter checks its output against its own full five-axis teacher.
        native_row = replace(prepared, target=prepared.target.reshape(self.native_shape),
                             neutral=prepared.neutral.reshape(self.native_shape))
        return self.backend.generated(native_row).flatten(2, 3)

    def metadata(self):
        return dict(self.backend.metadata(), native_response_shape=list(self.native_shape),
                    game_field_layout="N,C,(F*H),W")


class _NativeShapeEvaluation:
    def evaluate(self, index, *, seed=0):
        return super().evaluate(index, seed=seed).reshape(self.backend.native_shape)


class MingPairedGame(_NativeShapeEvaluation, Joint2Game):
    """The fresh joint2 game over the folded ordered-frame field."""


class MingArchivedPairedGame(_NativeShapeEvaluation, AnimaV2Game):
    """Resume archived anima-2b-v2 (cycle28) FULLs in their original game."""


_GAMES = {joint2.PROFILE: MingPairedGame, anima_v2.PROFILE: MingArchivedPairedGame}


@contextmanager
def open_training(model, rows, *, model_identity, seed=7, steps=1600, batch=2, fixture=False, resume=None):
    """Train from matched native rows or exact prepared rows supplied by the model owner."""
    device = next(model.parameters()).device
    # A FULL resumes in the formulation it was initialized with; fresh fits train joint2.
    formulation = joint2.PROFILE
    if resume is not None:
        initialization = resume.get("initialization")
        formulation = initialization.get("formulation") if isinstance(initialization, dict) else None
        if formulation not in _PROFILES:
            raise ValueError("Ming FULL has incompatible fresh-initialization lineage")
    source, _, critic_type = _profile(formulation)
    with torch.random.fork_rng(devices=[device.index or 0] if device.type == "cuda" else []):
        torch.manual_seed(seed)
        with attachment(model, model_identity, fixture=fixture, formulation=formulation) as backend:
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
            field = MingGameField(backend, prepared[0].target.shape)
            fields = [field.fold_row(row) for row in prepared]
            adapter = backend.network
            critic = critic_type(prepared[0].target.shape[1]).to(device)
            if resume is None:
                report = source.initialize_fresh(adapter, critic, particles=adapter.particles, seed=seed,
                                                 cohort_id=source.PROFILE, source_identity=model_identity)
            else:
                report = resume["initialization"]
                if (report.get("formulation") != source.PROFILE or
                        report.get("seed") != seed or report.get("source_identity") != model_identity):
                    raise ValueError("Ming FULL has incompatible fresh-initialization lineage")
            conditions = torch.cat([source.pair_condition(row.target, row.neutral) for row in fields])
            game = _GAMES[formulation](field, fields, critic, particles=adapter.particles, conditions=conditions,
                                       total_steps=steps, seed=seed, batch_size=batch)
            if resume is not None:
                game.load_state_dict(resume["game"])
            yield game, report


@contextmanager
def open_inference(model, raw, *, model_identity, fixture=False):
    """Open a native RAW model without constructing a critic, prior or optimizer."""
    from particle_sliders.engine import _validate_module
    config = raw["config"]
    # Fresh RAWs carry the joint2 geometry; archived cycle28 RAWs keep loading.
    formulation = next((name for name, (source, _, _) in _PROFILES.items()
                        if config.get("formulation") == source.geometry()), None)
    if formulation is None:
        raise ValueError("Ming RAW has a different architecture, projection list or model")
    with attachment(model, model_identity, fixture=fixture, formulation=formulation) as backend:
        if (raw.get("schema") != "conditional-engine-adapter-v1" or
                config["backend"]["model_identity"] != model_identity or
                config["backend"]["attention"] != list(backend.network.names)):
            raise ValueError("Ming RAW has a different architecture, projection list or model")
        layout = config["backend"].get("game_field_layout")
        dims = config["backend"].get("native_response_shape")
        shape = config.get("response_shape")
        if not isinstance(shape, (tuple, list)) or any(type(n) is not int or n < 1 for n in shape):
            raise ValueError("Missing or invalid Ming RAW response geometry")
        if layout is not None or dims is not None:
            if (layout != "N,C,(F*H),W" or not isinstance(dims, list) or len(dims) != 5
                    or any(type(n) is not int or n < 1 for n in dims) or dims[0] != 1
                    or list(shape) != [dims[1], dims[2] * dims[3], dims[4]]):
                raise ValueError("Ming RAW native and game response geometry disagree")
        elif len(shape) != 4:
            raise ValueError("An untagged Ming RAW requires its original C,F,H,W response geometry")
        _validate_module(backend.network, raw["network"])
        backend.network.load_state_dict(raw["network"], strict=True)
        yield backend
