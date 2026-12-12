# Explicit cached scoped for the isolated Ming native profile

`ming_native_scoped` is a separate helper distribution, `ming-particle-sliders-explicit-scoped==0.1.0`, installed beside the exact isolated `ming-particle-sliders-native==0.2.0.dev3` namespace. It does not add a route to the default `ming` wheel, change `ming-train`, `ming-infer` or ComfyUI, or make the default scaffold execute a GAN. The default and isolated native product distributions must remain in separate environments, as the original guard requires.

The installed-helper CPU suite covers initialization, a tiny update, whole-state resume and RAW inference. It checks installed files against package records and verifies the native and shared runtime sources. Pretrained Ming, authentic completed caches, finished RGBA rendering, a stable CLI, CUDA execution and public installation remain unqualified. Existing native proofs and finished-output evidence keep their original scope.

## Original laws and saved results

Fresh mode uses the original attached LoRA Modules and Parameter objects. Its down matrices receive the public PG0.18.0 deterministic QR initializer at the actual original Kaiming `a=1` scale (variance `1/fan_in`); UP stays exactly zero. The original ordered HNDL critic is constructor KEEP. This native adapter-only route has no particle bank or router. A receipt participates in the immutable game signature before optimizer creation. The original full ordered velocity fields, constant-one conditions, response scale1, public recipe/noise, optimizer formula and requested native geometry remain.

No model-weight EMA is permitted in training, saved states, exports or inference. Keep every completed search, RAW/FULL checkpoint, teacher response and first observation intact. Historical G0.012 and G0.036 remain tied at RAW32 with equal-case intended-effect gain0.04166666666666666 over four cases. G0.001 remains technical missing at28/32, not zero. This fresh-only opt-in does not retag or resume any old cohort and does not change rates, ties, defaults, eligibility or released weights. Use the original Source/profile for original saved packets; no migration is implied.

## Exact installed boundary

Run `scripts/build_native_candidate.py` from this checkout to build the isolated native wheel. It packages the current source files and `profiles/native-candidate.lock.json`, then records the lock digest in `ming_native/identity.json`. The scoped helper verifies the installed files, including the generated identity, against `profiles/scoped/src/ming_native_scoped/baseline.py`.

Use a dedicated environment with `particle-sliders-core==0.18.0` at `9700a8efb031fb0f52380578ab9a4ec8e9c1393a` (or its exact admitted archive), `particlegan==0.18.0`, `hndl==0.10.0` and HyperGAN at `ea6e227fbe63b26b0129390d2589ea6ab1316ee7`. The native guard checks the core origin, recursive source and data files, ParticleGAN, HNDL, HyperGAN and model classes. The helper verifies its installed Python files against the wheel's `RECORD`.

With those exact prerequisites already present, the existing native builder and the separate helper can be installed into that owned environment:

```bash
python scripts/build_native_candidate.py --output-dir "$NATIVE_WHEEL_DIRECTORY"
# Select the actual one native wheel built above; do not install the default product here.
python -m pip install --no-deps "$NATIVE_WHEEL_PATH"
python -m pip install --no-deps ./profiles/scoped
```

These are software packaging commands, not model-load/train/render commands. They do not fetch or qualify model weights or produce a native cache. Original native/public artifact availability and execution must be checked at the actual installation boundary; no resolver substitution, guard patch or current-core overlay is authorized. The helper's source package lives in `profiles/scoped`; the root default wheel stays unchanged. The root historical sdist manifest does not promise to include that standalone subproject's pyproject.toml, so use a full Source checkout or a separately built helper artifact rather than treating the default wheel as the helper.

## Completed cache and explicit owner

Supply authentic already-completed original `PreparedResponse`/`ResponseRow` objects, every full ordered target frame, original conditioning, and exact full response shape `[1,C,F,H,W]` with2..5 ordered frames. `save_prepared_cache` only serializes completed data. It does not call `prepare`, a teacher, a trajectory collector, a tokenizer or a model download to fill missing rows. Packed research archives are not silently reinterpreted. Per-row completion IDs, complete native output/Source records and the whole-file typed Checkpoint bind the cache to its actual model/revision/profile.

The external owner authenticates the original model/weight/Source and completed-cache provenance, admits resources and supplies `component_factory(request)` and `owner_admission(request)`. The factory returns the exact already-owned native model for the selected original device/class route, not a default scaffold or another runtime profile. The helper binds the supplied attestations; it does not independently prove loaded pretrained weights. If authentic data or admission is unavailable, refuse before model components and initialization. The explicit CPU fixture mode remains synthetic software-only and is not native qualification.

The owner must separately honor any established qualified candidate failure or STOP before updates/resume. Unknown checks remain unmeasured. Neither a successful software check nor this API creates catastrophic PASS, eligibility or a promotion decision. The intended-effect-only finished-output metric remains independent.

## Actual API

The owner supplies all variables below; no universal model-loading CLI is provided. `configuration` is the function in `ming_native_scoped.api`, not a root-package export.

```python
from ming_native_scoped import open_training, open_inference, save_prepared_cache
from ming_native_scoped.api import configuration

config = configuration({
    "pg_version": "0.18.0", "rank": rank, "alpha": alpha, "seed": seed,
    "response_shape": full_response_shape, "batch_size": batch_size,
    "steps": horizon, "lr": chosen_lr, "d_lr_mult": chosen_d_mult,
    "critic_width": critic_width,
})
# prepared, conditions and origins are authentic completed original data.
cache = save_prepared_cache(new_cache_path, config=config,
    base_identity=base_identity, prepared=prepared, conditions=conditions,
    teacher_origins=origins, cache_id=cache_id, owner_admission=admit,
    fixture=False)

training = open_training(config, cache, new_output_directory,
    mode="fresh", cohort_id=new_cohort, base_identity=base_identity,
    device=owned_device, component_factory=make_original_model,
    owner_admission=admit, fixture=False, ema_decay=None)
try:
    # The external owner checks current admission and affected-candidate STOP here.
    metrics = training.update()
    full = training.save(new_full_path)
    raw = training.export(new_raw_path)
finally:
    training.close()
```

For exact new-profile continuation, pass the same config/cache/cohort/identity and `mode="resume", resume=full` to a fresh owned output directory. It restores the entire typed game, optimizers, sampling/cursors and RNG, preserving the original receipt and skipping initialization. Do not load an old-cohort FULL packet into this profile.

```python
inference = open_inference(raw, component_factory=make_original_model,
                           owner_admission=admit)
try:
    velocity = inference.response(original_response_row,
                                  strength=finite_strength, seed=seed)
finally:
    inference.close()
```

RAW inference validates the typed raw packet, exact Source/base/cache metadata and receipt, then restores the same original adapter Parameters. It creates no cache payload, critic, game, optimizer or initializer. `response` returns the original complete FP32 ordered-native velocity, not finished RGBA layers. Its original strength contract is finite scalar scaling; this helper does not impose or claim a formal0..1 native capability. The owner retains responsibility for original native sampling/decoding and finished-output checks.

Closing blocks further ML immediately, removes only exact owned callbacks/forwards and borrowed settings, preserves/refuses foreign replacement and keeps failed cleanup pending. The marker is removed last; retry only pending cleanup on the retained owner without replaying ML. The helper never claims ownership of someone else's model lifetime. All default routes, Source guards, package metadata, old test suites and saved LR data remain unchanged.

## Retained software evidence

The original four-case observation (local actual29087) is retained with its original source and runtime. The current suite in `profiles/scoped/tests/` also covers refusal of all-neutral caches and signed RAW merging.

Root pytest selects only the default tests. To check the installed helper and native wheel, run the following from a separate temporary directory in their dedicated environment. Set `MING_ROOT` to the absolute path to this checkout.

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -I -m pytest -c /dev/null --import-mode=importlib "$MING_ROOT/profiles/scoped/tests"
```
