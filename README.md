# Ming-Image Design-Layer particle sliders

Fresh fits use core 0.18.1, ParticleGAN 0.18.1 (`unified_v20`) and the
`particle-joint2-r16-v1` recipe, the current leaderboard winner. The native
Design-Layer transformer has Q/K/V/O projections in its noise refiner,
context refiner and main blocks. Each gets a rank-16 shared-net branch with its
own router; all branches share one width-384 mixing net and one 256×4 bank.
The joint2 critic reads each ordered [candidate, target, neutral] velocity
triplet per position in one width-128 spectrally normalized encoder and scores
`0.5 * (J(c, t, n) - J(t, c, n))`, mean-pooled, so the target itself scores
exactly zero (sigma 0.15). Archived `anima-2b-v2` (cycle28) FULLs resume in
their recorded formulation with the product revision that wrote them, and their
RAWs still load through `open_inference`. Targets
retain their native channel and frame order, including when reference
frames are supplied to the frozen model. At the ParticleGAN boundary, the product
views each `[N,C,F,H,W]` velocity as `[N,C,F*H,W]`. Target frame `f` and row
`h` occupy row `f*H+h` in the critic and penalty. The generator, evaluation
responses and native RAW inference keep the original five axes. FULL and RAW
record both geometries. For exact replay of a FULL saved before this layout was
introduced, use [its original program](https://github.com/HyperGAN/ming-particle-sliders/tree/a0da073ae73bb50fafc88bb1de4733cb146f7017).
Earlier five-axis RAW exports can still be opened directly with `open_inference`.
To resume a paired FULL created with ParticleGAN 0.16.2, use the
[original environment](https://github.com/HyperGAN/ming-particle-sliders/tree/624ba90a6be88969247a1dda94c00788e1314b26).

For a staged native model and its teacher rows, use `ming.paired.open_training`.
It accepts `ResponseRow` or `PreparedResponse` rows and verifies cached targets
against the staged model. The caller supplies the original conditioned
transformer, frozen weights and base file identities. Native pretrained
ownership and cache provision remain with the external model runner.

```python
from ming.paired import open_training, open_inference
from ming.paired_cli import save_delivery
from particle_sliders.export_v2 import EXPORT_V2, verify_receipt
from particle_sliders.lifecycle import atomic_save
import torch

with open_training(model, rows, model_identity=identity, steps=1600) as (game, initialization):
    while game.completed_steps < 1600:
        game.step()
    full = {"game": game.state_dict(), "initialization": initialization, "export_policy": EXPORT_V2}
    atomic_save("FULL.pt", full)
    save_delivery(game, "FULL.pt", "RAW.pt")

verify_receipt("RAW.pt")
raw = torch.load("RAW.pt", weights_only=True)
with open_inference(model, raw, model_identity=identity) as runner:
    velocity = runner.velocity(row.neutral, row.latent, row.timestep, scale=1.)
```

`ming-train --dry-run` prints the recipe. An installed
`particle_sliders.ming_owners` entry point supplies a context manager that
yields the named `model`, `rows` and `model_identity` arguments. Run
`ming-train --owner NAME --config CONFIG.json --out RUN` to save FULL after
every update and RAW on completion. Use `--resume RUN/FULL.pt` to continue.
Fresh fits apply Export v2 to the delivered RAW using the ordered training
velocities. Keep `RAW.pt.export-v2.json` with that file. The receipt binds the
delivered bytes to the unmodified FULL and reports whether the gate accepted
the correction. Resuming an untagged FULL keeps its original export policy.
`ming-infer --owner NAME --config INPUT.json --raw RUN/RAW.pt --out response.pt`
uses an owner that yields the model, its identity and one native `row`.
With pinned upstream source available the CPU regression runs two updates
on a small actual DiffusionTransformer and compares the RAW and resumed
output. The [large-field regression receipt](docs/paired-large-field.json) also records the native and training shapes, exact archive RAW replay, and the baseline suite comparison. No pretrained quality result is claimed here.

## Archived training environments

**Saved finished-output LR decision:** G0.012 and G0.036 tie at RAW32
(mean ON−OFF 0.04166666666666666 over four cases). No unique rate or default
change is selected. The G0.001 arm is technical missing at28/32, not zero.
See [the exact scope, options and instrument caveat](docs/finished-output-learning-rates.md)
and [portable numbers](docs/finished-output-rate.json). These original-source
research results do not qualify the package's default native/sampler paths.


See the [learning-rate controls](LEARNING-RATES.md) and [archived CPU qualification](https://github.com/HyperGAN/ming-particle-sliders/blob/b7fcee2d35848570f3e92777020685995bcf6ccb/docs/evidence/cpu-qualification.json).

Product repository for particle sliders on
[inclusionAI/Ming-Image-0.1-Design-Layer](https://huggingface.co/inclusionAI/Ming-Image-0.1-Design-Layer).
The layout follows [anima-particle-sliders](https://github.com/HyperGAN/anima-particle-sliders)
and [krea2-particle-sliders](https://github.com/HyperGAN/krea2-particle-sliders):
this repo owns the Hub id, the ComfyUI node, and the train/infer entrypoints.
[particle-sliders-core](https://github.com/HyperGAN/particle-sliders/tree/0fcc428add5f94378cf57e7170c682d20b814b50/packages/particle-sliders-core)
owns gmix (`gmix_formulation()`) and `winning_formulation()`.

The installed CLI and ComfyUI surfaces remain a product scaffold. An
experimental [staged velocity binding](docs/native-binding.md) supplies native
model glue to the real shared response/GAN APIs. Its isolated current candidate lane executes an actual HyperGAN develop/HNDL field critic on tiny
CPU fixtures. Pretrained Ming, multiframe training and production sampling
remain unqualified. No slider weights or sample gallery are available.

Training and evaluation use current weights with EMA disabled. Fresh Joint2
delivery starts from those weights and applies Export v2. Use the saved
adapter for inference, strength selection and any downstream teacher.
Historical source cohorts and qualification records retain their original scope.

## Base model

`inclusionAI/Ming-Image-0.1-Design-Layer` decomposes a flattened design image
into transparent RGBA layers. The companion code is
[inclusionAI/Ming-Image](https://github.com/inclusionAI/Ming-Image). The model
card states an MIT license. Upstream layer-decomposition sampling is 12 steps,
CFG 2.0, and a 1024 working-resolution bucket (512 is the faster bucket), in
BF16, on a GPU with 80 GiB. Those settings belong to the base model. This
repository does not redistribute its weights.

## Shared core

```bash
python -m pip install .
```

This installs the stable product and the exact core dependency recorded in
[`requirements.txt`](requirements.txt). The product pins `particlegan==0.18.1`. Train, infer, and
Comfy call `particle_sliders.winning_formulation` and then `stamp.require()`
to check metadata. They do not construct or execute a GAN, routed adapter,
critic, or regularizer. Every check also verifies the installed core version,
immutable origin and locked source hashes. The wheel includes its lock records.
The formulation note is [FORMULATION.md](FORMULATION.md). The pin record is
[core.lock.json](core.lock.json).

The metadata scaffold and its lock record use shared core 0.18.1 (`0fcc428a`, `gmix_formulation()`) with ParticleGAN 0.18.1;
fresh paired fits use the same core with joint2 (see above). The historical core 0.3.0 scaffold pin is preserved separately in
the lock record. This updates metadata compatibility; it does not enable
native Ming execution or retarget any training run or checkpoint.

## Hub

Product slider weights, when they exist, belong on Hugging Face at
**`ntc-ai/ming-particle-sliders`**. That repository is **not published yet**.
Until it is, `HUB_PUBLISHED` in `ming/surfaces.py` stays false and the Comfy
node refuses to load an adapter.

| Weights | Hub id | Status |
|---|---|---|
| Base Ming-Image-0.1-Design-Layer | [`inclusionAI/Ming-Image-0.1-Design-Layer`](https://huggingface.co/inclusionAI/Ming-Image-0.1-Design-Layer) | Upstream. Not owned by this product. |
| Ming particle sliders | `ntc-ai/ming-particle-sliders` | Placeholder. Not published. This repo will own the card, files, and provenance. |

This GitHub repository is the source for the product surfaces. It does not
host checkpoints.

## Train and infer

```bash
python -m pip install '.[test]'
python scripts/train_ming.py --dry-run
python scripts/infer_ming.py --dry-run
ming-train --dry-run
ming-infer --dry-run
python -m pytest
```

The installed commands and `python -m ming.train` / `python -m ming.infer`
also work outside a source checkout. `--dry-run` imports the stamp on CPU
and prints `architecture_id`, `formulation_id`, the base model id, the
unpublished Hub id, and `execution=scaffold-only`. Without
`--dry-run` the commands exit before any download or update. These commands
do not attach Ming transformer projection hooks.

No MSE slider training path exists to replace. The experimental Python binding
owns the already attached shared native LoRA leaves and frozen numerical
conditioning. Shared APIs own GAN updates, exports and exact checkpoint restore.
CLI loading, production conditioning, signed semantic axes, multiframe
training and rendering remain pending. See [the capability audit](docs/capability-audit.md).

The native game and scoped training cache require at least one measured target
field that differs from its neutral field. Individual no-edit controls are
supported. Scoped caches and checkpoints identify the exact native and helper
sources. To replay older artifacts, use their recorded checkout. The
[preceding revision](https://github.com/HyperGAN/ming-particle-sliders/tree/fdbe606d15c1c9a703b12e52267d9b9735beed54)
contains the prior admission code.

## ComfyUI

The node is **Ming Particle Slider** (`MingParticleSlider`) under `NTC/Ming`.
See [COMFYUI.md](COMFYUI.md).

## License

Independently authored source in this repository is [MIT](LICENSE). See
[NOTICE](NOTICE). The MIT license does not relicense the inclusionAI base
weights.

## Installed cohorts

Install the default CLI and ComfyUI scaffold from the project root. Build the
isolated native candidate with `scripts/build_native_candidate.py` and install
the resulting wheel in a separate environment. Both packages pin core 0.18.1
and ParticleGAN 0.18.1. The [prior installation record](https://github.com/HyperGAN/ming-particle-sliders/blob/0405b08e33c988508bc93fb8cada1caec1fd766a/docs/pg094-current.md)
retains the earlier source and checkpoint boundaries.

## Scoped cached initialization

The additional `ming_native_scoped` package provides explicit cached fresh,
whole-FULL resume and RAW ordered-native response APIs. It is a separate
installed helper owner beside the exact isolated `ming_native` distribution;
the default CLI/Comfy scaffold and every existing LR/cohort remain unchanged.
Four new installed software cases passed locally with one tiny update.
Pretrained Ming, authentic native cache availability, finished RGBA rendering,
stable CLI/default use and public packaging remain unqualified.
See [the scoped API](SCOPED.md) for the actual API, exact dependency/ownership
boundary and fresh-only initialization policy.

## Scheduled strength on an owned ordered-image pipeline

Call `ming.scheduled_render.render(pipeline, scale_adapter=network.scaled,
step_gains=gains, num_inference_steps=len(gains), **inputs)` on the same
staged Ming pipeline and attached RAW adapter used for your constant
comparison. One gain applies to each native denoiser call, including the
batched guidance branches. The output retains the pipeline's ordered frames
and the returned trace records native timesteps and actual strengths.
Pass `record_native_grid=True` to also capture the live sigma endpoints on a
fixed run. The fixed run then uses the native scheduler validation from the
gated path, including support for an optional final zero-width interval.
This API requires a caller-owned
pipeline with native model admission and conditioning. The stable and native
Ming distributions use separate environments. In an existing native runtime,
load the standalone `ming/scheduled_render.py` from this checkout with
`runpy.run_path` and use its `render` function with the existing native owner.

The four-case native CRISP Layer 1 RAW256 study tied early-heavy and constant
strength at +0.04167 mean intended effect at nominal 0.5. Late-heavy scored
0. All twelve finished Layer 1 outputs passed independent integrity. Use
constant strength for this tested profile.

A separate four-seed panel compared constant, first-quarter emphasis and
middle-half emphasis at equal integrated strength 0.5. All three tied at
zero on each seed. All 16 Layer 1 images passed integrity, and three of
the four neutral images reached the scorer's ceiling. Constant remains
the best tested choice alongside the tied schedules.
[Per-case evidence](evidence/crisp-layer1-raw256-scheduled-strength.json)

### Activation gating on the ordered two-frame sampler

Use `LatentGatePlan` with the same attached RAW adapter and native sampler to
test CFP, CLABS, or a matched random control. Import it from
`ming.scheduled_render`, or take both `LatentGatePlan` and `render` from the
same `runpy.run_path` result in the isolated native runtime. Supply a built
wheel from core [`b1f780d`](https://github.com/HyperGAN/particle-sliders/commit/b1f780decc516808cfd3019d5e5b674457161f86).
Ming verifies and loads the standalone shared gate module from that wheel.
The wheel need not be installed over the checkpoint's original core.

```python
from ming.scheduled_render import LatentGatePlan, render

gate = LatentGatePlan(
    core_wheel=verified_core_wheel,
    method="cfp",
    parameter=calibrated_threshold,
    direction=fitted_ordered_direction,
    calibration_sha256=calibration_record_sha256,
)
output, trace = render(
    pipeline, scale_adapter=raw_adapter.scaled, gate_plan=gate,
    strength=calibrated_nominal_strength, num_frames_per_prompt=2,
    num_inference_steps=native_step_count, **native_inputs,
)
```

The readout takes the FP32 spatial mean of the live pre-edit latent in
`[channel, frame]` order. In the cached-reference consumer, frame zero is the
original reconstruction and frame one is the requested layer. A CFP or CLABS
direction is a unit tensor of shape `[channels, 2]` fitted for this readout.
The conditional latent produces one decision per positive-width Euler
interval. That decision scales the attached RAW edit for both ordered frames
and the same batched guidance branches as a fixed schedule. The native final
zero-width call still runs at scale zero and advances no gate state. The
trace records it separately from eligible steps and includes projections,
probabilities, effective strengths, realized firing rate and the sum of
absolute strengths weighted by the native sigma spans. Replay on the same
pipeline by dividing `trace["effective_strengths"]` by the nominal strength
and supplying the resulting `step_gains`.

For CLABS, supply the calibrated bias as `parameter`, an integer RNG `seed`,
and the fitted `mean`, `std`, `epsilon`, `setpoint`, `proportional_gain`,
`integral_gain` and `beta` in `clabs`. For `method="random"`, use the matched
target firing rate as `parameter` with an explicit seed and no direction.
Fit on matched attribute and neutral pre-edit trajectories with identical
reference, frame order, initial noise, solver and geometry. Calibrate the
threshold or bias in active RAW rollouts on separate cases using the shared
calibration protocol. A calibration rollout can return the shared
`GateUsage` with this trace's `fired` and `eligible` counts. Compare finished
held-out Layer 1 results against matched OFF, constant and random arms at their
realized budgets, with the separate output integrity check.
[Shared steering equations and workflow](https://github.com/HyperGAN/particle-sliders/blob/b1f780decc516808cfd3019d5e5b674457161f86/docs/strength-schedules.md#cfp-and-clabs)

#### Verify equal dose on the native grid

For the frozen CRISP Layer 1 RAW256 sampler, the pinned Ming and CUDA sources
show that the LoRA coefficient is applied in FP32. The multiply result is
then rounded to the BF16 tensor dtype. This precision is inferred from those
sources for that sampler. Corresponding coefficients in other Ming runtimes
need their own precision check. This verifies scalar dose independently of
the tensor values or finished-image scores.
[Pinned CUDA multiplication source](https://github.com/pytorch/pytorch/blob/5811a8d7da873dd699ff6687092c225caffcf1bb/aten/src/ATen/native/cuda/BinaryMulKernel.cu#L33-L39)

Use the shared exact-dose helpers from core
[`07dbd331`](https://github.com/HyperGAN/particle-sliders/commit/07dbd331c3a548709949032c01ce19e7c64a2520)
in an offline analysis environment. Export the gated trace from the frozen
native environment. The gated trace already includes `sigmas`.

```python
from itertools import pairwise
from struct import pack, unpack

from particle_sliders.strength_schedule import interval_dose, match_binary32_interval_dose

def resolved_coefficients(trace):
    return [unpack(">f", pack(">f", value))[0] for value in trace["effective_strengths"]]

sigmas = gated_trace["sigmas"]
gated_coefficients = resolved_coefficients(gated_trace)
control = match_binary32_interval_dose(gated_coefficients, sigmas)
if control.adaptive_dose != control.constant_dose:
    raise ValueError("The nearest constant does not match the exact native dose")

fixed_options = {
    "strength": control.constant_strength,
    "step_gains": [1.0 if start != end else 0.0 for start, end in pairwise(sigmas)],
    "record_native_grid": True,
}
```

Run `render` with `fixed_options` and the same native inputs, RAW adapter and
initial noise. Pass the actual fixed trace back to the analysis environment.
Verify that the native timesteps and sigma endpoints agree before comparing
the actual applied coefficients.

```python
if any(fixed_trace[key] != gated_trace[key] for key in ("native_timesteps", "sigmas")):
    raise ValueError("The fixed and gated runs used different native grids")

gated_dose = interval_dose(gated_coefficients, sigmas, coefficient_format="binary32")
fixed_dose = interval_dose(resolved_coefficients(fixed_trace), sigmas, coefficient_format="binary32")
if fixed_dose != gated_dose:
    raise ValueError("The fixed run did not apply the exact matched dose")
```

### CRISP Layer 1 RAW256 results

The CRISP Layer 1 RAW256 study calibrated CFP at 21 and CLABS at 23 firings
out of 44 eligible intervals against a 50% target. Each gate tied its own
sigma-weighted equal-strength constant on all four held-out seeds. Both
gates and both constants averaged zero intended-effect gain over OFF.
All finished images passed the independent integrity check. Three of the
four OFF images reached the score ceiling.
[Per-case evidence and replay strengths](evidence/crisp-layer1-raw256-activation-gates.json)

### Scoped comparison after a preregistered OFF screen

Four new OFF cases passed integrity. Three had full intended effect
before steering. On the one eligible case, CFP and CLABS both fired on
6 of 11 intervals at nominal strength 0.5 and produced the same image.
The original independent observer scored it 6/6, versus 5/6 for both OFF
and the dose-matched constant. All timed arms passed image integrity.
The +1/6 gain applies to the one eligible case.
[Per-arm doses and evidence](evidence/crisp-layer1-raw256-selected-activation-gates.json)

### Four-case replication

All four preregistered seeds contributed equally regardless of their OFF
score. The existing CFP and CLABS settings fired on 22 and 26 of 44 eligible
intervals, respectively. Both gates tied OFF and their own realized-dose
constants on all four cases. Three cases scored 1.0 in every arm and the
fourth scored 5/6. All 18 distinct images passed independent integrity.
[Full-panel scores and exact replay strengths](evidence/crisp-layer1-raw256-full-four-case-replication.json)

## Merge ordered native response adapters

The optional explicit scoped native profile provides the `ming-image` merge backend. Install its `merge` extra in the scoped environment and run

```sh
particle-slider-merge --model ming-image --slider ink.pt 1 --slider wash.pt -0.25 --out mixed.safetensors
```

Pass the result to `particle_slider_merging.task.open_merged_inference(path, component_factory=..., owner_admission=..., operation="response")` in a context manager. Call `session.response(row, strength=...)` with an original ordered velocity row. The scoped owner checks every underlying RAW receipt before it activates the signed factors and preserves its original base and target parameters. Finished RGBA rendering remains a staged capability.
