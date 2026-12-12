> Fresh paired fits use core 0.18.0 and ParticleGAN 0.18.0 with `unified_v20`.

# Formulation metadata

`ming-particle-sliders` owns the intended Ming product identifiers, ComfyUI
registration, fail-closed train/infer commands and experimental staged native
velocity glue. Game mathematics stay shared. The import below is a metadata
check, independent of the opt-in candidate GAN binding:

```python
from ming.surfaces import stamp

metadata = stamp()  # Verify the scaffold’s gmix metadata against the shared schema.
```

The immutable dependency is recorded in `requirements.txt` and
`core.lock.json`. The legacy scaffold uses the `gmix`
architecture and provisional `particle-gmix-1600-v2` formulation. The
product does not copy shared game math or override those metadata fields.
Core 0.17.0 moved the shared `winning_formulation()` to `particle-joint2-r16-v1`,
so `ming.surfaces` asks for `gmix_formulation()` explicitly (falling back to
`winning_formulation()` on cores older than 0.17.0, where it is that gmix stamp). Fresh
paired fits in `ming.paired` use joint2; see the README.
Validating a stamp against its own dictionary checks the shared schema; it
cannot validate absent native training behavior or an absent checkpoint.

`MingResponseAdapter` binds an already staged native forward, shared native
LoRA leaves and frozen embeddings/reference latents to the shared response
contract. `build_hndl_game` uses actual shared `ConditionalParticleGAN` and the
verified HyperGAN develop/HNDL field critic in a standalone native environment. Its objective is the public BISPF preset, with no local
loss, optimizer, regularizer or particle-bank imitation. This is an adapter GAN;
its native velocity field is never labeled a rendered image or ordinary Ming
LoRA. See [native binding scope](docs/native-binding.md).

The shared package owns generic optimizers, GAN losses, sampling contracts,
and checkpoint/resume mechanics. Product code should supply native model
glue and provenance, with regressions covering the actual forward and
parameter changes. Do not vendor a core or ParticleGAN checkout, silently
retarget old checkpoints, or add a reconstruction-loss training fallback.
