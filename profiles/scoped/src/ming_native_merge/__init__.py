"""Signed adapter composition for Ming's opt-in ordered native response owner."""
from contextlib import ExitStack, contextmanager

import torch
from torch import nn
from torch.nn import functional as F

from ming_native_scoped import PROFILE, ownership
from ming_native_scoped.api import Inference, RAW_SCHEMA, configuration
from ming_native_scoped.cache import validate_base
from ming_native_scoped.util import file_pin, read_packet


def _cohort(path, _model):
    packet = read_packet(file_pin(path))
    if (not isinstance(packet, dict) or packet.get("schema") != RAW_SCHEMA
            or packet.get("profile") != PROFILE or packet.get("selection") != "raw"
            or packet.get("ema_decay") is not None):
        raise ValueError("Expected a scoped ordered native Ming RAW adapter")
    ownership.guard()
    if packet["sources"] != ownership.sources():
        raise ValueError("Ming native RAW source identity differs")
    options = packet["options"]
    config = configuration(options["config"])
    validate_base(options["base_identity"], options["fixture"])
    state = packet["network"]
    if not state or any(not isinstance(t, torch.Tensor) or t.dtype != torch.float32
                        or not t.isfinite().all() for t in state.values()):
        raise ValueError("Invalid Ming RAW network tensors")
    return {**{key: value for key, value in options.items() if key != "config"},
            "model_identity": packet["model_identity"], "response_shape": config["response_shape"]}


def merge(request):
    from particle_slider_merging.union import write_union
    return write_union(dict(request, model="ming-image"), validate=_cohort)


def _factors(owner):
    result = {}
    for layer in owner.slider.unet_loras:
        if not all(isinstance(module, nn.Linear) and module.bias is None
                   for module in (layer.lora_down, layer.lora_up)):
            raise ValueError("Ming ordered native merge requires linear attention factors")
        result[layer.lora_name] = (layer.lora_down.weight.detach().cpu().clone(),
                                   layer.lora_up.weight.detach().cpu().clone(), float(layer.scale))
    return result


@contextmanager
def _open(artifact, *, component_factory, owner_admission, operation="response", options=None):
    from particle_slider_merging.union import open_union
    from particle_slider_merging.lora import concat_factors

    if operation != "response" or options:
        raise ValueError("The scoped Ming profile accepts ordered response with an explicit component owner")
    with open_union(artifact, model="ming-image") as sources, ExitStack() as lifetime:
        banks = []
        for index, (path, weight) in enumerate(sources):
            # Authenticate every contributor using its own exact receipt and trained Parameters.
            # Only the final admitted base stays alive while serving the merged response.
            with ExitStack() as local:
                owner = local.enter_context(Inference(file_pin(path), component_factory=component_factory,
                                                     owner_admission=owner_admission))
                banks.append((_factors(owner), weight))
                if index == len(sources) - 1:
                    lifetime.enter_context(local.pop_all())
        targets = {layer.lora_name for layer in owner.slider.unet_loras}
        if any(set(bank) != targets for bank, _ in banks):
            raise ValueError("Ming attention target sets differ")
        for _, host in owner.attachment.targets:
            layer = host.forward.__self__
            name = layer.lora_name
            # The native target already includes the final owner's residual.
            factors = ((bank[name][0], bank[name][1], (weight - (index == len(banks) - 1)) * bank[name][2])
                       for index, (bank, weight) in enumerate(banks))
            down, up = concat_factors(factors, name=name)
            down, up = down.to(layer.lora_down.weight), up.to(layer.lora_up.weight)

            def add_residual(module, args, output, *, down=down, up=up, layer=layer):
                if layer.multiplier == 0:
                    return output
                x = args[0]
                delta = F.linear(F.linear(x.to(down), down), up).to(x)
                return output + delta * (layer.multiplier * layer._seq_gain_broadcast(x))

            # Publishing and removing an independent hook preserves native Parameters,
            # the exact original target forward and any other owner's hooks.
            lifetime.callback(host.register_forward_hook(add_residual).remove)
        yield owner


merge.open_inference = _open
