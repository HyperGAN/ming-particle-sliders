"""Owner-supplied native model and teacher rows, with durable FULL and RAW outputs."""
import argparse
from importlib.metadata import entry_points
import json
from pathlib import Path


def save_delivery(game, full_path, raw_path):
    """Serialize the live ordered-frame adapter, keeping the original FULL untouched."""
    from hashlib import file_digest
    from particle_sliders.engine import _hash
    from particle_sliders.export_receipt import receipt_path
    from particle_sliders.export_v2 import export_weights, write_receipt
    from particle_sliders.lifecycle import atomic_save

    if Path(full_path).resolve() in (Path(raw_path).resolve(), receipt_path(raw_path).resolve()):
        raise ValueError("Ming delivery must not replace its FULL")

    # Identical text conditioning shares one fold across latent seeds, frames and timesteps.
    def group(index, prepared):
        return _hash(prepared.row.neutral["embeds"])

    with Path(full_path).open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    with export_weights(game, groups=group) as receipt:
        atomic_save(raw_path, dict(game.export_state_dict(), export_policy=receipt["policy"]))
    write_receipt(raw_path, dict(receipt, full_sha256=digest, completed_steps=game.completed_steps))


def resolve_owner(owner, name, parser):
    if owner is not None:
        return owner
    candidates = list(entry_points(group="particle_sliders.ming_owners", name=name))
    if not name or len(candidates) != 1:
        parser.error("select an installed native owner with --owner")
    return candidates[0].load()


def main(argv=None, *, owner=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--owner", help="installed particle_sliders.ming_owners entry point")
    parser.add_argument("--config", type=Path, help="native owner model, cache and run configuration")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--stop-after", type=int)
    args = parser.parse_args(argv)
    from particle_sliders.joint2 import geometry
    if args.dry_run:
        print(json.dumps(geometry(), sort_keys=True))
        return 0
    if args.config is None or args.out is None:
        parser.error("--config and --out are required")
    owner = resolve_owner(owner, args.owner, parser)
    cfg = json.loads(args.config.read_text())
    from particle_sliders.lifecycle import atomic_save
    from .paired import open_training
    import torch
    resume = torch.load(args.resume, map_location="cpu", weights_only=True) if args.resume else None
    if resume is not None and resume["config"] != cfg:
        raise ValueError("Ming FULL belongs to another run or budget")
    policy = {}
    if resume is None or "export_policy" in resume:
        from particle_sliders.export_v2 import EXPORT_V2
        from particle_sliders.paired_profiles import FRESH

        if resume is not None and (resume["export_policy"] != EXPORT_V2 or
                                   resume["initialization"]["formulation"] != FRESH):
            raise ValueError("Invalid Ming export policy")
        policy["export_policy"] = EXPORT_V2
    steps = cfg.get("steps", 1600)
    stop = args.stop_after if args.stop_after is not None else steps
    if not 1 <= stop <= steps:
        raise ValueError("Ming stop must be within the configured horizon")
    args.out.mkdir(parents=True, exist_ok=True)
    full_path = args.out / "FULL.pt"
    if full_path.exists() and (args.resume is None or args.resume.resolve() != full_path.resolve()):
        raise FileExistsError("Ming output already contains another fit")
    with owner(cfg) as staged, open_training(**staged, resume=resume, steps=steps, seed=cfg.get("seed", 7),
                                             batch=cfg.get("batch", 2)) as (game, report):
        if stop < game.completed_steps:
            raise ValueError("Ming stop precedes the supplied FULL")
        if game.completed_steps == stop and not full_path.exists():
            atomic_save(full_path, resume)
        while game.completed_steps < stop:
            game.step()
            atomic_save(full_path, dict(game=game.state_dict(), initialization=report, config=cfg, **policy))
        if policy:
            save_delivery(game, full_path, args.out / "RAW.pt")
        else:
            atomic_save(args.out / "RAW.pt", game.export_state_dict())
    return 0

def inference(argv=None, *, owner=None):
    """Return the ordered native response for one staged input."""
    parser = argparse.ArgumentParser(description=inference.__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--owner", help="installed particle_sliders.ming_owners entry point")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--strength", type=float, default=1.)
    args = parser.parse_args(argv)
    if args.dry_run:
        from particle_sliders.joint2 import geometry
        print(json.dumps(geometry(), sort_keys=True))
        return 0
    if args.config is None or args.raw is None or args.out is None:
        parser.error("--config, --raw and --out are required")
    from particle_sliders.lifecycle import atomic_save
    from .paired import open_inference
    import torch
    owner = resolve_owner(owner, args.owner, parser)
    cfg = json.loads(args.config.read_text())
    raw = torch.load(args.raw, map_location="cpu", weights_only=True)
    if "export_policy" in raw:
        from particle_sliders.export_v2 import EXPORT_V2, verify_receipt
        if raw["export_policy"] != EXPORT_V2:
            raise ValueError("Invalid Ming export policy")
        verify_receipt(args.raw)
    if args.out.exists():
        raise FileExistsError(args.out)
    with owner(cfg) as staged:
        row = staged["row"]
        with open_inference(staged["model"], raw, model_identity=staged["model_identity"],
                            fixture=staged.get("fixture", False)) as backend, torch.no_grad():
            value = backend.velocity(row.neutral, row.latent, row.timestep, scale=args.strength)
        atomic_save(args.out, value.detach().cpu())
    return 0
