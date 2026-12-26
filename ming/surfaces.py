"""Hub, Comfy, and sampling constants for the Ming product.

Game math is not defined here. Call ``stamp()``.
"""

from .cohort import CohortError, require_cohort
from .constants import BASE_MODEL_ID as BASE_MODEL_ID

# Upstream base. Not the product weight repo.


def winning_formulation():
    """The scaffold's gmix stamp, as admitted by core.lock.json (core 0fcc428a).

    Core 0.17.0 moved the shared ``winning_formulation()`` to joint2; the
    gmix scaffold names its stamp explicitly. On older cores, which predate
    ``gmix_formulation()``, the shared winner is that same gmix stamp.
    """
    try:
        from particle_sliders.formulation import gmix_formulation as shared
    except ImportError:
        try:
            from particle_sliders import winning_formulation as shared
        except ImportError as exc:
            raise CohortError('Ming shared core is unavailable; install the stable product in its own environment') from exc
    return shared()

# Placeholder product Hub id. The repository is not published yet.
HUB_MODEL_ID = "ntc-ai/ming-particle-sliders"
HUB_PUBLISHED = False

COMFY_NODE_CLASS = "MingParticleSlider"
COMFY_CATEGORY = "NTC/Ming"

# Layer-decomposition defaults from the Ming-Image README. Not a slider recipe.
BASE_STEPS = 12
BASE_CFG = 2.0
BASE_RESOLUTION = 1024


def stamp():
    """Validate and return the pinned shared formulation metadata.

    This check does not construct a trainer or qualify a Ming backend.
    """
    require_cohort()
    loaded = winning_formulation()
    loaded.require(loaded.as_dict())
    return loaded
