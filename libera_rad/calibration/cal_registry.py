"""Each radiometer combiner step's ObsID, products and merge recipe, from ``libera_utils.obsids``."""

from __future__ import annotations

from libera_utils.constants import DataLevel, ProcessingStepIdentifier
from libera_utils.obsids import NomHkObsidSource, ObsIdSpec, get_combiner_inputs, get_combiner_step, iter_trim_eligible

from libera_rad.calibration.constants import AZEL_KERNEL_PRODUCTS, AZEL_RECIPES, RECIPE_COMPANIONS, CalEventSpec

#: Every radiometer combiner step in ``libera_utils.obsids``, with the ObsID it combines.
RAD_COMBINER_OBSIDS: dict[ProcessingStepIdentifier, ObsIdSpec] = {
    get_combiner_step(obsid_spec.trimmed_product): obsid_spec for obsid_spec in iter_trim_eligible(NomHkObsidSource.RAD)
}

#: Radiometer calibration ObsIDs, for checking a TRIMMED file carries only its own.
RAD_CAL_OBSIDS: frozenset[int] = frozenset(spec.obsid for spec in RAD_COMBINER_OBSIDS.values())


def get_cal_event_spec(step: ProcessingStepIdentifier) -> CalEventSpec:
    """Return the cal-combine spec of a radiometer combiner step.

    The recipe is the one whose companions are exactly the step's L1A inputs in
    ``libera_utils.obsids.get_combiner_inputs``, and its kernels are the step's SPICE inputs, which
    must be :data:`~libera_rad.calibration.constants.AZEL_KERNEL_PRODUCTS` for an Az/El recipe and
    none otherwise.

    Parameters
    ----------
    step : ProcessingStepIdentifier
        A ``cal_combine_*`` step of a radiometer calibration ObsID.

    Returns
    -------
    CalEventSpec
        The step's ObsID, products and merge recipe.

    Raises
    ------
    ValueError
        If ``step`` is not a radiometer combiner step, or, with a message naming the ObsID and its
        inputs, if its L1A inputs match no recipe (lunar, which has none yet) or its SPICE inputs
        are not the ones its recipe needs.
    """
    if step not in RAD_COMBINER_OBSIDS:
        raise ValueError(f"{step!s} is not a radiometer cal-combine step: {sorted(map(str, RAD_COMBINER_OBSIDS))}")
    obsid_spec = RAD_COMBINER_OBSIDS[step]
    inputs = get_combiner_inputs(obsid_spec.trimmed_product)
    label = f"cal-combine ObsID {obsid_spec.obsid} ({obsid_spec.description})"
    l1a_inputs = {product for product in inputs if product.data_level is DataLevel.L1A}
    recipe = next((recipe for recipe, companions in RECIPE_COMPANIONS.items() if set(companions) == l1a_inputs), None)
    if recipe is None:
        raise ValueError(
            f"{label} has combiner inputs {[p.name for p in inputs]} in libera_utils, which match no libera_rad "
            f"merge recipe; add a recipe to libera_rad.calibration.constants.RECIPE_COMPANIONS"
        )
    kernels = {product for product in inputs if product.data_level is DataLevel.SPICE}
    expected_kernels = AZEL_KERNEL_PRODUCTS if recipe in AZEL_RECIPES else ()
    if kernels != set(expected_kernels):
        raise ValueError(
            f"{label} has combiner inputs {[p.name for p in inputs]} in libera_utils, but the {recipe.name} recipe "
            f"needs SPICE inputs {[p.name for p in expected_kernels]}"
        )
    return CalEventSpec(
        obsid=obsid_spec.obsid,
        step=step,
        cal_product=obsid_spec.cal_product,
        trimmed_product=obsid_spec.trimmed_product,
        recipe=recipe,
        companion_products=RECIPE_COMPANIONS[recipe],
        kernel_products=expected_kernels,
    )
