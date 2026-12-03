"""Calibration ObsID registry of rad cal-combine: each combiner step's ObsID, products and recipe.

Derived when this module is imported from ``libera_utils.obsids`` and the recipes in
:mod:`libera_rad.calibration.constants`; importing it raises ``ValueError`` naming the ObsID when the
registry and a recipe disagree. Only cal-combine imports it, so a registry change can stop
calibration but not L1B.
"""

from __future__ import annotations

from libera_utils.constants import DataLevel, ProcessingStepIdentifier
from libera_utils.obsids import NomHkObsidSource, ObsIdSpec, get_combiner_inputs, get_combiner_step, iter_trim_eligible

from libera_rad.calibration.constants import (
    AZEL_KERNEL_PRODUCTS,
    AZEL_RECIPES,
    CAL_PRODUCT_TIME_VARIABLE,
    RECIPE_COMPANIONS,
    UNREAD_COMBINER_INPUTS,
    CalEventSpec,
    CalRecipe,
)


def _cal_event_from_obsid_spec(obsid_spec: ObsIdSpec) -> CalEventSpec | None:
    """Build the ``CalEventSpec`` of an ObsID from its registry inputs.

    The recipe is the one whose companions equal the ObsID's L1A inputs less
    :data:`UNREAD_COMBINER_INPUTS`, and its kernels are the ObsID's SPICE inputs, which must be
    :data:`AZEL_KERNEL_PRODUCTS` for an :data:`AZEL_RECIPES` recipe and absent otherwise.

    Parameters
    ----------
    obsid_spec : ObsIdSpec
        A radiometer calibration ObsID from ``libera_utils.obsids``.

    Returns
    -------
    CalEventSpec or None
        The event spec, or None when the registry declares no inputs for the ObsID yet (lunar).

    Raises
    ------
    ValueError
        If the ObsID's L1A inputs match no recipe, or its SPICE inputs disagree with its recipe.
        Both messages name the ObsID and its registry inputs.
    """
    inputs = get_combiner_inputs(obsid_spec.trimmed_product)
    if not inputs:
        return None
    l1a_inputs = {product for product in inputs if product.data_level is DataLevel.L1A}
    spice_inputs = tuple(product for product in inputs if product.data_level is DataLevel.SPICE)
    merged = l1a_inputs - UNREAD_COMBINER_INPUTS
    recipe = next((recipe for recipe, companions in RECIPE_COMPANIONS.items() if set(companions) == merged), None)
    if recipe is None:
        raise ValueError(
            f"ObsID {obsid_spec.obsid} has registry inputs {[p.name for p in inputs]} in libera_utils, which match "
            f"no libera_rad merge recipe: {[r.name for r in CalRecipe]}"
        )
    expected_kernels = set(AZEL_KERNEL_PRODUCTS) if recipe in AZEL_RECIPES else set()
    if set(spice_inputs) != expected_kernels:
        raise ValueError(
            f"ObsID {obsid_spec.obsid} has registry inputs {[p.name for p in inputs]} in libera_utils, but the "
            f"{recipe.name} recipe needs SPICE inputs {sorted(p.name for p in expected_kernels)}"
        )
    return CalEventSpec(
        obsid=obsid_spec.obsid,
        step=get_combiner_step(obsid_spec.trimmed_product),
        cal_product=obsid_spec.cal_product,
        trimmed_product=obsid_spec.trimmed_product,
        recipe=recipe,
        companion_products=RECIPE_COMPANIONS[recipe],
        kernel_products=tuple(product for product in AZEL_KERNEL_PRODUCTS if product in spice_inputs),
        unread_products=tuple(product for product in inputs if product in UNREAD_COMBINER_INPUTS),
        time_variable=CAL_PRODUCT_TIME_VARIABLE,
    )


#: Every radiometer combiner step in ``libera_utils.obsids``, with the ObsID it combines,
#: whether or not rad has a recipe for it.
RAD_COMBINER_OBSIDS: dict[ProcessingStepIdentifier, ObsIdSpec] = {
    get_combiner_step(obsid_spec.trimmed_product): obsid_spec for obsid_spec in iter_trim_eligible(NomHkObsidSource.RAD)
}

#: Radiometer calibration ObsIDs in the registry, for checking a TRIMMED file carries only its own.
RAD_CAL_OBSIDS: frozenset[int] = frozenset(spec.obsid for spec in RAD_COMBINER_OBSIDS.values())

#: Combiner steps rad cal-combine can run, each with its event spec. A radiometer step absent
#: here (lunar) has no registry inputs yet.
CAL_EVENT_BY_STEP: dict[ProcessingStepIdentifier, CalEventSpec] = {
    step: event
    for step, obsid_spec in RAD_COMBINER_OBSIDS.items()
    if (event := _cal_event_from_obsid_spec(obsid_spec)) is not None
}


def get_cal_event_spec(step: ProcessingStepIdentifier) -> CalEventSpec:
    """Return the rad cal-combine spec for a radiometer combiner step.

    Parameters
    ----------
    step : ProcessingStepIdentifier
        A ``cal_combine_*`` step of a radiometer calibration ObsID.

    Returns
    -------
    CalEventSpec
        Event specification for cal-combine.

    Raises
    ------
    ValueError
        If ``step`` is not a radiometer combiner step, or is one whose ObsID has no registry
        inputs and so no recipe. The second message names the ObsID.
    """
    if step not in RAD_COMBINER_OBSIDS:
        raise ValueError(f"{step!s} is not a radiometer cal-combine step: {sorted(map(str, RAD_COMBINER_OBSIDS))}")
    event = CAL_EVENT_BY_STEP.get(step)
    if event is None:
        obsid_spec = RAD_COMBINER_OBSIDS[step]
        raise ValueError(
            f"cal-combine ObsID {obsid_spec.obsid} ({obsid_spec.description}) has no libera_rad combine recipe: "
            f"libera_utils declares no combiner inputs for it"
        )
    return event
