"""Constants for libera_rad calibration and L1B radiance processing.

Each calibration ObsID's TRIMMED product, CAL product and ``cal_combine_*`` processing step, and
the L1A products its combiner is staged with, live in ``libera_utils.obsids``. This module owns
only the rad-side merge recipes (which companion streams are merged into a product) and matches
each ObsID to one from its registry inputs, plus combiner CCSDS field lists and L1B science enums.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import xarray as xr
from libera_utils.constants import DataLevel, DataProductIdentifier, ProcessingStepIdentifier
from libera_utils.obsids import NomHkObsidSource, ObsIdSpec, get_combiner_inputs, get_combiner_step, iter_trim_eligible

COMBINER_CCSDS_KEEP_FIELDS = ["PACKET", "PACKET_ICIE_TIME", "SRC_SEQ_CTR", "PKT_LEN", "PKT_APID"]

COMBINER_CCSDS_DROP_FIELDS = [
    "VERSION",
    "TYPE",
    "SEC_HDR_FLAG",
    "SEQ_FLGS",
    "REUSABLE_SPARE_2",  # NOM-HK + PEV-SW-STAT
    "REUSABLE_SPARE_4",  # PEV-SW-STAT + RAD-SAMPLE
    "REUSABLE_SPARE_8",  # NOM-HK + PEV-SW-STAT + RAD-SAMPLE
    "REUSABLE_SPARE_16",  # PEV-SW-STAT + RAD-SAMPLE
]

#: Time coordinate every cal product is named from.
#:
#: NOM-HK defines the calibration event — the window comes from its packet time and every
#: companion is trimmed to it — so it is the only time base shared by all recipes. Naming a
#: product from a companion stamps one stream's extent rather than the event's, which can be
#: several minutes short of the data in the file. One constant rather than a per-recipe
#: setting, so a new recipe cannot opt into that.
#:
#: The window is not a strict envelope of the merged product. Companions are trimmed a whole
#: packet at a time, so an edge packet extends past the window by up to its own sample span,
#: and an FPE-skewed packet can extend further (a RAD-SAMPLE packet stamped 16 s past the
#: window while its samples land inside it has been observed in ground-test data).
CAL_PRODUCT_TIME_VARIABLE = "NOM_HK_PACKET_ICIE_TIME"

#: Motor CK products the SWC/LWC/SOLAR recipes furnish for Azimuth/Elevation, in furnish order.
#: The registry must declare exactly these as SPICE inputs of every ObsID of those recipes.
AZEL_KERNEL_PRODUCTS: tuple[DataProductIdentifier, ...] = (
    DataProductIdentifier.spice_az_ck,
    DataProductIdentifier.spice_el_ck,
)

#: Registry inputs a combiner is staged with but does not read. AXIS-SAMPLE is the encoder
#: source the AZROT/ELSCAN motor CKs are built from; cal-combine takes the finished CKs instead.
UNREAD_COMBINER_INPUTS: frozenset[DataProductIdentifier] = frozenset(
    {DataProductIdentifier.l1a_icie_axis_sample_decoded}
)


class CalRecipe(Enum):
    """Rad merge recipe: which companion L1A streams are merged with the event's TRIMMED NOM-HK.

    The value names the product definition template in ``libera_rad/data``.
    """

    GAIN = "GAIN"
    SWC = "SWC"
    LWC = "LWC"
    SOLAR = "SOLAR"


#: Companion L1A products merged into each recipe's calibration product, in merge order.
#:
#: An ObsID combines with the recipe whose companions are exactly its L1A inputs in
#: ``libera_utils.obsids.get_combiner_inputs``, less :data:`UNREAD_COMBINER_INPUTS`.
#: TODO [LIBSDC-811]: Add lunar cals
RECIPE_COMPANIONS: dict[CalRecipe, tuple[DataProductIdentifier, ...]] = {
    CalRecipe.GAIN: (
        DataProductIdentifier.l1a_icie_rad_full_decoded,
        DataProductIdentifier.l1a_icie_cal_full_decoded,
    ),
    CalRecipe.SWC: (
        DataProductIdentifier.l1a_icie_cal_sample_decoded,
        DataProductIdentifier.l1a_icie_rad_sample_decoded,
        DataProductIdentifier.l1a_pec_sw_stat_decoded,
        DataProductIdentifier.l1a_pev_sw_stat_decoded,
    ),
    CalRecipe.LWC: (
        DataProductIdentifier.l1a_icie_rad_sample_decoded,
        DataProductIdentifier.l1a_pec_sw_stat_decoded,
        DataProductIdentifier.l1a_pev_sw_stat_decoded,
    ),
    CalRecipe.SOLAR: (
        DataProductIdentifier.l1a_icie_rad_sample_decoded,
        DataProductIdentifier.l1a_pev_sw_stat_decoded,
    ),
}

#: Recipes that attach SPICE-derived Azimuth_Position / Elevation_Position from the motor CKs.
#: GAIN is a full-rate merge with no motor attitude.
AZEL_RECIPES: frozenset[CalRecipe] = frozenset({CalRecipe.SWC, CalRecipe.LWC, CalRecipe.SOLAR})


@dataclass(frozen=True)
class CalEventSpec:
    """Specification for one ObsID's calibration combine: its step, products and recipe."""

    obsid: int
    step: ProcessingStepIdentifier
    cal_product: DataProductIdentifier
    #: The ObsID's own TRIMMED NOM-HK ProductID; one file of it is one calibration event.
    trimmed_product: DataProductIdentifier
    recipe: CalRecipe
    companion_products: tuple[DataProductIdentifier, ...]
    #: SPICE products furnished for Azimuth/Elevation; empty for a recipe without them.
    kernel_products: tuple[DataProductIdentifier, ...]
    #: Registry inputs staged on the manifest that cal-combine does not read.
    unread_products: tuple[DataProductIdentifier, ...]
    #: Time coordinate the product filename is stamped from; always
    #: :data:`CAL_PRODUCT_TIME_VARIABLE`.
    time_variable: str

    @property
    def label(self) -> str:
        """Prefix for error messages, naming the ObsID and its CAL product."""
        return f"cal-combine ObsID {self.obsid} ({self.cal_product.value})"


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


class BoardName(Enum):
    """Enum of valid board names"""

    P01 = "p01"
    P02 = "p02"
    P03 = "p03"
    PTEST = "pTest"
    EMFPE = "emfpe"


class ChannelName(Enum):
    """Enum of valid detector names"""

    TOTAL = "total"
    SHORTWAVE = "sw"
    LONGWAVE = "lw"
    SPLIT_SHORTWAVE = "ssw"


class DetectorTracePath(Enum):
    """Enum of valid detector circuit paths"""

    HEATER = "heater"
    THERMISTOR = "thermistor"


class DetectorType(Enum):
    """Enum of valid detector types"""

    ACTIVE = "active"
    REFERENCE = "reference"


class HousekeepingTemperatureCoefficient(Enum):
    """Enum of valid housekeeping temperature fields"""

    BENCH_COEFFICIENTS = "bench_coefficients"
    LT1000_COEFFICIENTS = "lt1000_coefficients"
    CAES_COEFFICIENTS = "caes_coefficients"
    HEATER_ADC_COEFFICIENTS = "heater_adc_coefficients"


class RadianceMethod(Enum):
    """Enum of valid radiance methods"""

    NUMERICAL = "numerical"
    PHYSICAL = "physical"


def find_channel_variable(rad_data: xr.Dataset, channel_enum: ChannelName) -> str | None:
    """
    Find the variable name in radiometer data corresponding to a channel enum.
    This function maps the last character of a variable in rad_data:
    0 = sw
    1 = total
    2 = lw
    3 = ssw

    Parameters
    ----------
    rad_data : xr.Dataset
        Radiometer sample dataset containing channel variables.
    channel_enum : ChannelName
        Channel enum identifier to search for.

    Returns
    -------
    str or None
        Variable name matching the channel enum, or None if not found.

    Notes
    -----
    Variable names are expected to have the channel identifier as the last character, e.g., 'ICIE__' for channel enum
    '1'.
    """
    for variable in rad_data.variables:
        if str(channel_enum) == str(variable)[-1]:
            return str(variable)
    return None


def get_channel_name_enum(channel_str: str) -> ChannelName | None:
    """
    Convert channel string to ChannelName enum.

    Maps a channel name string to its corresponding ChannelName enumeration value.
    'sw' = ChannelEnum.SHORTWAVE
    'lw = ChannelEnum.LONGWAVE
    'total' = ChannelEnum.TOTAL
    'ssw' = ChannelEnum.SPLIT_SHORTWAVE

    Parameters
    ----------
    channel_str : str
        Channel name as string (e.g., 'sw', 'lw', 'total', 'ssw').

    Returns
    -------
    ChannelName or None
        Corresponding ChannelName enum member, or None if no match is found.
    """
    for channel_name in ChannelName:
        if channel_str == channel_name.value:
            return channel_name
    return None
