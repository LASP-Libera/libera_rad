"""Constants for libera_rad calibration and L1B radiance processing.

Holds the rad-side calibration merge recipes (which companion streams are merged into a CAL
product), combiner CCSDS field lists and L1B science enums. Matching each calibration ObsID in
``libera_utils.obsids`` to a recipe is :mod:`libera_rad.calibration.cal_registry`'s, which only
cal-combine imports.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import xarray as xr
from libera_utils.constants import DataProductIdentifier, ProcessingStepIdentifier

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
#: ``libera_utils.obsids.get_combiner_inputs``, less :data:`UNREAD_COMBINER_INPUTS`
#: (:mod:`libera_rad.calibration.cal_registry`).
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
