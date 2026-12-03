"""Shared inputs for cal-combine unit tests: event specs and Libera filenames of their inputs."""

from libera_utils.constants import DataLevel, DataProductIdentifier, ProcessingStepIdentifier

from libera_rad.calibration.cal_registry import CAL_EVENT_BY_STEP

GAIN = CAL_EVENT_BY_STEP[ProcessingStepIdentifier.cal_combine_gain]
SOLAR_SSW_PRI = CAL_EVENT_BY_STEP[ProcessingStepIdentifier.cal_combine_solar_ssw_pri]
SOLAR_TOT_PRI = CAL_EVENT_BY_STEP[ProcessingStepIdentifier.cal_combine_solar_tot_pri]
SWC_405NM = CAL_EVENT_BY_STEP[ProcessingStepIdentifier.cal_combine_swc_405nm]


def product_file(product: DataProductIdentifier, start: str, end: str) -> str:
    """Return an S3 path of a Libera product file of ``product`` spanning ``start``-``end``."""
    level, extension = ("SPICE", "bc") if product.data_level is DataLevel.SPICE else ("L1A", "nc")
    return f"s3://bucket/LIBERA_{level}_{product.value}_V5-8-5_{start}_{end}_R20260410T000001000000.{extension}"


def swc_files(start: str = "20250101T030640", end: str = "20250101T031036") -> dict[DataProductIdentifier, str]:
    """Return one file per SWC-405NM input: its TRIMMED event, and daily L1A inputs and CKs for 2025-01-01."""
    day_start, day_end = "20250101T000000", "20250101T235959"
    files = {SWC_405NM.trimmed_product: product_file(SWC_405NM.trimmed_product, start, end)}
    for product in (*SWC_405NM.companion_products, *SWC_405NM.unread_products, *SWC_405NM.kernel_products):
        files[product] = product_file(product, day_start, day_end)
    return files
