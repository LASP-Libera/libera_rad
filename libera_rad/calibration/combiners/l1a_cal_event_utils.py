"""L1A calibration event utilities — input selection, slicing, and event building.

Shared helpers for ObsID-dispatched calibration products:

- Check a calibration input manifest's files against the ObsID's inputs and select them
- Load the decoded L1A datasets
- Confirm the TRIMMED NOM-HK granule carries the step's ObsID
- Slice companion products to the NOM-HK event window
- Merge the selected streams into one calibration event dataset
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from cloudpathlib import S3Path
from libera_utils import smart_open
from libera_utils.constants import DataProductIdentifier, PartitionScheme
from libera_utils.io.filenaming import LiberaDataProductFilename
from libera_utils.l1a.packet_slicing import find_sample_dims, slice_l1a_dataset_to_time_window
from libera_utils.libera_spice.kernel_manager import KernelManager

from libera_rad import geolocation
from libera_rad.calibration.cal_registry import RAD_CAL_OBSIDS
from libera_rad.calibration.combiners.l1a_combine import merge_l1a_decoded_datasets
from libera_rad.calibration.constants import CalEventSpec
from libera_rad.version import version as libera_rad_version

logger = logging.getLogger(__name__)

#: Global attribute listing the granules this product was built from.
_INPUT_FILES_ATTR = "input_files"
_RAD_SAMPLE_FPE_TIME = "RAD_SAMPLE_FPE_TIME"
_AZIMUTH_POSITION = "Azimuth_Position"
_ELEVATION_POSITION = "Elevation_Position"
#: Format of a filename time; the event partition key format, to the second.
_FILENAME_TIME_FORMAT = PartitionScheme.EVENT.key_format


@dataclass(frozen=True)
class CalInputFiles:
    """The files of one calibration combine, selected from its input manifest."""

    #: The event's TRIMMED NOM-HK file.
    trimmed_file: str
    #: Event start and end, from the TRIMMED filename (UTC, to the second).
    event_start: datetime
    event_end: datetime
    #: One file per companion product, in recipe order.
    companion_files: tuple[str, ...]
    #: One file per SPICE product, in furnish order; empty for a recipe without Azimuth/Elevation.
    kernel_files: tuple[str, ...]


def select_cal_input_files(files: Sequence[str], event_spec: CalEventSpec) -> CalInputFiles:
    """Check a manifest's files against the ObsID's inputs and select the ones cal-combine reads.

    The manifest must hold exactly one file of the ObsID's TRIMMED product (the event), exactly
    one of each companion and SPICE product the recipe reads, at most one of each staged product
    it does not read (AXIS-SAMPLE), and nothing else. Files are told apart by the ProductID in
    their names, not by position.

    Parameters
    ----------
    files : collections.abc.Sequence[str]
        The input manifest's file paths.
    event_spec : CalEventSpec
        ObsID-specific calibration event specification.

    Returns
    -------
    CalInputFiles
        The TRIMMED file, its event range, and the companion and kernel files.

    Raises
    ------
    ValueError
        If a file is not named as a Libera data product (raised by ``LiberaDataProductFilename``),
        or, with a message naming the ObsID, if a file's product is not an input of the ObsID, if the
        event's TRIMMED filename spans more than one UTC day, if a required product is missing or has
        more than one file, or if a daily input's applicable date is not the event's day.
    """
    allowed = (
        event_spec.trimmed_product,
        *event_spec.companion_products,
        *event_spec.kernel_products,
        *event_spec.unread_products,
    )
    by_product: dict[DataProductIdentifier, list[str]] = {product: [] for product in allowed}
    for file in files:
        product = LiberaDataProductFilename.from_file_path(file).data_product_id
        if product not in by_product:
            raise ValueError(
                f"{event_spec.label}: input {Path(str(file)).name} is a {product.value} file, which is not an "
                f"input of this ObsID; expected only {[p.value for p in allowed]}"
            )
        by_product[product].append(file)

    # Checked before the per-product counts, so an event across midnight, staged with each day's
    # daily inputs, is reported as such rather than as a doubled input.
    for trimmed_file in by_product[event_spec.trimmed_product]:
        parts = LiberaDataProductFilename.from_file_path(trimmed_file).filename_parts
        if parts.utc_start.date() != parts.utc_end.date():
            # TODO[LIBSDC-902]: combine events that cross UTC midnight once libera_utils can join a
            # product's decoded L1A granules across days.
            raise ValueError(
                f"{event_spec.label}: event {Path(str(trimmed_file)).name} crosses UTC midnight "
                f"({parts.utc_start:%Y-%m-%dT%H:%M:%S} to {parts.utc_end:%Y-%m-%dT%H:%M:%S}); cal-combine does not "
                f"yet join daily inputs across days"
            )

    for product, product_files in by_product.items():
        required = product not in event_spec.unread_products
        if required and not product_files:
            raise ValueError(f"{event_spec.label}: the input manifest has no {product.value} file")
        if len(product_files) > 1:
            names = ", ".join(Path(str(name)).name for name in product_files)
            raise ValueError(
                f"{event_spec.label}: the input manifest has {len(product_files)} {product.value} files ({names}); "
                f"cal-combine takes one calibration event within one UTC day, so one file per product"
            )

    trimmed_file = by_product[event_spec.trimmed_product][0]
    parts = LiberaDataProductFilename.from_file_path(trimmed_file).filename_parts
    event_day = parts.utc_start.date()
    for product, product_files in by_product.items():
        if product is event_spec.trimmed_product:
            continue
        for daily_file in product_files:
            daily_date = LiberaDataProductFilename.from_file_path(daily_file).applicable_date
            if daily_date != event_day:
                raise ValueError(
                    f"{event_spec.label}: daily input {Path(str(daily_file)).name} is for {daily_date}, but the event "
                    f"{Path(str(trimmed_file)).name} is on {event_day}"
                )

    return CalInputFiles(
        trimmed_file=trimmed_file,
        event_start=parts.utc_start,
        event_end=parts.utc_end,
        companion_files=tuple(by_product[product][0] for product in event_spec.companion_products),
        kernel_files=tuple(by_product[product][0] for product in event_spec.kernel_products),
    )


def read_all_cal_input_data(input_files: CalInputFiles) -> dict[str, xr.Dataset]:
    """Load the TRIMMED NOM-HK and companion datasets of one calibration combine.

    Parameters
    ----------
    input_files : CalInputFiles
        Files selected by :func:`select_cal_input_files`.

    Returns
    -------
    dict of {str : xr.Dataset}
        Decoded L1A datasets keyed by file path, TRIMMED NOM-HK first.

    Raises
    ------
    Exception
        If any NetCDF file cannot be opened or is invalid.
    """
    all_data: dict[str, xr.Dataset] = {}
    file_names = (input_files.trimmed_file, *input_files.companion_files)
    for i, file_name in enumerate(file_names):
        logger.info("Reading file %d/%d: %s", i + 1, len(file_names), file_name)
        with smart_open(file_name) as file_handle:
            all_data[file_name] = xr.open_dataset(file_handle, decode_times=True).load()
    return all_data


def attach_azimuth_elevation_positions(
    cal_event: xr.Dataset,
    dynamic_kernel_sources: Sequence[str | Path | S3Path],
) -> xr.Dataset:
    """Attach SPICE-derived ``Azimuth_Position`` / ``Elevation_Position`` on FPE time.

    Parameters
    ----------
    cal_event : xr.Dataset
        Merged SWC/LWC/SOLAR calibration event dataset.
    dynamic_kernel_sources : sequence of str, Path, or S3Path
        AZROT-CK and ELSCAN-CK paths from the input manifest.

    Returns
    -------
    xr.Dataset
        ``cal_event`` with ``Azimuth_Position`` and ``Elevation_Position`` assigned.

    Raises
    ------
    ValueError
        If ``RAD_SAMPLE_FPE_TIME`` is missing or kernel sources are empty.
    """
    if _RAD_SAMPLE_FPE_TIME not in cal_event:
        raise ValueError(f"Calibration event dataset is missing {_RAD_SAMPLE_FPE_TIME}")

    timestamps = np.asarray(cal_event[_RAD_SAMPLE_FPE_TIME].values)
    if not dynamic_kernel_sources:
        raise ValueError("SPICE kernel sources are required for Azimuth_Position / Elevation_Position")

    with KernelManager() as km:
        km.load_libera_dynamic_kernels(dynamic_kernel_sources, needs_naif_kernels=True, needs_static_kernels=True)
        azimuth, elevation = geolocation.calculate_azimuth_elevation_for_timestamps(km, timestamps)

    cal_event = cal_event.assign(
        {
            _AZIMUTH_POSITION: (_RAD_SAMPLE_FPE_TIME, np.asarray(azimuth, dtype=np.float32)),
            _ELEVATION_POSITION: (_RAD_SAMPLE_FPE_TIME, np.asarray(elevation, dtype=np.float32)),
        }
    )
    return cal_event


def extract_named_nom_hk_dataset(all_data: dict[str, xr.Dataset], event_spec: CalEventSpec) -> tuple[str, xr.Dataset]:
    """Return the ``(filename, dataset)`` of the event's TRIMMED NOM-HK granule.

    The trimmed granule is what defines the calibration event: it carries one ObsID, and its
    packet time range is the window every companion is cropped to.

    Exactly one granule must be present. ``nom_hk_trim`` writes one file per occurrence of an
    ObsID, so two granules of one TRIMMED product are two events.

    Parameters
    ----------
    all_data : dict of {str : xr.Dataset}
        Decoded L1A datasets keyed by filename.
    event_spec : CalEventSpec
        ObsID-specific calibration event specification.

    Returns
    -------
    tuple of (str, xr.Dataset)
        Source filename and TRIMMED NOM-HK dataset for the event.

    Raises
    ------
    ValueError
        If the ObsID's TRIMMED NOM-HK product is absent from the inputs, or if more than one of
        its granules is present.
    """
    product_id = event_spec.trimmed_product
    matches = [
        (file_name, dataset)
        for file_name, dataset in all_data.items()
        if LiberaDataProductFilename.from_file_path(file_name).data_product_id == product_id.value
    ]
    if not matches:
        raise ValueError(
            f"{event_spec.label}: no {product_id.value} granule in the input files; cal-combine requires the "
            f"trimmed NOM-HK granule that defines the calibration event"
        )
    if len(matches) > 1:
        raise ValueError(
            f"{event_spec.label}: input manifest carries {len(matches)} {product_id.value} granules; cal-combine "
            f"expects one NOM-HK granule per calibration event: "
            f"{', '.join(Path(str(name)).name for name, _ in matches)}"
        )
    file_name, dataset = matches[0]
    logger.info("Using NOM-HK input product %s from %s", product_id.value, file_name)
    return file_name, dataset


def extract_nom_hk_dataset(all_data: dict[str, xr.Dataset], event_spec: CalEventSpec) -> xr.Dataset:
    """Return the event's TRIMMED NOM-HK dataset.

    Parameters
    ----------
    all_data : dict of {str : xr.Dataset}
        Decoded L1A datasets keyed by filename.
    event_spec : CalEventSpec
        ObsID-specific calibration event specification.

    Returns
    -------
    xr.Dataset
        NOM-HK dataset for the event.
    """
    return extract_named_nom_hk_dataset(all_data, event_spec)[1]


def confirm_obsid_matches_hk(nom_hk: xr.Dataset, expected_obsid: int) -> None:
    """Fail-closed confirmation that the TRIMMED NOM-HK carries the step's ObsID and no other.

    Parameters
    ----------
    nom_hk : xr.Dataset
        TRIMMED NOM-HK dataset containing ``ICIE__SW_OBSID_RAD``.
    expected_obsid : int
        ObsID of the run's processing step.

    Raises
    ------
    ValueError
        If ``ICIE__SW_OBSID_RAD`` is missing, does not hold ``expected_obsid``, or holds another
        radiometer calibration ObsID.
    """
    if "ICIE__SW_OBSID_RAD" not in nom_hk:
        raise ValueError("NOM-HK dataset is missing ICIE__SW_OBSID_RAD required for ObsID confirmation")
    obsids = np.unique(nom_hk["ICIE__SW_OBSID_RAD"].values)
    present_cal = sorted(int(o) for o in obsids if int(o) in RAD_CAL_OBSIDS)
    if expected_obsid not in present_cal:
        raise ValueError(
            f"ObsID confirmation failed: ObsID {expected_obsid} not found in "
            f"NOM-HK ICIE__SW_OBSID_RAD values {obsids.tolist()}"
        )
    other_cal = [o for o in present_cal if o != expected_obsid]
    if other_cal:
        raise ValueError(
            f"ObsID confirmation failed: NOM-HK contains additional calibration ObsIDs {other_cal}; "
            f"expected only {expected_obsid}"
        )
    logger.info("Confirmed NOM-HK ObsIDs are consistent with ObsID %d", expected_obsid)


def nom_hk_event_window(nom_hk: xr.Dataset) -> tuple[np.datetime64, np.datetime64]:
    """Return inclusive ``(t0, t1)`` bounds from NOM-HK ``PACKET_ICIE_TIME``.

    Parameters
    ----------
    nom_hk : xr.Dataset
        NOM-HK dataset for the calibration event.

    Returns
    -------
    tuple of np.datetime64
        Inclusive event window start and end.

    Raises
    ------
    ValueError
        If ``PACKET_ICIE_TIME`` is missing or empty.
    """
    if "PACKET_ICIE_TIME" not in nom_hk:
        raise ValueError("NOM-HK dataset is missing PACKET_ICIE_TIME required for event-window slicing")
    times = nom_hk["PACKET_ICIE_TIME"].values
    if times.size == 0:
        raise ValueError("NOM-HK dataset has no packets; cannot derive an event window")
    return np.datetime64(times.min()), np.datetime64(times.max())


def _extract_named_input_dataset(
    all_data: dict[str, xr.Dataset], product_id: DataProductIdentifier, event_spec: CalEventSpec
) -> tuple[str, xr.Dataset]:
    """Return the ``(filename, dataset)`` matching ``product_id`` from the loaded inputs."""
    for file_name in all_data:
        if LiberaDataProductFilename.from_file_path(file_name).data_product_id == product_id.value:
            return file_name, all_data[file_name]
    raise ValueError(f"{event_spec.label}: no {product_id.value} dataset in the input files")


def select_and_slice_event_inputs(
    all_data: dict[str, xr.Dataset],
    event_spec: CalEventSpec,
) -> tuple[list[xr.Dataset], list[str]]:
    """Select NOM-HK plus companions and slice companions to the event window.

    Companions are sliced by
    :func:`~libera_utils.l1a.packet_slicing.slice_l1a_dataset_to_time_window`, which selects
    whole packets on *sample* time where sample axes exist and renumbers each
    ``*_packet_index`` from 0 against the surviving packet axis.

    Parameters
    ----------
    all_data : dict of {str : xr.Dataset}
        Decoded L1A datasets keyed by filename.
    event_spec : CalEventSpec
        ObsID-specific calibration event specification.

    Returns
    -------
    list of xr.Dataset
        ``[nom_hk, *sliced_companions]`` suitable for
        :func:`~libera_rad.calibration.combiners.l1a_combine.merge_l1a_decoded_datasets`.
    list of str
        Filenames of the L1A inputs used, NOM-HK first, for the product's ``input_files``.

    Raises
    ------
    ValueError
        If NOM-HK or any required companion product is missing, or if the
        NOM-HK window cannot be derived.
    """
    nom_hk_file_name, nom_hk = extract_named_nom_hk_dataset(all_data, event_spec)

    t0, t1 = nom_hk_event_window(nom_hk)
    logger.info("Slicing companions to event window: [%s — %s]", t0, t1)

    sliced_companions: list[xr.Dataset] = []
    input_file_names: list[str] = [nom_hk_file_name]
    for product_id in event_spec.companion_products:
        companion_file_name, companion = _extract_named_input_dataset(all_data, product_id, event_spec)
        sliced = slice_l1a_dataset_to_time_window(companion, t0, t1)
        sample_dims = sorted(find_sample_dims(companion))
        logger.info(
            "%s: %d / %d packets selected%s",
            product_id.value,
            sliced.sizes.get("PACKET", 0),
            companion.sizes.get("PACKET", 0),
            "".join(f", {sliced.sizes[dim]} / {companion.sizes[dim]} {dim} samples" for dim in sample_dims),
        )
        empty_dims = [dim for dim in ("PACKET", *sample_dims) if sliced.sizes.get(dim, 0) == 0]
        if empty_dims:
            raise ValueError(
                f"{event_spec.label}: companion product {product_id.value} has no data on "
                f"{', '.join(empty_dims)} inside NOM-HK event window [{t0} — {t1}]"
            )
        sliced_companions.append(sliced)
        input_file_names.append(companion_file_name)

    return [nom_hk, *sliced_companions], input_file_names


def _merge_event_streams(all_data: dict[str, xr.Dataset], event_spec: CalEventSpec) -> xr.Dataset:
    """Slice companions to the NOM-HK window and merge streams."""
    inputs, input_file_names = select_and_slice_event_inputs(all_data, event_spec)
    merged = merge_l1a_decoded_datasets(inputs)
    merged.attrs[_INPUT_FILES_ATTR] = [Path(str(name)).name for name in input_file_names]
    return merged


def build_event_dataset(all_data: dict[str, xr.Dataset], event_spec: CalEventSpec) -> xr.Dataset:
    """Build one ObsID calibration event dataset for ``event_spec.trimmed_product``.

    Every recipe uses the same select → slice → merge path.

    Sets ``source_obsids``, ``algorithm_version`` and ``date_created`` so every recipe writes a
    uniform product header. ``date_created`` must be set here because the merge inherits its
    attributes from the NOM-HK input, whose timestamp is the Step-1 trim's, not this run's.

    Parameters
    ----------
    all_data : dict of {str : xr.Dataset}
        Decoded L1A datasets keyed by filename.
    event_spec : CalEventSpec
        ObsID-specific calibration event specification.

    Returns
    -------
    xr.Dataset
        Merged calibration event dataset.
    """
    logger.info("Creating %s calibration event dataset (ObsID %d)", event_spec.trimmed_product.value, event_spec.obsid)
    event = _merge_event_streams(all_data, event_spec)
    event.attrs["source_obsids"] = [event_spec.obsid]
    event.attrs["algorithm_version"] = libera_rad_version()
    event.attrs["date_created"] = datetime.now(tz=UTC).isoformat()
    return event


def add_input_files(cal_event: xr.Dataset, file_names: Sequence[str | Path | S3Path]) -> xr.Dataset:
    """Append granule names to the product's ``input_files`` attribute, de-duplicated.

    Used for inputs that are only known outside the event builder, such as the SPICE kernels
    furnished for Azimuth/Elevation.

    Parameters
    ----------
    cal_event : xr.Dataset
        Calibration event dataset.
    file_names : sequence of str, Path, or S3Path
        Paths to record; only the basename is stored.

    Returns
    -------
    xr.Dataset
        ``cal_event`` with its ``input_files`` attribute extended.
    """
    existing = list(cal_event.attrs.get(_INPUT_FILES_ATTR, []))
    for name in file_names:
        base_name = Path(str(name)).name
        if base_name not in existing:
            existing.append(base_name)
    cal_event.attrs[_INPUT_FILES_ATTR] = existing
    return cal_event


def confirm_event_time_range(cal_event: xr.Dataset, event_spec: CalEventSpec, input_files: CalInputFiles) -> None:
    """Confirm the product will be named with its TRIMMED file's time range.

    The product filename is stamped from the minimum and maximum of ``event_spec.time_variable``
    at one-second resolution, so those must equal the TRIMMED filename's start and end: a CAL
    file covers exactly its calibration event.

    Parameters
    ----------
    cal_event : xr.Dataset
        Merged calibration event dataset, before it is written.
    event_spec : CalEventSpec
        ObsID-specific calibration event specification.
    input_files : CalInputFiles
        The run's selected inputs, carrying the TRIMMED filename's range.

    Raises
    ------
    ValueError
        If ``event_spec.time_variable`` is missing, or its range differs from the TRIMMED
        filename's.
    """
    if event_spec.time_variable not in cal_event:
        raise ValueError(f"{event_spec.label}: calibration event dataset is missing {event_spec.time_variable}")
    times = cal_event[event_spec.time_variable].values
    product_range = tuple(pd.Timestamp(t).strftime(_FILENAME_TIME_FORMAT) for t in (times.min(), times.max()))
    event_range = tuple(t.strftime(_FILENAME_TIME_FORMAT) for t in (input_files.event_start, input_files.event_end))
    if product_range != event_range:
        raise ValueError(
            f"{event_spec.label}: {event_spec.time_variable} spans {product_range[0]}-{product_range[1]}, but the "
            f"TRIMMED file {Path(str(input_files.trimmed_file)).name} names {event_range[0]}-{event_range[1]}"
        )
