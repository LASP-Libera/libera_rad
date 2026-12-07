"""ObsID-dispatched calibration product algorithm.

Invoked via ``libera-rad cal-combine <manifest>``. The input manifest names the run's
``cal_combine_*`` processing step in ``configuration["processing_step_id"]``, which fixes the
ObsID, its TRIMMED and CAL products and its inputs (``libera_utils.obsids``), and lists the
event's one TRIMMED NOM-HK file plus the ObsID's daily inputs.

SWC/LWC/SOLAR events always attach SPICE-derived Azimuth/Elevation from
AZROT-CK and ELSCAN-CK on the input manifest. Unlike L1B, cal-combine does
not honor ``configuration.use_geo``.
"""

from __future__ import annotations

import argparse
import logging
import os
from datetime import UTC, datetime
from pathlib import Path

from cloudpathlib import AnyPath, S3Path
from libera_utils import Manifest
from libera_utils.io.manifest import resolve_processing_step_id
from libera_utils.io.netcdf import write_libera_data_product
from libera_utils.logutil import configure_task_logging

from libera_rad.calibration.cal_registry import RAD_COMBINER_OBSIDS, get_cal_event_spec
from libera_rad.calibration.combiners.l1a_cal_event_utils import (
    CalInputFiles,
    add_input_files,
    attach_azimuth_elevation_positions,
    build_event_dataset,
    confirm_event_time_range,
    confirm_obsid_matches_hk,
    extract_nom_hk_dataset,
    read_all_cal_input_data,
    select_cal_input_files,
)
from libera_rad.calibration.constants import CAL_PRODUCT_TIME_VARIABLE, CalEventSpec
from libera_rad.config import get_cal_product_definition

logger = logging.getLogger(__name__)


def read_cal_combine_run(input_manifest: Manifest) -> tuple[CalEventSpec, CalInputFiles]:
    """Read a cal-combine run's processing step and event from its input manifest.

    The only place cal-combine reads its manifest: the step from
    ``configuration["processing_step_id"]``, the event and inputs from ``files``.

    Parameters
    ----------
    input_manifest : Manifest
        The run's input manifest.

    Returns
    -------
    CalEventSpec
        The step's ObsID, products and merge recipe.
    CalInputFiles
        The event's TRIMMED file, its time range, and the companion and kernel files.

    Raises
    ------
    ValueError
        If the configuration names no step or one that is not a radiometer ``cal_combine_*`` step,
        if the step's ObsID has no combine recipe, or if the files do not match the ObsID's inputs
        (see :func:`~libera_rad.calibration.combiners.l1a_cal_event_utils.select_cal_input_files`).
    """
    step = resolve_processing_step_id(input_manifest, None, RAD_COMBINER_OBSIDS, "cal-combine")
    event_spec = get_cal_event_spec(step)
    input_files = select_cal_input_files(input_manifest.files, event_spec)
    return event_spec, input_files


def algorithm(manifest_path: Path | S3Path | argparse.Namespace) -> Path | S3Path:
    """Run ObsID-dispatched calibration combine from an input manifest.

    Writes one CAL product file covering the TRIMMED file's time range, and an output manifest.
    Every input check runs before anything is written.

    Parameters
    ----------
    manifest_path : Path or S3Path or argparse.Namespace
        Path to the input manifest, or a Namespace with a ``.manifest`` attribute.

    Returns
    -------
    Path or S3Path
        Path to the written output manifest.

    Raises
    ------
    ValueError
        If ``PROCESSING_PATH`` is not set, if the manifest's step or files are not a valid
        cal-combine run (:func:`read_cal_combine_run`), if the TRIMMED NOM-HK carries another
        calibration ObsID, if a companion has no data in the event window, or if the product's
        time range would differ from the TRIMMED file's.
    """
    now = datetime.now(UTC)
    configure_task_logging(f"cal_combine_{now}")

    dropbox_path = os.getenv("PROCESSING_PATH")
    if not dropbox_path:
        raise ValueError("PROCESSING_PATH environment variable is not set")

    logger.info("Step 1: Reading the input manifest file")
    if isinstance(manifest_path, argparse.Namespace):
        manifest = AnyPath(manifest_path.manifest)
    else:
        manifest = AnyPath(manifest_path)
    input_manifest = Manifest.from_file(manifest)
    logger.info("Loaded manifest with %d files", len(input_manifest.files))

    event_spec, input_files = read_cal_combine_run(input_manifest)
    logger.info(
        "Resolved step %s: ObsID %d, product=%s, recipe=%s, event %s",
        event_spec.step,
        event_spec.obsid,
        event_spec.cal_product.value,
        event_spec.recipe.name,
        input_files.trimmed_file,
    )

    logger.info("Step 2: Reading input data")
    all_data = read_all_cal_input_data(input_files)

    logger.info("Step 3: Confirming NOM-HK ObsID matches the processing step")
    nom_hk = extract_nom_hk_dataset(all_data, event_spec)
    confirm_obsid_matches_hk(nom_hk, event_spec.obsid)

    logger.info("Step 4: Building %s calibration event dataset", event_spec.cal_product.value)
    cal_event = build_event_dataset(all_data, event_spec)
    # NOM-HK inputs carry their own ProductID; overwrite before product write.
    cal_event.attrs["ProductID"] = event_spec.cal_product.value

    if input_files.kernel_files:
        logger.info("Step 4b: Attaching Azimuth_Position / Elevation_Position")
        cal_event = attach_azimuth_elevation_positions(cal_event, input_files.kernel_files)
        # The kernels are real inputs to this product, so record them alongside the L1A granules
        cal_event = add_input_files(cal_event, input_files.kernel_files)

    confirm_event_time_range(cal_event, event_spec, input_files)

    logger.info("Step 5: Writing data product %s", event_spec.cal_product.value)
    product_definition = get_cal_product_definition(event_spec)
    output_file_path = write_libera_data_product(
        data_product_definition=product_definition,
        data=cal_event,
        output_path=dropbox_path,
        time_variable=CAL_PRODUCT_TIME_VARIABLE,
        strict=True,
    )

    logger.info("Step 6: Creating output manifest")
    output_manifest = Manifest.output_manifest_from_input_manifest(input_manifest)
    output_manifest.add_files(output_file_path.path)

    logger.info("Step 7: Writing the output manifest")
    output_manifest_filepath = output_manifest.write(dropbox_path)
    logger.info("Output manifest written to: %s", output_manifest_filepath)

    return output_manifest_filepath
