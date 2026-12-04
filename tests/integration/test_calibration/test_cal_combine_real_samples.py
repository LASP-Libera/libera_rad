"""End-to-end cal-combine tests against real TRIMMED L1A sample fixtures."""

from pathlib import Path

import numpy as np
import pytest
from libera_utils import Manifest
from libera_utils.io.filenaming import LiberaDataProductFilename

from libera_rad.calibration.cal_algorithm import algorithm
from libera_rad.calibration.cal_registry import RAD_COMBINER_OBSIDS, get_cal_event_spec
from tests.integration.test_calibration.cal_test_helpers import (
    assert_azimuth_elevation_positions,
    assert_cal_product_conformance,
    assert_companions_within_nom_hk_window,
    assert_filename_covers_data,
    assert_input_files_provenance,
    assert_sample_packet_axes_agree,
    build_cal_event_manifest,
    load_cal_netcdf,
)

_SAMPLE_ONE = Path("sample_one")
_SAMPLE_TWO = Path("sample_two")

_REAL_EVENTS = [
    pytest.param(
        _SAMPLE_TWO,
        512,
        [
            "LIBERA_L1A_NOM-HK-GAIN-TRIMMED_V5-8-5RC1_20280212T005109_20280212T005929_R20260718T220207000000.nc",
            "LIBERA_L1A_RAD-FULL-DECODED_V5-8-5RC1_20280212T005115_20280212T005929_R20260612T174745000000.nc",
            "LIBERA_L1A_CAL-FULL-DECODED_V5-8-5RC1_20280212T005518_20280212T005919_R20260612T174745000000.nc",
        ],
        id="gain-512",
    ),
    pytest.param(
        _SAMPLE_TWO,
        320,
        [
            "LIBERA_L1A_NOM-HK-LWC-310K-TRIMMED_V5-8-5RC1_20280212T000127_20280212T000735_R20260718T220207000000.nc",
            "LIBERA_L1A_RAD-SAMPLE-DECODED_V5-8-5RC1_20280212T000050_20280212T020052_R20260612T174745000000.nc",
            "LIBERA_L1A_PEC-SW-STAT-DECODED_V5-8-5RC1_20280212T000059_20280212T020011_R20260612T174745000000.nc",
            "LIBERA_L1A_PEV-SW-STAT-DECODED_V5-8-5RC1_20280212T000147_20280212T020019_R20260612T174745000000.nc",
        ],
        id="lwc-320",
    ),
    pytest.param(
        _SAMPLE_ONE,
        257,
        [
            "LIBERA_L1A_NOM-HK-SWC-405NM-TRIMMED_V5-8-5RC1_20280213T030640_20280213T031036_R20260718T213122000000.nc",
            "LIBERA_L1A_CAL-SAMPLE-DECODED_V5-8-5RC1_20280213T030614_20280213T031034_R20260612T174745000000.nc",
            "LIBERA_L1A_RAD-SAMPLE-DECODED_V5-8-5RC1_20280213T020114_20280213T040014_R20260612T174745000000.nc",
            "LIBERA_L1A_PEC-SW-STAT-DECODED_V5-8-5RC1_20280213T020149_20280213T040001_R20260612T174745000000.nc",
            "LIBERA_L1A_PEV-SW-STAT-DECODED_V5-8-5RC1_20280213T020154_20280213T035926_R20260612T174745000000.nc",
        ],
        id="swc-257",
    ),
    pytest.param(
        _SAMPLE_ONE,
        385,
        [
            "LIBERA_L1A_NOM-HK-SOLAR-TOT-PRI-TRIMMED_V5-8-5RC1_20280213T021710_20280213T021830_R20260718T213122000000.nc",
            "LIBERA_L1A_RAD-SAMPLE-DECODED_V5-8-5RC1_20280213T020114_20280213T040014_R20260612T174745000000.nc",
            "LIBERA_L1A_PEV-SW-STAT-DECODED_V5-8-5RC1_20280213T020154_20280213T035926_R20260612T174745000000.nc",
        ],
        id="solar-385",
    ),
    pytest.param(
        _SAMPLE_ONE,
        386,
        [
            "LIBERA_L1A_NOM-HK-SOLAR-LW-PRI-TRIMMED_V5-8-5RC1_20280213T035840_20280213T040000_R20260718T213122000000.nc",
            "LIBERA_L1A_RAD-SAMPLE-DECODED_V5-8-5RC1_20280213T020114_20280213T040014_R20260612T174745000000.nc",
            "LIBERA_L1A_PEV-SW-STAT-DECODED_V5-8-5RC1_20280213T020154_20280213T035926_R20260612T174745000000.nc",
        ],
        id="solar-386",
    ),
]


def _assert_source_obsids(dataset, obsid: int) -> None:
    source_obsids = dataset.attrs["source_obsids"]
    if isinstance(source_obsids, list | tuple | np.ndarray):
        assert list(source_obsids) == [obsid]
    else:
        assert int(source_obsids) == obsid


@pytest.mark.integration
@pytest.mark.parametrize("path_type", ["Local", "S3"], indirect=True)
@pytest.mark.parametrize(("sample_subdir", "obsid", "filenames"), _REAL_EVENTS)
def test_cal_combine_real_sample_event(
    test_l1a_cal_data_path,
    cal_io_paths,
    monkeypatch,
    sample_subdir: Path,
    obsid: int,
    filenames: list[str],
):
    """Run cal-combine on one real-event manifest and validate cropped output."""
    input_dir, output_dir = cal_io_paths
    event_spec = get_cal_event_spec(next(step for step, spec in RAD_COMBINER_OBSIDS.items() if spec.obsid == obsid))
    sample_dir = test_l1a_cal_data_path / sample_subdir
    needs_azel = bool(event_spec.kernel_products)
    spice_kernel_dir = sample_dir / f"obsid_{obsid}" if needs_azel else None

    manifest_path = build_cal_event_manifest(
        sample_dir,
        filenames,
        input_dir,
        configuration={"processing_step_id": str(event_spec.step)},
        spice_kernel_dir=spice_kernel_dir,
    )
    monkeypatch.setenv("PROCESSING_PATH", str(output_dir))

    output_manifest_path = algorithm(manifest_path)
    output_manifest = Manifest.from_file(output_manifest_path)
    assert len(output_manifest.files) == 1

    output_file = output_manifest.files[0]
    dataset = load_cal_netcdf(output_file)
    assert_cal_product_conformance(dataset, output_file, event_spec)
    assert_companions_within_nom_hk_window(dataset)
    assert_sample_packet_axes_agree(dataset)
    assert_filename_covers_data(dataset, output_file)
    output_parts = LiberaDataProductFilename.from_file_path(output_file).filename_parts
    trimmed_parts = LiberaDataProductFilename.from_file_path(filenames[0]).filename_parts
    assert (output_parts.utc_start, output_parts.utc_end) == (trimmed_parts.utc_start, trimmed_parts.utc_end)
    _assert_source_obsids(dataset, obsid)

    expected_inputs = list(filenames)
    if spice_kernel_dir is not None:
        expected_inputs += [path.name for path in sorted(spice_kernel_dir.glob("*.bc"))]
    assert_input_files_provenance(dataset, expected_inputs)

    if needs_azel:
        assert_azimuth_elevation_positions(dataset)
    else:
        assert "Azimuth_Position" not in dataset
        assert "Elevation_Position" not in dataset
