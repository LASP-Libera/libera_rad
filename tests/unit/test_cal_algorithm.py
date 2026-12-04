"""Unit tests for the manifest-dispatched cal_algorithm."""

from unittest.mock import patch

import numpy as np
import pytest
import xarray as xr
from libera_utils import Manifest, ManifestType
from libera_utils.constants import DataProductIdentifier, ProcessingStepIdentifier

from libera_rad.calibration.cal_algorithm import algorithm, read_cal_combine_run
from libera_rad.calibration.combiners.l1a_cal_event_utils import confirm_obsid_matches_hk
from tests.unit.cal_test_helpers import GAIN, SWC_405NM, product_file, swc_files


def input_manifest(files: list[str], step: str | None) -> Manifest:
    """Return an input manifest naming ``step``, or no step when it is None."""
    configuration = {} if step is None else {"processing_step_id": step}
    return Manifest(manifest_type=ManifestType.INPUT, files=files, configuration=configuration)


class TestReadCalCombineRun:
    """The step comes from the configuration, the event from the files."""

    def test_step_selects_obsid_products_and_event(self):
        files = swc_files()
        event_spec, input_files = read_cal_combine_run(input_manifest(list(files.values()), "cal-combine-swc-405nm"))

        assert event_spec == SWC_405NM
        assert event_spec.obsid == 257
        assert event_spec.cal_product is DataProductIdentifier.cal_swc_405nm
        assert input_files.trimmed_file == files[DataProductIdentifier.l1a_icie_nom_hk_swc_405nm_trimmed]

    def test_missing_step_raises(self):
        with pytest.raises(ValueError, match="No cal-combine processing step was given"):
            read_cal_combine_run(input_manifest(list(swc_files().values()), None))

    def test_step_that_is_not_a_radiometer_combiner_raises(self):
        with pytest.raises(ValueError, match="'l1b-rad' is not a cal-combine processing step"):
            read_cal_combine_run(input_manifest(list(swc_files().values()), str(ProcessingStepIdentifier.l1b_rad)))

    def test_step_without_recipe_raises_naming_obsid(self):
        step = str(ProcessingStepIdentifier.cal_combine_lunar_north_pole)
        with pytest.raises(ValueError, match=r"ObsID 449 .* has combiner inputs \[\] .* match no libera_rad"):
            read_cal_combine_run(input_manifest(list(swc_files().values()), step))

    def test_trimmed_file_of_another_obsid_raises(self):
        """The 365 nm step handed a 405 nm event: the manifest has no event of its own ObsID."""
        with pytest.raises(ValueError, match="ObsID 256 .*NOM-HK-SWC-405NM-TRIMMED file, which is not an input"):
            read_cal_combine_run(input_manifest(list(swc_files().values()), "cal-combine-swc-365nm"))


class TestAlgorithmWritesNothingOnFailure:
    """A run that fails on its inputs leaves no product and no output manifest."""

    def test_companion_without_data_in_window_writes_nothing(self, tmp_path, monkeypatch):
        files = swc_files()
        manifest_path = input_manifest(list(files.values()), "cal-combine-swc-405nm").write(tmp_path)
        output_dir = tmp_path / "out"
        output_dir.mkdir()
        monkeypatch.setenv("PROCESSING_PATH", str(output_dir))

        event_times = np.array(["2025-01-01T03:06:40", "2025-01-01T03:10:36"], dtype="datetime64[ns]")
        other_times = np.array(["2025-01-01T12:00:00", "2025-01-01T12:00:01"], dtype="datetime64[ns]")
        nom_hk = xr.Dataset(
            {"ICIE__SW_OBSID_RAD": ("PACKET", np.array([257, 257], dtype=np.int32))},
            coords={"PACKET_ICIE_TIME": ("PACKET", event_times)},
        )
        all_data = {files[SWC_405NM.trimmed_product]: nom_hk}
        for product in SWC_405NM.companion_products:
            all_data[files[product]] = xr.Dataset(
                {"X": ("PACKET", np.arange(2)), "PKT_APID": ("PACKET", np.full(2, product.associated_apid.value))},
                coords={"PACKET_ICIE_TIME": ("PACKET", other_times)},
            )

        with (
            patch("libera_rad.calibration.cal_algorithm.read_all_cal_input_data", return_value=all_data),
            pytest.raises(
                ValueError, match="ObsID 257 \\(SWC-405NM\\): companion product CAL-SAMPLE-DECODED has no data"
            ),
        ):
            algorithm(manifest_path)

        assert list(output_dir.iterdir()) == []

    def test_product_range_differing_from_trimmed_range_writes_nothing(self, tmp_path, monkeypatch):
        """The range check is the last gate before the write; failing it leaves the output empty."""
        trimmed = product_file(GAIN.trimmed_product, "20250101T005109", "20250101T005929")
        daily = [product_file(p, "20250101T000000", "20250101T235959") for p in GAIN.companion_products]
        manifest_path = input_manifest([trimmed, *daily], "cal-combine-gain").write(tmp_path)
        output_dir = tmp_path / "out"
        output_dir.mkdir()
        monkeypatch.setenv("PROCESSING_PATH", str(output_dir))

        nom_hk = xr.Dataset(
            {"ICIE__SW_OBSID_RAD": ("PACKET", np.array([512], dtype=np.int32))},
            coords={"PACKET_ICIE_TIME": ("PACKET", np.array(["2025-01-01T00:51:09"], dtype="datetime64[ns]"))},
        )
        shifted_event = xr.Dataset(
            coords={
                "NOM_HK_PACKET_ICIE_TIME": (
                    "NOM_HK_PACKET",
                    np.array(["2025-01-01T00:51:10", "2025-01-01T00:59:29"], dtype="datetime64[ns]"),
                )
            }
        )

        with (
            patch("libera_rad.calibration.cal_algorithm.read_all_cal_input_data", return_value={trimmed: nom_hk}),
            patch("libera_rad.calibration.cal_algorithm.build_event_dataset", return_value=shifted_event),
            patch("libera_rad.calibration.cal_algorithm.write_libera_data_product") as mock_write,
            pytest.raises(ValueError, match="ObsID 512 \\(GAIN\\): .*spans 20250101T005110-20250101T005929"),
        ):
            algorithm(manifest_path)

        mock_write.assert_not_called()
        assert list(output_dir.iterdir()) == []


class TestConfirmObsidMatchesHk:
    """Tests for fail-closed HK ObsID confirmation."""

    def test_accepts_matching_obsid(self):
        nom_hk = xr.Dataset({"ICIE__SW_OBSID_RAD": ("PACKET", np.array([512, 512], dtype=np.int32))})
        confirm_obsid_matches_hk(nom_hk, 512)

    def test_accepts_filler_obsids_with_expected_cal(self):
        nom_hk = xr.Dataset({"ICIE__SW_OBSID_RAD": ("PACKET", np.array([2, 512, 2], dtype=np.int32))})
        confirm_obsid_matches_hk(nom_hk, 512)

    def test_rejects_missing_expected_obsid(self):
        nom_hk = xr.Dataset({"ICIE__SW_OBSID_RAD": ("PACKET", np.array([2, 3], dtype=np.int32))})
        with pytest.raises(ValueError, match="ObsID 512 not found"):
            confirm_obsid_matches_hk(nom_hk, 512)

    def test_rejects_additional_cal_obsid(self):
        nom_hk = xr.Dataset({"ICIE__SW_OBSID_RAD": ("PACKET", np.array([320, 321], dtype=np.int32))})
        with pytest.raises(ValueError, match="additional calibration ObsIDs"):
            confirm_obsid_matches_hk(nom_hk, 320)

    def test_rejects_unsupported_cal_obsid_alongside(self):
        """A lunar ObsID has no recipe but is still a calibration ObsID that must not be mixed in."""
        nom_hk = xr.Dataset({"ICIE__SW_OBSID_RAD": ("PACKET", np.array([320, 448], dtype=np.int32))})
        with pytest.raises(ValueError, match=r"additional calibration ObsIDs \[448\]"):
            confirm_obsid_matches_hk(nom_hk, 320)
