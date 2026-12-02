"""Unit tests for L1A calibration event utilities."""

from unittest.mock import patch

import numpy as np
import pytest
import xarray as xr
from libera_utils.constants import DataProductIdentifier, LiberaApid, ProcessingStepIdentifier

from libera_rad.calibration.combiners import l1a_cal_event_utils as utils
from libera_rad.calibration.constants import CAL_EVENT_BY_STEP

GAIN = CAL_EVENT_BY_STEP[ProcessingStepIdentifier.cal_combine_gain]
SOLAR_SSW_PRI = CAL_EVENT_BY_STEP[ProcessingStepIdentifier.cal_combine_solar_ssw_pri]
SOLAR_TOT_PRI = CAL_EVENT_BY_STEP[ProcessingStepIdentifier.cal_combine_solar_tot_pri]


def make_sample_companion(
    group: str,
    packet_times: np.ndarray,
    samples_per_packet: int = 2,
    sample_times: np.ndarray | None = None,
    with_packet_index: bool = True,
) -> xr.Dataset:
    """Build a decoded companion in real product shape: samples on their own axis.

    Real decoded L1A products put sample data on a 1-D ``<group>_FPE_TIME`` axis laid out
    packet-major, with a ``<group>_packet_index`` variable recording which packet each sample
    came from. They never carry 2-D (packet, sample) variables.

    Parameters
    ----------
    group : str
        Sample group prefix, e.g. ``"RAD_FULL"``.
    packet_times : np.ndarray
        Packet timestamps, one per packet.
    samples_per_packet : int
        Samples each packet expands to.
    sample_times : np.ndarray or None
        Sample timestamps. Defaults to tracking packet time so the two clocks agree.
    with_packet_index : bool
        Whether to include the ``<group>_packet_index`` variable, as real products do.

    Returns
    -------
    xr.Dataset
        Decoded-shaped companion Dataset.
    """
    sample_dim = f"{group}_FPE_TIME"
    n_packets = packet_times.size
    if sample_times is None:
        sample_times = np.repeat(packet_times, samples_per_packet)
    data_vars = {f"{group}_SIGNAL": (sample_dim, np.arange(n_packets * samples_per_packet, dtype=np.float32))}
    if with_packet_index:
        data_vars[f"{group}_packet_index"] = (
            sample_dim,
            np.repeat(np.arange(n_packets, dtype=np.int64), samples_per_packet),
        )
    return xr.Dataset(
        data_vars,
        coords={
            "PACKET_ICIE_TIME": ("PACKET", packet_times),
            sample_dim: (sample_dim, sample_times),
        },
    )


class TestSelectAndSliceEventInputs:
    """Tests for select_and_slice_event_inputs."""

    def test_selects_companions_and_slices_fpe_dims(self):
        event_spec = GAIN
        times = np.array(
            [
                "2025-01-01T00:00:00",
                "2025-01-01T00:01:00",
                "2025-01-01T00:02:00",
                "2025-01-01T00:03:00",
            ],
            dtype="datetime64[ns]",
        )
        nom_hk = xr.Dataset(
            {"ICIE__SW_OBSID_RAD": ("PACKET", np.array([512, 512], dtype=np.int32))},
            coords={"PACKET_ICIE_TIME": ("PACKET", times[1:3])},
        )
        rad_full = make_sample_companion("RAD_FULL", times, samples_per_packet=2)
        cal_full = make_sample_companion("CAL_FULL", times, samples_per_packet=2)
        all_data = {
            "LIBERA_L1A_NOM-HK-GAIN-TRIMMED_V5-8-5_20250101T000100_20250101T000200_R20260410T000001000000.nc": nom_hk,
            "LIBERA_L1A_RAD-FULL-DECODED_V5-8-5_20250101T000000_20250101T000300_R20260410T000001000000.nc": rad_full,
            "LIBERA_L1A_CAL-FULL-DECODED_V5-8-5_20250101T000000_20250101T000300_R20260410T000001000000.nc": cal_full,
            "LIBERA_L1A_PEC-SW-STAT-DECODED_V5-8-5_20250101T000000_20250101T000300"
            "_R20260410T000001000000.nc": xr.Dataset(),
        }

        inputs, input_file_names = utils.select_and_slice_event_inputs(all_data, event_spec)
        assert len(inputs) == 3
        assert inputs[0] is nom_hk
        # 2 packets inside the NOM-HK window, each contributing both of its samples.
        assert inputs[1].sizes["PACKET"] == 2
        assert inputs[1].sizes["RAD_FULL_FPE_TIME"] == 4
        assert inputs[2].sizes["PACKET"] == 2
        assert inputs[2].sizes["CAL_FULL_FPE_TIME"] == 4

        # Only the products actually used are reported, NOM-HK first; the unused PEC-SW-STAT
        # file on the manifest is not an input to a gain product.
        assert [name.split("_")[2] for name in input_file_names] == [
            "NOM-HK-GAIN-TRIMMED",
            "RAD-FULL-DECODED",
            "CAL-FULL-DECODED",
        ]

    def test_packet_index_is_renumbered_from_zero(self):
        """Trimmed companions must carry a 0-based index into their own packet axis."""
        event_spec = GAIN
        times = np.arange(
            np.datetime64("2025-01-01T00:00:00", "ns"),
            np.datetime64("2025-01-01T00:00:10", "ns"),
            np.timedelta64(1, "s"),
        )
        nom_hk = xr.Dataset(
            {"ICIE__SW_OBSID_RAD": ("PACKET", np.full(3, 512, dtype=np.int32))},
            coords={"PACKET_ICIE_TIME": ("PACKET", times[4:7])},
        )
        all_data = {
            "LIBERA_L1A_NOM-HK-GAIN-TRIMMED_V5-8-5_20250101T000004_20250101T000006_R20260410T000001000000.nc": nom_hk,
            "LIBERA_L1A_RAD-FULL-DECODED_V5-8-5_20250101T000000_20250101T000009_R20260410T000001000000.nc": (
                make_sample_companion("RAD_FULL", times, samples_per_packet=3)
            ),
            "LIBERA_L1A_CAL-FULL-DECODED_V5-8-5_20250101T000000_20250101T000009_R20260410T000001000000.nc": (
                make_sample_companion("CAL_FULL", times, samples_per_packet=3)
            ),
        }

        inputs, _ = utils.select_and_slice_event_inputs(all_data, event_spec)
        rad_full = inputs[1]
        assert rad_full.sizes["PACKET"] == 3
        # Source packets 4-6 become 0-2; the source values were 12-20
        np.testing.assert_array_equal(rad_full["RAD_FULL_packet_index"].values, np.repeat(np.arange(3), 3))
        np.testing.assert_array_equal(rad_full["RAD_FULL_SIGNAL"].values, np.arange(12, 21))

    def test_selection_follows_sample_time_not_packet_time(self):
        """Sample time drives which packets are kept, because samples are the science data."""
        event_spec = GAIN
        times = np.arange(
            np.datetime64("2025-01-01T00:00:00", "ns"),
            np.datetime64("2025-01-01T00:00:06", "ns"),
            np.timedelta64(1, "s"),
        )
        # RAD-FULL's sample clock runs 2 s ahead of its packet clock
        skewed_samples = np.repeat(times + np.timedelta64(2, "s"), 2)
        nom_hk = xr.Dataset(
            {"ICIE__SW_OBSID_RAD": ("PACKET", np.full(2, 512, dtype=np.int32))},
            coords={"PACKET_ICIE_TIME": ("PACKET", times[4:6])},
        )
        all_data = {
            "LIBERA_L1A_NOM-HK-GAIN-TRIMMED_V5-8-5_20250101T000004_20250101T000005_R20260410T000001000000.nc": nom_hk,
            "LIBERA_L1A_RAD-FULL-DECODED_V5-8-5_20250101T000000_20250101T000005_R20260410T000001000000.nc": (
                make_sample_companion("RAD_FULL", times, samples_per_packet=2, sample_times=skewed_samples)
            ),
            "LIBERA_L1A_CAL-FULL-DECODED_V5-8-5_20250101T000000_20250101T000005_R20260410T000001000000.nc": (
                make_sample_companion("CAL_FULL", times, samples_per_packet=2)
            ),
        }

        inputs, _ = utils.select_and_slice_event_inputs(all_data, event_spec)
        # Packet time would have kept source packets 4-5; their samples sit at 6-7 s, outside the
        # window. The packets whose samples land in [4 s, 5 s] are 2-3.
        np.testing.assert_array_equal(inputs[1]["RAD_FULL_SIGNAL"].values, np.arange(4, 8))
        # The unskewed companion is unaffected
        np.testing.assert_array_equal(inputs[2]["CAL_FULL_SIGNAL"].values, np.arange(8, 12))

    def test_raises_when_companion_missing(self):
        event_spec = GAIN
        nom_hk = xr.Dataset(
            {"ICIE__SW_OBSID_RAD": ("PACKET", np.array([512], dtype=np.int32))},
            coords={"PACKET_ICIE_TIME": ("PACKET", np.array(["2025-01-01T00:00:00"], dtype="datetime64[ns]"))},
        )
        all_data = {
            "LIBERA_L1A_NOM-HK-GAIN-TRIMMED_V5-8-5_20250101T000000_20250101T000000_R20260410T000001000000.nc": nom_hk,
        }
        with pytest.raises(ValueError, match=DataProductIdentifier.l1a_icie_rad_full_decoded.value):
            utils.select_and_slice_event_inputs(all_data, event_spec)

    def test_solar_event_window_comes_from_its_own_nom_hk_granule(self):
        event_spec = SOLAR_SSW_PRI
        times = np.array(
            ["2025-01-01T00:00:00", "2025-01-01T00:01:00", "2025-01-01T00:02:00"],
            dtype="datetime64[ns]",
        )
        nom_hk = xr.Dataset(
            {"ICIE__SW_OBSID_RAD": ("PACKET", np.array([384, 384], dtype=np.int32))},
            coords={"PACKET_ICIE_TIME": ("PACKET", times[1:])},
        )
        pev = xr.Dataset(
            {"X": ("PACKET", np.arange(3)), "PKT_APID": ("PACKET", np.full(3, LiberaApid.pev_sw_stat.value))},
            coords={"PACKET_ICIE_TIME": ("PACKET", times)},
        )
        rad = make_sample_companion("RAD_SAMPLE", times, samples_per_packet=2)
        all_data = {
            (
                "LIBERA_L1A_NOM-HK-SOLAR-SSW-PRI-TRIMMED_V5-8-5_20250101T000100_20250101T000200"
                "_R20260410T000001000000.nc"
            ): nom_hk,
            "LIBERA_L1A_PEV-SW-STAT-DECODED_V5-8-5_20250101T000000_20250101T000200_R20260410T000001000000.nc": pev,
            "LIBERA_L1A_RAD-SAMPLE-DECODED_V5-8-5_20250101T000000_20250101T000200_R20260410T000001000000.nc": rad,
        }
        inputs, input_file_names = utils.select_and_slice_event_inputs(all_data, event_spec)
        assert inputs[0] is nom_hk
        assert inputs[1].sizes["PACKET"] == 2
        assert inputs[1].sizes["RAD_SAMPLE_FPE_TIME"] == 4
        assert inputs[2].sizes["PACKET"] == 2
        assert "NOM-HK-SOLAR-SSW-PRI-TRIMMED" in input_file_names[0]


class TestExtractNamedNomHkDataset:
    """One trimmed NOM-HK granule per event; anything else is a malformed manifest."""

    @staticmethod
    def _nom_hk(obsid: int) -> xr.Dataset:
        return xr.Dataset(
            {"ICIE__SW_OBSID_RAD": ("PACKET", np.array([obsid], dtype=np.int32))},
            coords={"PACKET_ICIE_TIME": ("PACKET", np.array(["2025-01-01T00:00:00"], dtype="datetime64[ns]"))},
        )

    def test_returns_the_single_trimmed_granule(self):
        event_spec = SOLAR_TOT_PRI
        name = (
            "LIBERA_L1A_NOM-HK-SOLAR-TOT-PRI-TRIMMED_V5-8-5_20250101T000000_20250101T000100_R20260410T000001000000.nc"
        )
        all_data = {name: self._nom_hk(385)}

        assert utils.extract_named_nom_hk_dataset(all_data, event_spec) == (name, all_data[name])

    def test_two_trimmed_granules_raise_and_name_both(self):
        """Two granules of one TRIMMED product are two events of the ObsID."""
        event_spec = SOLAR_TOT_PRI
        first = (
            "LIBERA_L1A_NOM-HK-SOLAR-TOT-PRI-TRIMMED_V5-8-5_20250101T000000_20250101T000100_R20260410T000001000000.nc"
        )
        second = (
            "LIBERA_L1A_NOM-HK-SOLAR-TOT-PRI-TRIMMED_V5-8-5_20250101T010000_20250101T010100_R20260410T000001000000.nc"
        )
        all_data = {first: self._nom_hk(385), second: self._nom_hk(385)}

        with pytest.raises(ValueError, match="expects one NOM-HK granule per calibration event") as exc:
            utils.extract_named_nom_hk_dataset(all_data, event_spec)
        assert first in str(exc.value)
        assert second in str(exc.value)

    def test_full_day_decoded_nom_hk_is_not_a_substitute(self):
        """It spans many ObsIDs, so it would give a day-wide window instead of the event's."""
        event_spec = SOLAR_TOT_PRI
        name = "LIBERA_L1A_NOM-HK-DECODED_V5-8-5_20250101T000000_20250102T000000_R20260410T000001000000.nc"
        all_data = {name: self._nom_hk(385)}

        with pytest.raises(ValueError, match="ObsID 385 .*: no NOM-HK-SOLAR-TOT-PRI-TRIMMED granule"):
            utils.extract_named_nom_hk_dataset(all_data, event_spec)

    def test_no_nom_hk_at_all_raises(self):
        event_spec = SOLAR_TOT_PRI
        all_data = {
            "LIBERA_L1A_RAD-SAMPLE-DECODED_V5-8-5_20250101T000000_20250101T000100"
            "_R20260410T000001000000.nc": xr.Dataset(),
        }

        with pytest.raises(ValueError, match="ObsID 385 .*: no NOM-HK-SOLAR-TOT-PRI-TRIMMED granule"):
            utils.extract_named_nom_hk_dataset(all_data, event_spec)


SWC_405NM = CAL_EVENT_BY_STEP[ProcessingStepIdentifier.cal_combine_swc_405nm]


def product_file(product: DataProductIdentifier, start: str, end: str) -> str:
    """Return an S3 path of a Libera product file of ``product`` spanning ``start``-``end``."""
    level, extension = ("SPICE", "bc") if product.data_level.value == "SPICE" else ("L1A", "nc")
    return f"s3://bucket/LIBERA_{level}_{product.value}_V5-8-5_{start}_{end}_R20260410T000001000000.{extension}"


def swc_files(start: str = "20250101T030640", end: str = "20250101T031036") -> dict[DataProductIdentifier, str]:
    """Return one file per SWC-405NM input: its TRIMMED event, daily L1A inputs and CKs."""
    day_start, day_end = "20250101T000000", "20250101T235959"
    files = {SWC_405NM.trimmed_product: product_file(SWC_405NM.trimmed_product, start, end)}
    for product in (*SWC_405NM.companion_products, *SWC_405NM.unread_products, *SWC_405NM.kernel_products):
        files[product] = product_file(product, day_start, day_end)
    return files


class TestSelectCalInputFiles:
    """The manifest's files must be exactly the ObsID's inputs, one file each."""

    def test_selects_by_product_not_position(self):
        files = swc_files()
        shuffled = list(reversed(files.values()))

        selected = utils.select_cal_input_files(shuffled, SWC_405NM)

        assert selected.trimmed_file == files[SWC_405NM.trimmed_product]
        assert selected.companion_files == tuple(files[p] for p in SWC_405NM.companion_products)
        assert selected.kernel_files == (
            files[DataProductIdentifier.spice_az_ck],
            files[DataProductIdentifier.spice_el_ck],
        )
        assert selected.event_start.strftime("%Y%m%dT%H%M%S") == "20250101T030640"
        assert selected.event_end.strftime("%Y%m%dT%H%M%S") == "20250101T031036"

    def test_unread_input_may_be_absent(self):
        files = swc_files()
        del files[DataProductIdentifier.l1a_icie_axis_sample_decoded]
        selected = utils.select_cal_input_files(list(files.values()), SWC_405NM)
        assert selected.companion_files == tuple(files[p] for p in SWC_405NM.companion_products)

    def test_gain_takes_no_kernels(self):
        files = [
            product_file(GAIN.trimmed_product, "20250101T005109", "20250101T005929"),
            *(product_file(p, "20250101T000000", "20250101T235959") for p in GAIN.companion_products),
        ]
        assert utils.select_cal_input_files(files, GAIN).kernel_files == ()

    @pytest.mark.parametrize(
        "missing",
        [
            DataProductIdentifier.l1a_icie_rad_sample_decoded,
            DataProductIdentifier.spice_el_ck,
            DataProductIdentifier.l1a_icie_nom_hk_swc_405nm_trimmed,
        ],
    )
    def test_missing_input_raises_naming_obsid_and_input(self, missing):
        files = swc_files()
        del files[missing]
        with pytest.raises(
            ValueError, match=f"ObsID 257 \\(SWC-405NM\\): the input manifest has no {missing.value} file"
        ):
            utils.select_cal_input_files(list(files.values()), SWC_405NM)

    @pytest.mark.parametrize(
        "foreign",
        [
            DataProductIdentifier.l1a_icie_nom_hk_swc_365nm_trimmed,
            DataProductIdentifier.l1a_icie_nom_hk_decoded,
            DataProductIdentifier.l1a_icie_rad_full_decoded,
        ],
    )
    def test_file_that_is_not_an_input_raises(self, foreign):
        files = [*swc_files().values(), product_file(foreign, "20250101T030640", "20250101T031036")]
        with pytest.raises(ValueError, match=f"ObsID 257 .*{foreign.value} file, which is not an input"):
            utils.select_cal_input_files(files, SWC_405NM)

    def test_kernel_on_a_gain_manifest_raises(self):
        files = [
            product_file(GAIN.trimmed_product, "20250101T005109", "20250101T005929"),
            *(product_file(p, "20250101T000000", "20250101T235959") for p in GAIN.companion_products),
            product_file(DataProductIdentifier.spice_az_ck, "20250101T000000", "20250101T235959"),
        ]
        with pytest.raises(ValueError, match="ObsID 512 .*AZROT-CK file, which is not an input"):
            utils.select_cal_input_files(files, GAIN)

    @pytest.mark.parametrize(
        "doubled",
        [DataProductIdentifier.l1a_icie_nom_hk_swc_405nm_trimmed, DataProductIdentifier.l1a_pev_sw_stat_decoded],
    )
    def test_two_files_of_one_product_raise(self, doubled):
        files = [*swc_files().values(), product_file(doubled, "20250101T040000", "20250101T040100")]
        with pytest.raises(ValueError, match=f"ObsID 257 .*has 2 {doubled.value} files"):
            utils.select_cal_input_files(files, SWC_405NM)

    def test_event_crossing_midnight_raises(self):
        files = swc_files(start="20250101T235800", end="20250102T000200")
        with pytest.raises(ValueError, match="ObsID 257 .*crosses UTC midnight"):
            utils.select_cal_input_files(list(files.values()), SWC_405NM)

    def test_event_crossing_midnight_with_both_days_inputs_raises_as_crossing(self):
        """The Manifest Creator stages each touched day's inputs; the crossing is the error reported."""
        files = list(swc_files(start="20250101T235800", end="20250102T000200").values())
        files += [
            product_file(product, "20250102T000000", "20250102T235959")
            for product in (*SWC_405NM.companion_products, *SWC_405NM.kernel_products)
        ]
        with pytest.raises(ValueError, match="ObsID 257 .*crosses UTC midnight"):
            utils.select_cal_input_files(files, SWC_405NM)


class TestReadAllCalInputData:
    """Only the TRIMMED and companion files are opened; kernels are furnished later."""

    def test_opens_trimmed_then_companions(self):
        selected = utils.select_cal_input_files(list(swc_files().values()), SWC_405NM)
        with (
            patch("libera_rad.calibration.combiners.l1a_cal_event_utils.smart_open") as mock_open,
            patch("libera_rad.calibration.combiners.l1a_cal_event_utils.xr.open_dataset") as mock_dataset,
        ):
            mock_dataset.return_value.load.return_value = xr.Dataset()
            data = utils.read_all_cal_input_data(selected)

        assert list(data) == [selected.trimmed_file, *selected.companion_files]
        assert [c.args[0] for c in mock_open.call_args_list] == list(data)


class TestTwoEventsOfOneObsIdOnOneDay:
    """Each run's window is its own TRIMMED file's, so two events never share companion data."""

    def test_each_event_takes_only_its_own_window(self):
        times = np.arange(
            np.datetime64("2025-01-01T00:00:00", "ns"),
            np.datetime64("2025-01-01T00:00:20", "ns"),
            np.timedelta64(1, "s"),
        )
        rad_full = make_sample_companion("RAD_FULL", times, samples_per_packet=2)
        cal_full = make_sample_companion("CAL_FULL", times, samples_per_packet=2)
        daily = {
            product_file(
                DataProductIdentifier.l1a_icie_rad_full_decoded, "20250101T000000", "20250101T000019"
            ): rad_full,
            product_file(
                DataProductIdentifier.l1a_icie_cal_full_decoded, "20250101T000000", "20250101T000019"
            ): cal_full,
        }

        signals = []
        for window in (slice(2, 5), slice(12, 16)):
            nom_hk = xr.Dataset(
                {"ICIE__SW_OBSID_RAD": ("PACKET", np.full(window.stop - window.start, 512, dtype=np.int32))},
                coords={"PACKET_ICIE_TIME": ("PACKET", times[window])},
            )
            trimmed = product_file(GAIN.trimmed_product, "20250101T000000", "20250101T000000")
            inputs, _ = utils.select_and_slice_event_inputs({trimmed: nom_hk, **daily}, GAIN)
            signals.append(set(inputs[1]["RAD_FULL_SIGNAL"].values.tolist()))

        assert signals[0] == set(range(4, 10))
        assert signals[1] == set(range(24, 32))
        assert signals[0].isdisjoint(signals[1])


class TestConfirmEventTimeRange:
    """The CAL product's filename range must be the TRIMMED filename's."""

    @staticmethod
    def _event(start: str, end: str) -> xr.Dataset:
        return xr.Dataset(
            coords={"NOM_HK_PACKET_ICIE_TIME": ("NOM_HK_PACKET", np.array([start, end], dtype="datetime64[ns]"))}
        )

    def _input_files(self) -> utils.CalInputFiles:
        return utils.select_cal_input_files(
            list(swc_files(start="20250101T030640", end="20250101T031036").values()), SWC_405NM
        )

    def test_equal_range_passes(self):
        event = self._event("2025-01-01T03:06:40.250", "2025-01-01T03:10:36.999")
        utils.confirm_event_time_range(event, SWC_405NM, self._input_files())

    def test_range_off_by_a_second_raises(self):
        event = self._event("2025-01-01T03:06:41", "2025-01-01T03:10:36")
        with pytest.raises(ValueError, match="ObsID 257 .*spans 20250101T030641-20250101T031036"):
            utils.confirm_event_time_range(event, SWC_405NM, self._input_files())

    def test_missing_time_variable_raises(self):
        with pytest.raises(ValueError, match="missing NOM_HK_PACKET_ICIE_TIME"):
            utils.confirm_event_time_range(xr.Dataset(), SWC_405NM, self._input_files())
