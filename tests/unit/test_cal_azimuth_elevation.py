"""Unit tests for calibration Azimuth_Position / Elevation_Position helpers."""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import xarray as xr

from libera_rad.calibration.combiners import l1a_cal_event_utils as utils


def _event_with_fpe(n: int = 4) -> xr.Dataset:
    times = np.arange(n).astype("datetime64[ns]")
    return xr.Dataset(
        {"ICIE__RAD_SAMPLE_0": ("RAD_SAMPLE_FPE_TIME", np.zeros(n, dtype=np.float32))},
        coords={"RAD_SAMPLE_FPE_TIME": ("RAD_SAMPLE_FPE_TIME", times)},
    )


class TestAttachAzimuthElevationPositions:
    """Tests for attach_azimuth_elevation_positions."""

    def test_requires_kernels(self):
        event = _event_with_fpe()
        with pytest.raises(ValueError, match="SPICE kernel sources are required"):
            utils.attach_azimuth_elevation_positions(event, [])

    def test_calls_geolocation(self):
        event = _event_with_fpe(3)
        az = np.array([10.0, 20.0, 30.0], dtype=np.float32)
        el = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        mock_km = MagicMock()
        mock_km.__enter__ = MagicMock(return_value=mock_km)
        mock_km.__exit__ = MagicMock(return_value=False)

        with (
            patch("libera_rad.calibration.combiners.l1a_cal_event_utils.KernelManager", return_value=mock_km),
            patch(
                "libera_rad.calibration.combiners.l1a_cal_event_utils.geolocation.calculate_azimuth_elevation_for_timestamps",
                return_value=(az, el),
            ) as mock_calc,
        ):
            result = utils.attach_azimuth_elevation_positions(event, ["az.bc", "el.bc"])

        mock_km.load_libera_dynamic_kernels.assert_called_once()
        mock_calc.assert_called_once()
        np.testing.assert_array_equal(result["Azimuth_Position"].values, az)
        np.testing.assert_array_equal(result["Elevation_Position"].values, el)

    def test_missing_fpe_time_raises(self):
        event = xr.Dataset({"x": ("PACKET", [1])})
        with pytest.raises(ValueError, match="RAD_SAMPLE_FPE_TIME"):
            utils.attach_azimuth_elevation_positions(event, ["az.bc", "el.bc"])
