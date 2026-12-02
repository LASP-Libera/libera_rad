import pytest
import xarray as xr
from libera_utils.constants import DataLevel, DataProductIdentifier, ProcessingStepIdentifier
from libera_utils.obsids import NomHkObsidSource, get_combiner_inputs, get_obsid_spec, iter_trim_eligible

from libera_rad.calibration import constants
from libera_rad.calibration.constants import (
    AZEL_KERNEL_PRODUCTS,
    AZEL_RECIPES,
    CAL_EVENT_BY_STEP,
    RAD_CAL_OBSIDS,
    RAD_COMBINER_OBSIDS,
    UNREAD_COMBINER_INPUTS,
    CalRecipe,
    ChannelName,
    find_channel_variable,
    get_cal_event_spec,
    get_channel_name_enum,
)
from libera_rad.config import CAL_RECIPE_PRODUCT_DEFINITIONS


class TestFindChannelVariable:
    """Tests for _find_channel_variable function."""

    def test_find_channel_variable_found(self):
        """Test finding a channel variable that exists."""
        rad_data = xr.Dataset({"RADIOMETER_CH_1": (["time"], [1, 2, 3]), "RADIOMETER_CH_2": (["time"], [4, 5, 6])})

        result = find_channel_variable(rad_data, "1")
        assert result == "RADIOMETER_CH_1"

    def test_find_channel_variable_not_found(self):
        """Test when channel variable is not found."""
        rad_data = xr.Dataset({"RADIOMETER_CH_1": (["time"], [1, 2, 3])})

        result = find_channel_variable(rad_data, "9")
        assert result is None


class TestGetChannelNameEnum:
    """Tests for get_channel_name_enum function."""

    def test_get_channel_name_enum_shortwave(self):
        """Test conversion for shortwave channel."""
        result = get_channel_name_enum("sw")
        assert result == ChannelName.SHORTWAVE

    def test_get_channel_name_enum_longwave(self):
        """Test conversion for longwave channel."""
        result = get_channel_name_enum("lw")
        assert result == ChannelName.LONGWAVE

    def test_get_channel_name_enum_total(self):
        """Test conversion for total channel."""
        result = get_channel_name_enum("total")
        assert result == ChannelName.TOTAL

    def test_get_channel_name_enum_split_shortwave(self):
        """Test conversion for split shortwave channel."""
        result = get_channel_name_enum("ssw")
        assert result == ChannelName.SPLIT_SHORTWAVE

    def test_get_channel_name_enum_invalid(self):
        """Test with invalid channel name."""
        result = get_channel_name_enum("invalid")
        assert result is None


class TestCalEventRegistry:
    """Guards for deriving each combiner step's recipe from libera_utils.obsids."""

    def test_supported_steps_are_the_gain_swc_lwc_and_solar_obsids(self):
        expected = {512, 515, *range(256, 262), *range(320, 325), *range(384, 396)}
        assert {event.obsid for event in CAL_EVENT_BY_STEP.values()} == expected

    def test_supported_events_match_utils_registry(self):
        for step, event in CAL_EVENT_BY_STEP.items():
            utils_spec = get_obsid_spec(NomHkObsidSource.RAD, event.obsid)
            assert event.step is step
            assert step.products == [event.cal_product]
            assert event.cal_product is utils_spec.cal_product
            assert event.trimmed_product is utils_spec.trimmed_product
            assert get_cal_event_spec(step) == event

    def test_recipe_companions_are_exactly_the_registry_inputs_it_reads(self):
        for event in CAL_EVENT_BY_STEP.values():
            inputs = set(get_combiner_inputs(event.trimmed_product))
            l1a_inputs = {p for p in inputs if p.data_level is DataLevel.L1A}
            assert set(event.companion_products) == l1a_inputs - UNREAD_COMBINER_INPUTS
            assert set(event.unread_products) <= inputs

    def test_azel_recipes_furnish_the_motor_cks(self):
        for event in CAL_EVENT_BY_STEP.values():
            expected = AZEL_KERNEL_PRODUCTS if event.recipe in AZEL_RECIPES else ()
            assert event.kernel_products == expected
            assert set(event.kernel_products) <= set(get_combiner_inputs(event.trimmed_product))

    @staticmethod
    def _derive_with_inputs(monkeypatch, step: ProcessingStepIdentifier, inputs: tuple[DataProductIdentifier, ...]):
        monkeypatch.setattr(constants, "get_combiner_inputs", lambda trimmed: inputs)
        return constants._cal_event_from_obsid_spec(RAD_COMBINER_OBSIDS[step])

    def test_obsid_without_registry_inputs_has_no_event(self, monkeypatch):
        assert self._derive_with_inputs(monkeypatch, ProcessingStepIdentifier.cal_combine_gain, ()) is None

    def test_inputs_matching_no_recipe_raise_naming_obsid(self, monkeypatch):
        inputs = (DataProductIdentifier.l1a_icie_rad_full_decoded,)
        with pytest.raises(ValueError, match=r"ObsID 512 has registry inputs \['l1a_icie_rad_full_decoded'\]"):
            self._derive_with_inputs(monkeypatch, ProcessingStepIdentifier.cal_combine_gain, inputs)

    def test_azel_recipe_without_registry_cks_raises_naming_obsid(self, monkeypatch):
        swc = CAL_EVENT_BY_STEP[ProcessingStepIdentifier.cal_combine_swc_405nm]
        with pytest.raises(ValueError, match="ObsID 257 .*SWC recipe needs SPICE inputs"):
            self._derive_with_inputs(
                monkeypatch, ProcessingStepIdentifier.cal_combine_swc_405nm, swc.companion_products
            )

    def test_gain_with_registry_cks_raises_naming_obsid(self, monkeypatch):
        gain = CAL_EVENT_BY_STEP[ProcessingStepIdentifier.cal_combine_gain]
        with pytest.raises(ValueError, match="ObsID 512 .*GAIN recipe needs SPICE inputs \\[\\]"):
            self._derive_with_inputs(
                monkeypatch,
                ProcessingStepIdentifier.cal_combine_gain,
                (*gain.companion_products, *AZEL_KERNEL_PRODUCTS),
            )

    def test_every_recipe_has_a_product_definition(self):
        assert set(CAL_RECIPE_PRODUCT_DEFINITIONS) == set(CalRecipe)
        for path in CAL_RECIPE_PRODUCT_DEFINITIONS.values():
            assert path.exists(), path

    def test_combiner_steps_cover_every_radiometer_trimmed_product(self):
        assert {spec.obsid for spec in RAD_COMBINER_OBSIDS.values()} == {
            spec.obsid for spec in iter_trim_eligible(NomHkObsidSource.RAD)
        }
        assert set(RAD_CAL_OBSIDS) == {spec.obsid for spec in RAD_COMBINER_OBSIDS.values()}

    @pytest.mark.parametrize(
        ("step", "obsid"),
        [
            (ProcessingStepIdentifier.cal_combine_lunar_south_pole, 448),
            (ProcessingStepIdentifier.cal_combine_rad_viirs_lunar_pos_start, 513),
        ],
    )
    def test_step_without_recipe_raises_naming_obsid(self, step, obsid):
        with pytest.raises(ValueError, match=f"ObsID {obsid} .* has no libera_rad combine recipe"):
            get_cal_event_spec(step)

    def test_non_radiometer_combiner_step_raises(self):
        with pytest.raises(ValueError, match="is not a radiometer cal-combine step"):
            get_cal_event_spec(ProcessingStepIdentifier.l1b_rad)

    def test_noise_is_its_own_step_on_the_gain_recipe(self):
        gain = get_cal_event_spec(ProcessingStepIdentifier.cal_combine_gain)
        noise = get_cal_event_spec(ProcessingStepIdentifier.cal_combine_noise)

        assert noise.obsid == 515
        assert noise.cal_product is DataProductIdentifier.cal_noise
        assert noise.trimmed_product is DataProductIdentifier.l1a_icie_nom_hk_noise_trimmed
        assert noise.trimmed_product is not gain.trimmed_product
        assert noise.recipe is gain.recipe is CalRecipe.GAIN
        assert noise.companion_products == gain.companion_products

    def test_all_five_lwc_temperatures_supported(self):
        lwc_obsids = {320: "LWC-310K", 321: "LWC-320K", 322: "LWC-335K", 323: "LWC-300K", 324: "LWC-305K"}
        lwc_events = {e.obsid: e for e in CAL_EVENT_BY_STEP.values() if e.recipe is CalRecipe.LWC}
        assert set(lwc_events) == set(lwc_obsids)
        for obsid, product_value in lwc_obsids.items():
            assert lwc_events[obsid].cal_product.value == product_value
