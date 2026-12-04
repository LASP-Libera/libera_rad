"""Unit tests for deriving each radiometer combiner step's spec from libera_utils.obsids."""

import pytest
from libera_utils.constants import DataLevel, DataProductIdentifier, ProcessingStepIdentifier
from libera_utils.obsids import NomHkObsidSource, get_combiner_inputs, get_obsid_spec, iter_trim_eligible

from libera_rad.calibration import cal_registry
from libera_rad.calibration.cal_registry import RAD_CAL_OBSIDS, RAD_COMBINER_OBSIDS, get_cal_event_spec
from libera_rad.calibration.constants import AZEL_KERNEL_PRODUCTS, AZEL_RECIPES, CalRecipe
from libera_rad.config import CAL_RECIPE_PRODUCT_DEFINITIONS

LUNAR_STEPS = {
    step for step in RAD_COMBINER_OBSIDS if not get_combiner_inputs(RAD_COMBINER_OBSIDS[step].trimmed_product)
}
SUPPORTED_STEPS = sorted(set(RAD_COMBINER_OBSIDS) - LUNAR_STEPS, key=str)


class TestGetCalEventSpec:
    """Guards for deriving each combiner step's recipe from libera_utils.obsids."""

    def test_supported_steps_are_the_gain_swc_lwc_and_solar_obsids(self):
        expected = {512, 515, *range(256, 262), *range(320, 325), *range(384, 396)}
        assert {get_cal_event_spec(step).obsid for step in SUPPORTED_STEPS} == expected

    @pytest.mark.parametrize("step", SUPPORTED_STEPS, ids=str)
    def test_spec_matches_the_utils_registry(self, step):
        event = get_cal_event_spec(step)
        utils_spec = get_obsid_spec(NomHkObsidSource.RAD, event.obsid)
        inputs = set(get_combiner_inputs(event.trimmed_product))
        assert event.step is step
        assert step.products == [event.cal_product]
        assert event.cal_product is utils_spec.cal_product
        assert event.trimmed_product is utils_spec.trimmed_product
        assert set(event.companion_products) == {p for p in inputs if p.data_level is DataLevel.L1A}
        assert event.kernel_products == (AZEL_KERNEL_PRODUCTS if event.recipe in AZEL_RECIPES else ())

    @staticmethod
    def _spec_with_inputs(monkeypatch, step: ProcessingStepIdentifier, inputs: tuple[DataProductIdentifier, ...]):
        monkeypatch.setattr(cal_registry, "get_combiner_inputs", lambda trimmed: inputs)
        return get_cal_event_spec(step)

    def test_inputs_matching_no_recipe_raise_naming_obsid(self, monkeypatch):
        inputs = (DataProductIdentifier.l1a_icie_rad_full_decoded,)
        with pytest.raises(ValueError, match=r"ObsID 512 .* has combiner inputs \['l1a_icie_rad_full_decoded'\]"):
            self._spec_with_inputs(monkeypatch, ProcessingStepIdentifier.cal_combine_gain, inputs)

    def test_azel_recipe_without_registry_cks_raises_naming_obsid(self, monkeypatch):
        swc = get_cal_event_spec(ProcessingStepIdentifier.cal_combine_swc_405nm)
        with pytest.raises(ValueError, match="ObsID 257 .*SWC recipe needs SPICE inputs"):
            self._spec_with_inputs(monkeypatch, ProcessingStepIdentifier.cal_combine_swc_405nm, swc.companion_products)

    def test_gain_with_registry_cks_raises_naming_obsid(self, monkeypatch):
        gain = get_cal_event_spec(ProcessingStepIdentifier.cal_combine_gain)
        with pytest.raises(ValueError, match=r"ObsID 512 .*GAIN recipe needs SPICE inputs \[\]"):
            self._spec_with_inputs(
                monkeypatch,
                ProcessingStepIdentifier.cal_combine_gain,
                (*gain.companion_products, *AZEL_KERNEL_PRODUCTS),
            )

    @pytest.mark.parametrize(
        ("step", "obsid"),
        [
            (ProcessingStepIdentifier.cal_combine_lunar_south_pole, 448),
            (ProcessingStepIdentifier.cal_combine_rad_viirs_lunar_pos_start, 513),
        ],
    )
    def test_step_without_registry_inputs_raises_naming_obsid(self, step, obsid):
        assert step in LUNAR_STEPS
        with pytest.raises(ValueError, match=rf"ObsID {obsid} .* has combiner inputs \[\] .* match no libera_rad"):
            get_cal_event_spec(step)

    def test_non_radiometer_combiner_step_raises(self):
        with pytest.raises(ValueError, match="is not a radiometer cal-combine step"):
            get_cal_event_spec(ProcessingStepIdentifier.l1b_rad)

    def test_every_recipe_has_a_product_definition(self):
        assert set(CAL_RECIPE_PRODUCT_DEFINITIONS) == set(CalRecipe)
        for path in CAL_RECIPE_PRODUCT_DEFINITIONS.values():
            assert path.exists(), path

    def test_combiner_steps_cover_every_radiometer_trimmed_product(self):
        assert {spec.obsid for spec in RAD_COMBINER_OBSIDS.values()} == {
            spec.obsid for spec in iter_trim_eligible(NomHkObsidSource.RAD)
        }
        assert set(RAD_CAL_OBSIDS) == {spec.obsid for spec in RAD_COMBINER_OBSIDS.values()}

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
        lwc_events = {
            event.obsid: event for event in map(get_cal_event_spec, SUPPORTED_STEPS) if event.recipe is CalRecipe.LWC
        }
        assert set(lwc_events) == set(lwc_obsids)
        for obsid, product_value in lwc_obsids.items():
            assert lwc_events[obsid].cal_product.value == product_value
