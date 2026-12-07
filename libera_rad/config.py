"""Module containing paths to configuration and reference data for L1B processing."""

import os
from pathlib import Path

import yaml
from libera_utils.io.product_definition import LiberaDataProductDefinition

from libera_rad.calibration.constants import CalEventSpec, CalRecipe

transfer_function_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "transfer_function.nc")
data_path = Path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))

l1b_ground_calibration_path = Path(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "l1b_ground_calibration.json")
)

product_config_path = data_path / "L1B_RAD-4CH_product_definition.yml"

#: Calibration product definition YAML template per merge recipe. One template serves every ObsID
#: combined with the recipe; ``ProductID`` is overridden with the ObsID's own CAL product at write time.
CAL_RECIPE_PRODUCT_DEFINITIONS: dict[CalRecipe, Path] = {
    recipe: data_path / f"{recipe.value}_product_definition.yml" for recipe in CalRecipe
}


def get_cal_product_definition(event_spec: CalEventSpec) -> LiberaDataProductDefinition:
    """Load the recipe's product-definition template and set ProductID for ``event_spec``.

    Parameters
    ----------
    event_spec : CalEventSpec
        ObsID-specific calibration event specification.

    Returns
    -------
    LiberaDataProductDefinition
        Product definition with ``ProductID`` set to ``event_spec.cal_product``.
    """
    with CAL_RECIPE_PRODUCT_DEFINITIONS[event_spec.recipe].open("r") as handle:
        yaml_data = yaml.safe_load(handle)
    yaml_data.setdefault("attributes", {})["ProductID"] = event_spec.cal_product.value
    return LiberaDataProductDefinition(**yaml_data)
