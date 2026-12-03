# Version Changes

## 0.11.0

- **Breaking:** `libera-rad cal-combine` takes its processing step from the input manifest's `configuration["processing_step_id"]`, a `cal-combine-*` step of `libera_utils`, instead of the `LIBERA_CAL_OBSID` environment variable, which is no longer read. The step names the ObsID, its TRIMMED and CAL products and its inputs through the `libera_utils.obsids` registry. The event is the one file of the ObsID's TRIMMED product in the manifest's files, found by product, not position.
- **Breaking:** Require `libera-utils >=5.31.0,<6.0.0`, the release whose `cal_combiner_inputs.csv` declares AZROT-CK and ELSCAN-CK as inputs of the SWC, LWC and solar ObsIDs. Since 5.26.0 each calibration ObsID has its own TRIMMED product and combiner step, and the calibration families (`*_family_trimmed`, `get_family_specs`) are gone. `CAL_EVENT_BY_OBSID`, `SUPPORTED_CAL_FAMILIES`, `LIBERA_CAL_OBSID_ENV`, `resolve_cal_obsid_from_env`, `family_needs_azimuth_elevation_positions` and `config.CAL_FAMILY_PRODUCT_DEFINITIONS` are replaced by `CalRecipe` and `config.CAL_RECIPE_PRODUCT_DEFINITIONS`, and by `CAL_EVENT_BY_STEP` and `get_cal_event_spec(step)` in the new `libera_rad.calibration.cal_registry`.
- Each ObsID's merge recipe (gain, SWC, LWC or solar) is the one whose companions equal its registry L1A inputs less AXIS-SAMPLE, and its kernels are its registry SPICE inputs. Importing `libera_rad.calibration.cal_registry`, which only cal-combine does (the `libera-rad cal-combine` command imports it before reading the manifest), raises `ValueError` naming the ObsID when its inputs match no recipe, or when an SWC, LWC or solar ObsID does not declare exactly AZROT-CK and ELSCAN-CK (or a gain ObsID declares any SPICE input). An ObsID with no registry inputs yet (lunar) has no recipe. L1B never imports it, so a registry change can stop calibration but not L1B.
- **Breaking:** The manifest must hold exactly the ObsID's inputs, one file each: SWC, LWC and solar manifests must carry one AZROT-CK and one ELSCAN-CK, and a file of any other product, which used to be loaded or skipped with a warning, now raises `ValueError`. AXIS-SAMPLE may be present or absent and is never read.
- **Breaking:** `read_all_cal_input_data` takes a `CalInputFiles` and returns only the dict of datasets; the kernels are `CalInputFiles.kernel_files`. New: `CalInputFiles`, `select_cal_input_files` (checks a manifest's files against the ObsID's inputs) and `confirm_event_time_range`.
- A run raises `ValueError` naming the ObsID before anything is written when its step has no recipe, when an input is missing, doubled or not one of the ObsID's inputs, when a daily input's applicable date is not the event's day, when a companion has no data in the event window, when the event crosses UTC midnight (not supported yet), or when the product's time range would differ from the TRIMMED filename's. The CAL file's time range equals the TRIMMED file's.
- The NOM-HK ObsID check rejects any other radiometer calibration ObsID in the TRIMMED file, lunar included.
- The calibration test fixtures take their ObsIDs' TRIMMED product names.

## 0.10.0

- Require `libera-utils >=5.16.0,<6.0.0` in place of the exact `== 5.10.11` pin. In 5.16.0 a manifest lists its files as path strings without checksums (LASP-Libera/libera_utils#106), so `l1b.read_all_input_data` and `read_all_cal_input_data` read each entry as a path. A manifest in the earlier `{"filename": ..., "checksum": ...}` record format raises `ValidationError` when read.
- Since 5.14.0 libera-utils names data products with a microsecond timestamp revision (`R20260116T183821000000`) and rejects the earlier `R` + `YYDDDHHMMSS` form, so the test fixtures are renamed to match, each keeping its original revision time.

## 0.9.0

- Derive `Cone_Angle_Rate` and `Clock_Angle_Rate` from the motor encoder angles, following the CERES heritage scan-rate algorithm, instead of from curryer's orbital-frame angles. `Clock_Angle_Rate` is now the azimuth encoder rate, which has no singularity at nadir, so the 12 degree nadir gate and `CLOCK_RATE_MIN_CONE_ANGLE_DEG` are removed.
- Take both encoder differences along the shorter arc, and raise `ValueError` when no sample interval in a granule is on the 10 ms output cadence.
- Fill both rates in `jpss_only` and `use_geo: false` modes, which have no encoder angles.
- Shorten both rate `long_name`s, move the definitions to `comment`, and drop their `valid_range`s, since no range editing is applied to the rates.

## 0.8.0

- Add lunar geolocation for the radiometer: `Moon_Boresight_Angle`, `Moon_Azimuth_Offset`, `Moon_Elevation_Offset` and `Moon_In_Field_Of_View` on the L1B product, for identifying lunar calibration events and rejecting contaminated off-limb dark measurements.
- Derive the azimuth/elevation pair in `geolocation.add_moon_boresight_offsets` from curryer's `moon_direction` unit vector via `curryer.compute.spatial.boresight_offset_angles`. Naming a direction as an az/el pair is a product decision rather than a geometry one, so the decomposition lives here; the instrument's boresight and `FOV_REF_VECTOR` fix the azimuth origin and the elevation sign. These fields ride the instrument observer, so they are NaN in `jpss_only` alongside the other boresight fields.
- Add `moon_in_field_of_view`, thresholding the boresight angle against the instrument field-of-view half angle plus the lunar disk's own angular radius plus `MOON_FOV_BUFFER_DEG`. The half angle is read from the instrument kernel rather than hardcoded, so the provisional 1 degree value is corrected by a kernel delivery and not a code change, and the per-sample disk radius makes the test "is any of the disk in view" rather than "is the Moon's center in view". Samples with no lunar geometry take a fill value rather than 0, keeping "unknown" distinct from "Moon not in view". Both the buffer and the geometric field of view it widens are placeholders pending science sign-off.
- Correct the `Cross_Track_Angle` `long_name`, which read "Along-track angle of the Libera field of view at the surface".
- Require `lasp-curryer >= 0.5.2` for the `moon_direction` geometry field and `spatial.boresight_offset_angles`, and `libera-utils == 5.10.11`.

## 0.7.0

- Replace type-specific calibration combiners and `*-COMBINED` products with a single ObsID-dispatched `cal-combine` algorithm, selected by the `LIBERA_CAL_OBSID` environment variable. Invoke via `libera-rad cal-combine <manifest>` (docker-compose `cal-combine` service included). Outputs are ObsID-specific: `GAIN`, `NOISE`, `SWC-{λ}NM`, `LWC-{310,320,335,300,305}K`, `SOLAR-{ch}-{PRI,SEC,TER}`.
- Shared gain/noise/swc/lwc/solar event pipeline — NOM-HK ObsID check against `LIBERA_CAL_OBSID`, crop each family's declared companions to the TRIMMED NOM-HK window, merge only those streams (stray manifest files ignored), and write with family product-definition YAML (`ProductID` set from the ObsID registry). `CAL_EVENT_BY_OBSID` is derived from `libera_utils.obsids`; lunar cals remain deferred.
- Support the noise calibration (RAD ObsID 515), which `libera_utils` split out of the original combined gain/noise ObsID 512. It is a distinct calibration event producing its own `NOISE` CAL product, but combines on the existing `gain` family — same full-rate merge recipe (RAD-FULL + CAL-FULL companions on `RAD_FULL_PACKET_ICIE_TIME`, no Az/El) and the same `GAIN_product_definition.yml` template, with `ProductID` set to `NOISE` at write time.
- Track the renamed `libera_utils` calibration `DataProductIdentifier`s — `cal_lwc_temp{1,2,3}` became `cal_lwc_{310,320,335}k` (plus new `cal_lwc_{300,305}k` for ObsIDs 323/324), and `cal_lunar_cal{1,2}` became `cal_lunar_{south,north}_pole`. All five LWC blackbody temperatures now resolve to the `lwc` family.
- Consume the `libera_utils` dependency-family TRIMMED products. One TRIMMED product covers a whole family (`NOM-HK-{GAIN,SWC,LWC,SOLAR}-FAMILY-TRIMMED`) rather than one per ObsID. The exact ObsID comes from `ICIE__SW_OBSID_RAD`, not the filename. cal-combine takes one trimmed NOM-HK granule holding one ObsID and rejects a manifest carrying more than one.
- Take calibration family identity and membership from `libera_utils.obsids` rather than deriving it locally. The family key is the family TRIMMED `DataProductIdentifier`, replacing the `CalFamily` string literal and the `family_from_cal_product` prefix match, and `CAL_EVENT_BY_OBSID` is expanded from `get_family_specs`, so an ObsID added to an existing family becomes dispatchable with no libera_rad change. libera_rad still owns which streams are merged; that recipe is a subset of `get_family_inputs`, the wider set libera_cdk stages.
- SWC, LWC, and SOLAR products include SPICE-derived `Azimuth_Position` / `Elevation_Position` on `RAD_SAMPLE_FPE_TIME`, computed from AZROT-CK and ELSCAN-CK on the input manifest. cal-combine does not honor L1B's `use_geo` flag. GAIN attaches no motor attitude and needs no kernels.

## 0.6.1

- Migrate geolocation onto `curryer.compute.geometry.GeometryData`: remove the in-house SPICE subsatellite implementation (`_spacecraft_ecef_positions`, `_subsatellite_lla_from_ecef`, `calculate_libera_base_subsatellite_geolocation`) in favor of a single vectorized `calculate_geometry` call, and return instrument geolocation as one lat/lon/alt DataFrame.
- Populate `Subsatellite_Latitude`/`_Longitude`/`_Colatitude`, `Subsolar_Latitude`/`_Longitude`/`_Colatitude`, and `Radius_of_Satellite_from_Center_of_Earth`, all of which previously shipped as `-999`/`-9999` fill.
- Move `use_geo: false` fill values out of L1B packaging into `geolocation.create_placeholder_geometry`, alongside the existing azimuth/lat-lon producers; the packager now always receives a geometry DataFrame and no longer branches on its absence.
- Raise a parsed, user-facing `RuntimeError` when a curryer SPICE query fails or returns no coverage for the granule, instead of silently packaging NaN.
- Query the spacecraft and instrument observers separately in `calculate_geometry`, populating the boresight surface geometry: `Viewing_Zenith_Surface`, `Solar_Zenith_Surface`, `Viewing_Azimuth_Surface_WRT_North`, `Solar_Azimuth_Surface_WRT_North`, `Relative_Azimuth_Surface`, `Cone_Angle`, and `Cone_Angle_Rate`. Boresight fields are NaN in `jpss_only` mode, where the instrument frame does not resolve; the spacecraft fields still come through.
- Derive `Colatitude` from curryer's `surface_colatitude` rather than computing it locally.
- Validate the spacecraft and instrument observer frames against the Libera FK (`SPACECRAFT_OBSERVERS`, `INSTRUMENT_OBSERVERS`), raising `ValueError` for a frame used in the wrong role rather than silently computing geometry for the wrong optic.
- Populate the motion/attitude fields: `Satellite_Velocity`, `Satellite_Attitude_Q0..Q3`, `Clock_Angle`, `Clock_Angle_Rate`, `Along_Track_Angle`, `Cross_Track_Angle`, and `Line_Of_Sight`. Velocity and attitude ride the spacecraft observer, so they still resolve in `jpss_only`; the clock and along/cross-track angles ride the instrument observer and are NaN there.
- Add `calculate_start_of_hour_state`, populating `Satellite_Position_Start_Of_Hour` and `Satellite_Velocity_Start_Of_Hour` on the fixed 24-hour `N_HOURS` grid for the granule's start day.
- Gate `Clock_Angle_Rate` inside a 12 degree nadir cone, where the clock angle is an azimuth about nadir and its rate is a coordinate singularity rather than a real derivative. Ungated, 204 of 2995 reference samples exceeded the declared `valid_range` of `[-20, 20]`, peaking at 7588 deg/s.
- Add `libera_rad.constants` for the geometry SPICE frames and science tunables, replacing defaults previously embedded at their call sites.
- Require `lasp-curryer >= 0.5.0` for the `GeometryField` enum and the SPICE error classifier.

## 0.6.0

- Add calibration L1A combiners into `libera_rad.calibration.combiners`, remove offline `run_*_cal_event` scripts in favor of integration tests under `tests/integration/test_calibration/`, and update tests to use canonical import paths.
- Require `libera-utils >= 5.8.1` (tier-0 calibration product identifiers and definitions).
- Align calibration product identifiers with `libera_utils` naming (`GAIN-COMBINED`, `LW-TEMP*-COMBINED`, `SW-COMBINED`, `SOLAR-FACE*-COMBINED`) and update combiner time-variable selection.
- Rebuild calibration combined product definition YAMLs (gain/LW/SW/solar) and enforce strict product-definition conformance in calibration integration tests.

## 0.5.6

- Production geolocation: populate `Subsatellite_*` from spacecraft ECEF position via `spatial.ecef_to_geodetic` (attitude-independent, aligned with v0.5.5 jpss_only approach); populate motor `Azimuth`/`Elevation` from CK encoder frame; derive `Colatitude` from instrument latitude.

## 0.5.5

- Add `jpss_only` manifest configuration: load only JPSS-SPK and JPSS-CK dynamic kernels, query LIBERA*BASE spacecraft ECEF position via SPICE and derive subsatellite geolocation with `spatial.ecef_to_geodetic` (no motor CK or instrument pointing kernels), populate instrument and `Subsatellite*\*`lat/lon/colat from a single call, and write Azimuth/Elevation as 0°. Production mode derives subsatellite lat/lon from`sc_xyz_df`returned by the existing`LIBERA_SW_RAD` ellipsoid intersection. Warn when other SPICE files are listed but skipped.
- Refactor SPICE manifest handling: validate required kernel product IDs, reject duplicates, and return kernels in furnish order.
- Extend `use_geo: false` mode: Azimuth and Elevation use product fill (`-999`); warn when any `.bc`/`.bsp` files are listed but skipped.
- Manifest flag `jpss_only` requires a truthy value; `use_geo: false` and `jpss_only: true` together raise `ValueError`.
- L1A reads use `decode_times=True`; pipeline timestamps are `datetime64[ns]` only (removed `_CCSDS_EPOCH` numeric conversion paths).
- Populate `Operational_Mode` from packet OBSID; update product definition dtypes and radiance valid ranges; set `algorithm_version` at runtime.

## 0.5.4

- Add optional `use_geo` manifest configuration for ground-calibration processing. Omitting `use_geo` or setting it to `true` runs SPICE geolocation as in production. Only `use_geo: false` skips `.bc`/`.bsp` during manifest read, bypasses `KernelManager`, and writes standard product fill values for latitude, longitude, and altitude. Output manifest configuration is propagated from the input manifest.

## 0.5.3

- Use libera_utils `KernelFileCache`/`KernelManager.load_libera_dynamic_kernels` for dynamic kernel materialization and add an integration assertion that dynamic kernel loads populate the user cache. Callers must pass a **sequence** of kernel paths; integration tests and learning notebooks build an explicit sorted path list from test data directories.

## 0.5.2

- Correct the downsampling method in gain calibration so that no additional filtering occurs after calibration.

## 0.5.1

- Update the L1B Radiometer 4-channel product definition to be compatible with the latest version of libera_utils with dimension and type enforcement

## 0.5.0

- Initial l1b production algorithm, including gain calibration, geolocation, and radiance calculation.

## 0.4.5

- Adding the first geolocation calculation. Uses KernelManager from libera_utils and curryer tools.

## 0.4.4

- Update the format of the product definition for the L1B Radiometer 4-channel product to be usable with breaking changes made in libera_utils 5.0.0

## 0.4.3

- Add gain_calibration module and standard transfer function.

## 0.4.2

- Add baseline product definition for the L1B Radiometer 4-channel product, which will
  serve as the ERB continuity product during Y1 of Libera operations.

## 0.4.1

- Update dependencies to latest version of libera_utils (4.0.0)
- First set of clean up to cli and algorithm code

## 0.4.0

- Standardize the repo with pre-commit and formatting tools to match SDC standards

## 0.3.0

- Created the alpha version of the l1b radiometer algorithm
- Added learning notebooks to explain the science behind the algorithm
- Added ground calibration constants files from instrument team
- Added unit tests for the l1b radiometer algorithm to test against instrument team reference data

## 0.2.0

- Add `libera-rad` CLI for running L1b Radiometer processing from inside a Docker image
- Add "pass-through" algorithm that can be used to test processing orchestration for
  spice-jpss, spice-azel, l1b-rad, and l1b-cam processing steps
