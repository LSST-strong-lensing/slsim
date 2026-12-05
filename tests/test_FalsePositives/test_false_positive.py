import os
import pytest
import numpy as np
from astropy.cosmology import FlatLambdaCDM
from slsim.LOS.los_individual import LOSIndividual

# import slsim.Sources as sources
# import slsim.Deflectors as deflectors
from slsim.Sources.SourcePopulation.galaxies import Galaxies
from slsim.Deflectors.DeflectorPopulation.galaxy_deflectors import GalaxyDeflectors
from slsim.Sources.SourcePopulation.point_plus_extended_sources import (
    PointPlusExtendedSources,
)

import slsim.Pipelines as pipelines
from slsim.FalsePositives.false_positive import FalsePositive
from slsim.ImageSimulation.image_simulation import (
    lens_image,
    point_source_image_without_variability,
)
from slsim.Util.param_util import magnitude_to_amplitude
import numpy.testing as npt
from astropy.units import Quantity
from astropy.table import Table

sky_area = Quantity(value=0.01, unit="deg2")
galaxy_simulation_pipeline = pipelines.SkyPyPipeline(
    skypy_config=None,
    sky_area=sky_area,
    filters=None,
)
kwargs_deflector_cut = {"band": "g", "band_max": 28, "z_min": 0.01, "z_max": 2.5}
kwargs_source_cut = {"band": "g", "band_max": 28, "z_min": 0.1, "z_max": 5.0}


@pytest.fixture
def fp_test_setup():
    cosmo = FlatLambdaCDM(H0=70, Om0=0.3)
    lens_galaxies = GalaxyDeflectors(
        red_galaxy_list=galaxy_simulation_pipeline.red_galaxies,
        kwargs_cut=kwargs_deflector_cut,
        kwargs_mass2light={},
        cosmo=cosmo,
        sky_area=sky_area,
    )
    kwargs = {"extended_source_type": "single_sersic"}
    source_galaxies = Galaxies(
        galaxy_list=galaxy_simulation_pipeline.blue_galaxies,
        kwargs_cut=kwargs_source_cut,
        cosmo=cosmo,
        sky_area=sky_area,
        catalog_type="skypy",
        **kwargs
    )
    path = os.path.dirname(__file__)
    loaded_qso_host_catalog = Table.read(
        os.path.join(path, "../TestData/qso_host_catalog.fits")
    )
    # 'e0_1', 'e0_2', 'e1_1', 'e1_2'
    loaded_qso_host_catalog.rename_column("e0_1", "e1_0")
    loaded_qso_host_catalog.rename_column("e0_2", "e2_0")
    loaded_qso_host_catalog.rename_column("e1_2", "e2_1")
    source_quasars = PointPlusExtendedSources(
        point_plus_extended_sources_list=loaded_qso_host_catalog,
        cosmo=cosmo,
        kwargs_cut={"band": "g", "band_max": 28, "z_min": 2, "z_max": 5.0},
        sky_area=Quantity(12.0, unit="deg2"),
        point_source_type="quasar",
        joint_point_source_kwargs={},
        extended_source_type="double_sersic",
    )
    return cosmo, lens_galaxies, source_galaxies, source_quasars


def test_false_positive(fp_test_setup):
    cosmo, lens_galaxies, source_galaxies, source_quasars = fp_test_setup

    single_deflector = lens_galaxies.draw_deflector()
    single_source1 = source_galaxies.draw_source()
    single_source2 = source_galaxies.draw_source()
    single_source_quasar = source_quasars.draw_source()
    lens = single_deflector
    source = single_source1
    source2 = single_source2
    source_list = [source, source2, single_source_quasar]
    los_class = LOSIndividual()

    # Create instances of FalsePositive
    false_positive_instance_1 = FalsePositive(
        source_class=source,
        deflector_class=lens,
        cosmo=cosmo,
    )
    false_positive_instance_2 = FalsePositive(
        source_class=source_list,
        deflector_class=lens,
        cosmo=cosmo,
        los_class=los_class,
    )
    required_keys = {
        "magnitude",
        "R_sersic",
        "n_sersic",
        "e1",
        "e2",
        "center_x",
        "center_y",
    }
    assert false_positive_instance_1.source_number == 1
    assert false_positive_instance_2.source_number == 3

    kw_model_1, _ = false_positive_instance_1.lenstronomy_kwargs("i")
    kw_model_2, _ = false_positive_instance_2.lenstronomy_kwargs("i")

    assert kw_model_1["lens_light_model_list"][0] == "SERSIC_ELLIPSE"
    # assert np.all(kw_model_1["lens_model_list"] == ["SIE", "SHEAR", "CONVERGENCE"])

    assert (
        len(kw_model_2["lens_light_model_list"]) == 5
    )  # 1 deflector + 2 extended sources + (2 extended sources from host double sersic) = 5 total lens light models

    assert false_positive_instance_1.source(0).extended_source.lensed is False

    # instance 2 has extended sources at index 0 and 1
    assert false_positive_instance_2.source(0).extended_source.lensed is False
    assert false_positive_instance_2.source(1).extended_source.lensed is False

    # instance 2 has a Point+Extended source (Quasar+double-sersic host) at index 2
    assert false_positive_instance_2.source(2).extended_source is not None
    assert false_positive_instance_2.source(2).point_source is not None
    assert false_positive_instance_2.source(2).extended_source.lensed is False
    assert false_positive_instance_2.source(2).point_source.lensed is False

    assert len(false_positive_instance_2.deflector_position) == 2
    assert false_positive_instance_2.deflector_redshift[0] == single_deflector.redshift
    assert false_positive_instance_1.source_redshift_list[0] == single_source1.redshift
    assert np.all(false_positive_instance_2.source_redshift_list) == np.all(
        np.array(
            [
                single_source1.redshift,
                single_source2.redshift,
                single_source_quasar.redshift,
            ]
        )
    )
    assert false_positive_instance_1.external_convergence < 0.1
    assert false_positive_instance_1.external_shear < 0.2
    assert false_positive_instance_1.einstein_radius[0] < 2.5
    assert false_positive_instance_1.deflector_magnitude(
        band="i"
    ) == single_deflector.magnitude(band="i")
    assert false_positive_instance_1.extended_source_magnitude(
        band="i"
    ) == single_source1.extended_source_magnitude(band="i")
    assert len(false_positive_instance_1.deflector_ellipticity()) == 4
    assert (
        false_positive_instance_1.deflector_stellar_mass()
        == single_deflector.stellar_mass
    )
    assert (
        set(
            false_positive_instance_1.deflector_light_model_lenstronomy(band="i")[1][
                0
            ].keys()
        )
        == required_keys
    )


def test_false_positive_toggles(fp_test_setup):
    """Test the include_deflector_light and field_galaxies additions."""
    cosmo, lens_galaxies, source_galaxies, _ = fp_test_setup

    lens = lens_galaxies.draw_deflector()
    source = source_galaxies.draw_source()
    mock_field_galaxy = source_galaxies.draw_source()

    # Test 1: Exclude deflector light
    fp_no_def_light = FalsePositive(
        source_class=source,
        deflector_class=lens,
        cosmo=cosmo,
        include_deflector_light=False,
    )
    kwargs_model_no_def, _ = fp_no_def_light.lenstronomy_kwargs("i")
    # Only the single source light model should be present
    assert len(kwargs_model_no_def["lens_light_model_list"]) == 1

    # Test 2: Include field galaxies
    fp_with_field = FalsePositive(
        source_class=source,
        deflector_class=lens,
        cosmo=cosmo,
        include_deflector_light=True,
        field_galaxies=[mock_field_galaxy],
    )
    kwargs_model_field, _ = fp_with_field.lenstronomy_kwargs("i")
    # 1 source + 1 deflector + 1 field galaxy = 3 light models
    assert len(kwargs_model_field["lens_light_model_list"]) == 3


def test_false_positive_overridden_physics_methods(fp_test_setup):
    """Tests the overridden methods in the FalsePositive class that enforce an
    'unlensed' physical scenario."""
    cosmo, lens_galaxies, source_galaxies, _ = fp_test_setup

    lens = lens_galaxies.draw_deflector()
    source = source_galaxies.draw_source()

    fp_instance = FalsePositive(
        source_class=source,
        deflector_class=lens,
        cosmo=cosmo,
    )

    # 1. Test _image_position_from_source
    x_source_test, y_source_test = 1.5, -0.75
    x_img, y_img = fp_instance._image_position_from_source(
        x_source=x_source_test, y_source=y_source_test, source_index=0
    )
    assert np.array_equal(x_img, np.array([x_source_test]))
    assert np.array_equal(y_img, np.array([y_source_test]))

    # 2. Test _point_source_magnification
    mag = fp_instance._point_source_magnification(source_index=0)
    assert np.array_equal(mag, np.array([1.0]))

    # 3. Test _point_source_arrival_times
    arrival_times = fp_instance._point_source_arrival_times(source_index=0)
    assert np.array_equal(arrival_times, np.array([0.0]))

    # 4. image positions are 1-D also for array-valued source positions
    x_img, y_img = fp_instance._image_position_from_source(
        x_source=np.array([x_source_test]),
        y_source=np.array([y_source_test]),
        source_index=0,
    )
    assert x_img.shape == (1,) and y_img.shape == (1,)


def test_false_positive_mixed_point_and_extended_sources(fp_test_setup):
    """A source without a point source (an intruder galaxy) next to one with a
    point source must not break point-source rendering: it has no point-source
    image and no magnitude, and the rendered point-source flux is that of the
    quasar alone."""
    cosmo, lens_galaxies, source_galaxies, source_quasars = fp_test_setup
    galaxy = source_galaxies.draw_source()
    quasar = source_quasars.draw_source()
    galaxy.update_center(center_x=0.5, center_y=0.0)
    quasar.update_center(center_x=-0.5, center_y=0.3)
    fp = FalsePositive(
        source_class=[galaxy, quasar],
        deflector_class=lens_galaxies.draw_deflector(),
        cosmo=cosmo,
    )

    positions = fp.point_source_image_positions()
    magnitudes = fp.point_source_magnitude("i", lensed=True)
    assert len(positions[0][0]) == 0 and len(magnitudes[0]) == 0
    assert len(positions[1][0]) == 1 and len(magnitudes[1]) == 1
    assert fp.image_number == [0, 1]
    npt.assert_almost_equal(
        magnitudes[1][0], quasar.point_source_magnitude("i"), decimal=10
    )

    mag_zero_point, num_pix = 27, 41
    psf = np.zeros((11, 11))
    psf[5, 5] = 1
    ps_image = point_source_image_without_variability(
        lens_class=fp,
        band="i",
        mag_zero_point=mag_zero_point,
        delta_pix=0.2,
        num_pix=num_pix,
        psf_kernel=psf,
        transform_pix2angle=np.diag([0.2, 0.2]),
    )
    npt.assert_almost_equal(
        ps_image.sum(),
        magnitude_to_amplitude(magnitudes[1][0], mag_zero_point),
        decimal=6,
    )
    image = lens_image(
        lens_class=fp,
        band="i",
        mag_zero_point=mag_zero_point,
        num_pix=num_pix,
        psf_kernel=psf,
        transform_pix2angle=np.diag([0.2, 0.2]),
    )
    assert image.shape == (num_pix, num_pix)


if __name__ == "__main__":
    pytest.main()
