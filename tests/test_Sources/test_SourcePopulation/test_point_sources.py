import numpy as np
from astropy.cosmology import FlatLambdaCDM
from astropy.table import Table
from astropy.units import Quantity
from slsim.Sources.SourcePopulation.point_sources import PointSources
from slsim.Sources.SourceCatalogues.QuasarCatalog.simple_quasar import (
    quasar_catalog_simple,
)
from slsim.Sources.source import Source


class TestPointSources(object):

    def setup_method(self):

        sky_area = Quantity(value=0.1, unit="deg2")
        kwargs_quasars = {
            "num_quasars": 5000,
            "z_min": 0.1,
            "z_max": 5,
            "m_min": 17,
            "m_max": 25,
        }
        self.quasar_list = quasar_catalog_simple(**kwargs_quasars)
        cosmo = FlatLambdaCDM(H0=70, Om0=0.3)
        kwargs = {
            "variability_model": "light_curve",
            "kwargs_variability": None,
            "agn_driving_variability_model": None,
            "agn_driving_kwargs_variability": None,
            "lightcurve_time": None,
        }
        self.point_source = PointSources(
            point_source_list=self.quasar_list,
            cosmo=cosmo,
            sky_area=sky_area,
            kwargs_cut={},
            point_source_type="quasar",
            joint_point_source_kwargs=kwargs,
        )

    def test_source_number(self):
        number = self.point_source.source_number
        assert number > 0

    def test_draw_source(self):
        quasar = self.point_source.draw_source()
        assert isinstance(quasar, object)
        assert quasar.redshift > 0

    def test_draw_source_redshift_window(self):
        z = self.quasar_list["z"]
        quasar = self.point_source.draw_source(z_max=2.0, z_min=1.0)
        assert 1.0 <= quasar.redshift < 2.0
        # nothing in the window: None, so that callers (e.g. FalsePositivePop) can redraw
        assert self.point_source.draw_source(z_max=float(min(z))) is None

    def test_draw_source_at_zero_redshift(self):
        """Objects at z = 0 (e.g. stars) pass the default lower redshift limit
        of draw_source() (FalsePositivePop only passes z_max)."""
        stars = Table(
            {"z": np.zeros(10), **{f"ps_mag_{b}": np.full(10, 20.0) for b in "ugrizy"}}
        )
        star_population = PointSources(
            point_source_list=stars,
            cosmo=FlatLambdaCDM(H0=70, Om0=0.3),
            sky_area=Quantity(value=0.1, unit="deg2"),
            # the catalog selection keeps z > z_min, so z = 0 needs z_min < 0 here
            kwargs_cut={"z_min": -1e-10},
            point_source_type="quasar",
        )
        star = star_population.draw_source(z_max=0.5)
        assert isinstance(star, Source)
        assert star.redshift == 0

    def test_point_source_init(self):
        sky_area = Quantity(value=0.1, unit="deg2")
        cosmo = FlatLambdaCDM(H0=70, Om0=0.3)
        point_sources = PointSources(
            point_source_list=self.quasar_list,
            cosmo=cosmo,
            sky_area=sky_area,
            kwargs_cut=None,
            point_source_type="quasar",
            joint_point_source_kwargs=None,
        )
        point_source = point_sources.draw_source()
        assert isinstance(point_source, Source)

    def test_catalog_overrides_joint_kwargs_on_collision(self):
        """A catalog column should override a same-named joint kwarg, and
        should not crash."""
        sky_area = Quantity(value=0.1, unit="deg2")
        cosmo = FlatLambdaCDM(H0=70, Om0=0.3)
        catalog = self.quasar_list.copy()
        catalog["black_hole_mass_exponent"] = 9.0
        kwargs = {
            "variability_model": "light_curve",
            "kwargs_variability": None,
            "black_hole_mass_exponent": 7.0,
        }
        point_sources = PointSources(
            point_source_list=catalog,
            cosmo=cosmo,
            sky_area=sky_area,
            kwargs_cut={},
            point_source_type="quasar",
            joint_point_source_kwargs=kwargs,
        )
        source = point_sources.draw_source()
        assert source.point_source._black_hole_mass_exponent == 9.0
