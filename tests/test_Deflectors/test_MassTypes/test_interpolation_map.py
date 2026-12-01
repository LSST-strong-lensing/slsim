from copy import deepcopy
import pytest
import numpy as np
import numpy.testing as npt

from slsim.Deflectors.MassTypes.interpolation_map import InterpolationMap
from slsim.Deflectors.mass import Mass
from astropy.cosmology import FlatLambdaCDM
from lenstronomy.Cosmo.lens_cosmo import LensCosmo
from lenstronomy.LensModel.convergence_integrals import (
    potential_from_kappa_grid,
    deflection_from_kappa_grid,
)
from lenstronomy.Util import constants as const
from slsim.Sources.source import Source


class TestInterpolationMap(object):

    def setup_method(self):
        light = Source(z=0.5)

        mass_map = np.random.uniform(low=0.0, high=5.0, size=(20, 20))
        potential_map = potential_from_kappa_grid(mass_map, 1)
        alpha_x_map, alpha_y_map = deflection_from_kappa_grid(mass_map, 1)
        grid_interp_x = np.tile(np.linspace(-10, 10, 20), 20).reshape((20, 20))
        grid_interp_y = np.repeat(np.linspace(-10, 10, 20), 20).reshape((20, 20))

        self.deflector_dict = {
            "vel_disp": 200,
            "light": light,
            "potential_map": potential_map,
            "alpha_x_map": alpha_x_map,
            "alpha_y_map": alpha_y_map,
            "grid_interp_x": grid_interp_x,
            "grid_interp_y": grid_interp_y,
        }

        self.mass = InterpolationMap(**self.deflector_dict)
        self.mass2 = Mass(mass_type="INTERPOLATED", **self.deflector_dict)._mass

    def test_redshift(self):
        assert self.mass._light.redshift == self.mass2._light.redshift
        z = self.mass._light.redshift
        assert self.deflector_dict["light"].redshift == z

    def test_velocity_dispersion(self):
        vel_disp = self.mass.velocity_dispersion()
        vel_disp2 = self.mass2.velocity_dispersion()
        assert vel_disp == self.deflector_dict["vel_disp"]
        assert vel_disp == vel_disp2

    def test_mass_model_lenstronomy(self):

        cosmo = FlatLambdaCDM(H0=70, Om0=0.3)
        lens_cosmo = LensCosmo(
            cosmo=cosmo, z_lens=self.mass._light.redshift, z_source=2.0
        )
        mpc2arcsec = 1 / (lens_cosmo.dd * const.arcsec)
        for mass in [self.mass, self.mass2]:
            lens_mass_model_list, kwargs_lens_mass = mass.mass_model_lenstronomy(
                lens_cosmo=lens_cosmo,
                spherical=False,
            )
            assert len(lens_mass_model_list) == 1
            assert lens_mass_model_list[0] == "INTERPOL"

            f_ = kwargs_lens_mass["f_"]
            f_x = kwargs_lens_mass["f_x"]
            f_y = kwargs_lens_mass["f_y"]
            grid_interp_x = kwargs_lens_mass["grid_interp_x"]
            grid_interp_y = kwargs_lens_mass["grid_interp_y"]

            npt.assert_allclose(
                self.deflector_dict["potential_map"]
                / lens_cosmo.sigma_crit
                * mpc2arcsec**2,
                f_,
            )
            npt.assert_allclose(
                self.deflector_dict["alpha_x_map"] / lens_cosmo.sigma_crit * mpc2arcsec,
                f_x,
            )
            npt.assert_allclose(
                self.deflector_dict["alpha_y_map"] / lens_cosmo.sigma_crit * mpc2arcsec,
                f_y,
            )
            npt.assert_allclose(
                self.deflector_dict["grid_interp_x"] * mpc2arcsec, grid_interp_x
            )
            npt.assert_allclose(
                self.deflector_dict["grid_interp_y"] * mpc2arcsec, grid_interp_y
            )

        # check cached kwargs lens if the same lens cosmo is used
        _, kwargs_lens1 = self.mass.mass_model_lenstronomy(
            lens_cosmo=lens_cosmo,
        )
        _ = self.mass.mass_model_lenstronomy(
            lens_cosmo=lens_cosmo,
        )

        assert kwargs_lens1 is self.mass._cached_kwargs_lens

        # using a different lens cosmo should trigger a re-computation
        lens_cosmo = LensCosmo(
            cosmo=cosmo, z_lens=self.mass._light.redshift, z_source=2.0
        )
        _ = self.mass.mass_model_lenstronomy(
            lens_cosmo=lens_cosmo,
        )
        assert not (kwargs_lens1 is self.mass._cached_kwargs_lens)

    def test_mass_properties(self):
        with pytest.raises(NotImplementedError):
            self.mass.mass_properties

    def test_ellipticity(self):
        with pytest.raises(NotImplementedError):
            self.mass.ellipticity


if __name__ == "__main__":
    pytest.main()
