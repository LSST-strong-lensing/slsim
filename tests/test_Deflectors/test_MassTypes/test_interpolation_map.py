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
from lenstronomy.LensModel.lens_model import LensModel
from lenstronomy.LensModel.Profiles.sis import SIS
from lenstronomy.Util import constants as const, util
from slsim.Sources.source import Source


class TestInterpolationMap(object):

    def setup_method(self):
        light = Source(z=0.5)

        # create mock convergence map
        sis = SIS()
        self.kwargs_sis = {"theta_E": 1.0, "center_x": 0, "center_y": 0}
        num_pix = 1000

        x = np.linspace(-2, 2, num_pix)
        y = np.linspace(-2, 2, num_pix)
        x_grid = np.tile(x, num_pix)  # arcseconds
        y_grid = np.repeat(y, num_pix)  # arcseconds
        grid_spacing = x[1] - x[0]
        f_xx, _, _, f_yy = sis.hessian(x_grid, y_grid, **self.kwargs_sis)
        kappa_map = util.array2image((f_xx + f_yy) / 2.0)

        # define cosmology
        cosmo = FlatLambdaCDM(H0=70, Om0=0.3)
        self.lens_cosmo = LensCosmo(cosmo=cosmo, z_lens=light.redshift, z_source=2.0)
        self.mpc2arcsec = 1 / (self.lens_cosmo.dd * const.arcsec)  # arcseconds / Mpc

        # convert to physical units
        grid_spacing_mpc = grid_spacing / self.mpc2arcsec
        density_map = kappa_map * self.lens_cosmo.sigma_crit  # Msun / Mpc^2
        potential_map = potential_from_kappa_grid(density_map, grid_spacing_mpc)  # Msun
        alpha_x_map, alpha_y_map = deflection_from_kappa_grid(
            density_map, grid_spacing_mpc
        )  # Msun / Mpc
        grid_interp_x = x / self.mpc2arcsec  # Mpc
        grid_interp_y = y / self.mpc2arcsec  # Mpc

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

        for mass in [self.mass, self.mass2]:
            lens_mass_model_list, kwargs_lens_mass = mass.mass_model_lenstronomy(
                lens_cosmo=self.lens_cosmo,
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
                / self.lens_cosmo.sigma_crit
                * self.mpc2arcsec**2,
                f_,
            )
            npt.assert_allclose(
                self.deflector_dict["alpha_x_map"]
                / self.lens_cosmo.sigma_crit
                * self.mpc2arcsec,
                f_x,
            )
            npt.assert_allclose(
                self.deflector_dict["alpha_y_map"]
                / self.lens_cosmo.sigma_crit
                * self.mpc2arcsec,
                f_y,
            )
            npt.assert_allclose(
                self.deflector_dict["grid_interp_x"] * self.mpc2arcsec, grid_interp_x
            )
            npt.assert_allclose(
                self.deflector_dict["grid_interp_y"] * self.mpc2arcsec, grid_interp_y
            )

        # check cached kwargs lens if the same lens cosmo is used
        _, kwargs_lens1 = self.mass.mass_model_lenstronomy(
            lens_cosmo=self.lens_cosmo,
        )
        _ = self.mass.mass_model_lenstronomy(
            lens_cosmo=self.lens_cosmo,
        )

        assert kwargs_lens1 is self.mass._cached_kwargs_lens

        # using a different lens cosmo should trigger a re-computation
        lens_cosmo = LensCosmo(
            cosmo=FlatLambdaCDM(H0=70, Om0=0.3),
            z_lens=self.mass._light.redshift,
            z_source=2.0,
        )
        _ = self.mass.mass_model_lenstronomy(
            lens_cosmo=lens_cosmo,
        )
        assert kwargs_lens1 is not self.mass._cached_kwargs_lens

    def test_consistency(self):
        lens_mass_model_list, kwargs_lens_mass = self.mass.mass_model_lenstronomy(
            lens_cosmo=self.lens_cosmo,
            spherical=False,
        )
        sis = SIS()
        lens_model = LensModel(
            lens_model_list=lens_mass_model_list,
            lens_redshift_list=[self.mass._light.redshift],
            multi_plane=False,
            z_source_convention=2.0,
            cosmo=FlatLambdaCDM(H0=70, Om0=0.3),
            z_source=2.0,
        )
        x = np.tile(np.linspace(-1.5, 1.5, 30), 30)
        y = np.repeat(np.linspace(-1.5, 1.5, 30), 30)

        f_x_interp, f_y_interp = lens_model.alpha(x, y, [kwargs_lens_mass])
        f_x, f_y = sis.derivatives(x, y, **self.kwargs_sis)

        # roughly 6% difference (possibly due to divergences in the deflection kernel?)
        npt.assert_allclose(f_x, f_x_interp, atol=5e-2, rtol=5e-2)
        npt.assert_allclose(f_y, f_y_interp, atol=5e-2, rtol=5e-2)

    def test_mass_properties(self):
        with pytest.raises(NotImplementedError):
            self.mass.mass_properties

    def test_ellipticity(self):
        with pytest.raises(NotImplementedError):
            self.mass.ellipticity


if __name__ == "__main__":
    pytest.main()
