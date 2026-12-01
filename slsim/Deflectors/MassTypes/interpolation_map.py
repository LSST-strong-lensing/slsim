from slsim.Deflectors.MassTypes.mass_base import MassBase
from lenstronomy.Util import constants as const


class InterpolationMap(MassBase):
    """Class of a lens model consisting of pre-computed potential and
    deflection maps."""

    def __init__(
        self,
        light,
        potential_map,
        alpha_x_map,
        alpha_y_map,
        grid_interp_x,
        grid_interp_y,
        vel_disp=None,
    ):
        """NOTE: All distance units are assumed to be physical Mpc.

        :param light: light model (used for position of deflector and stellar mass density profile)
        :type light: ~slsim.Sources.source.Source() class instance of ParticleMap model
        :param potential_map: A map of pre-computed lensing potentials on a grid, in units of Msun.
            These values are converted to lenstronomy convention using the supplied cosmology
            by dividing by the critical surface density and converting Mpc^2 to arcseconds^2.
        :type potential_map: 2d array of floats
        :param alpha_x_map: A map of pre-computed x-deflections on a grid, in units of Msun/Mpc.
            These values are converted to lenstronomy convention using the supplied cosmology
            by dividing by the critical surface density and converting Mpc to arcseconds.
        :type alpha_x_map: 2d array of floats
        :param alpha_y_map: A map of pre-computed y-deflections on a grid, in units of Msun/Mpc.
            These values are converted to lenstronomy convention using the supplied cosmology
            by dividing by the critical surface density and converting Mpc to arcseconds.
        :type alpha_y_map: 2d array of floats
        :param grid_interp_x: Array of x-coordinates in units of Mpc, corresponding to the x-axis
            of the grid used in the potential/deflection maps. This is converted to units of arcseconds
            using the supplied cosmology.
        :type grid_interp_x: 1d array of floats
        :param grid_interp_y: Array of y-coordinates in units of Mpc, corresponding to the y-axis
            of the grid used in the potential/deflection maps. This is converted to units of arcseconds
            using the supplied cosmology.
        :type grid_interp_y: 1d array of floats
        :param vel_disp: velocity dispersion [km/s], optional as pre-computed value.
            ATTENTION: consistency is not checked with mass profile.
        """
        super().__init__(light=light, vel_disp=vel_disp)
        self._f = potential_map
        self._f_x = alpha_x_map
        self._f_y = alpha_y_map
        self._grid_interp_x_mpc = grid_interp_x
        self._grid_interp_y_mpc = grid_interp_y

        self._cached_lens_cosmo = None
        self._cached_kwargs_lens = None

    def velocity_dispersion(self, cosmo=None):
        """Velocity dispersion of deflector. Simplified assumptions on
        anisotropy and averaged over the half-light radius.

        :param cosmo: cosmology
        :type cosmo: ~astropy.cosmology class
        :return: velocity dispersion [km/s]
        """
        return self._vel_disp

    def mass_model_lenstronomy(self, lens_cosmo, spherical=None):
        """Returns lens model instance and parameters in lenstronomy
        conventions.

        :param lens_cosmo: lens cosmology model
        :type lens_cosmo: ~lenstronomy.Cosmo.LensCosmo instance
        :param spherical: unused argument in this class
        :return: lens_mass_model_list, kwargs_lens_mass
        """
        lens_mass_model_list = ["INTERPOL"]

        if self._cached_lens_cosmo != lens_cosmo or self._cached_kwargs_lens is None:
            mpc2arcsec = 1 / (lens_cosmo.dd * const.arcsec)  # arcsec / Mpc
            grid_interp_x = self._grid_interp_x_mpc * mpc2arcsec  # arcseconds
            grid_interp_y = self._grid_interp_y_mpc * mpc2arcsec  # arcseconds

            f_ = self._f / lens_cosmo.sigma_crit * mpc2arcsec**2  # arcseconds^2

            f_x = self._f_x / lens_cosmo.sigma_crit * mpc2arcsec  # arcseconds
            f_y = self._f_y / lens_cosmo.sigma_crit * mpc2arcsec  # arcseconds

            kwargs_lens = {
                "grid_interp_x": grid_interp_x,
                "grid_interp_y": grid_interp_y,
                "f_": f_,
                "f_x": f_x,
                "f_y": f_y,
            }

            self._cached_kwargs_lens = kwargs_lens
            self._cached_lens_cosmo = lens_cosmo

        return lens_mass_model_list, self._cached_kwargs_lens

    @property
    def mass_properties(self):
        """Properties of the deflector.

        :return:
        """
        raise NotImplementedError

    @property
    def ellipticity(self):
        """Deflector eccentricities.

        :return: e1, e2
        """
        raise NotImplementedError
