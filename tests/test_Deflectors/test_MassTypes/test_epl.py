import pytest
import numpy.testing as npt

from slsim.Deflectors.MassTypes.epl import EPL
from slsim.Deflectors.MassTypes.multipole_base import MultipoleBase
from astropy.cosmology import FlatLambdaCDM
from lenstronomy.Cosmo.lens_cosmo import LensCosmo
from slsim.Sources.source import Source


class TestEPL(object):
    """
    required quantities in dictionary:
    - 'velocity_dispersion': SIS equivalent velocity dispersion of the deflector
    - 'e1_mass': eccentricity of NFW profile
    - 'e2_mass': eccentricity of NFW profile
    - 'e1_light': eccentricity of light
    - 'e2_light': eccentricity of light
    - 'z': redshift of deflector
    """

    def setup_method(self):
        light = Source(z=0.5)
        self.deflector_dict = {
            "vel_disp": 200,
            "e1": 0.1,
            "e2": -0.1,
            "light": light,
        }
        # gamma_pl not given, hence using isothermal
        self.sie = EPL(**self.deflector_dict)

        self.light = Source(
            z=0.5, extended_source_type="single_sersic", n_sersic=1, angular_size=1
        )
        self.deflector_dict = {
            "vel_disp": 200,
            "gamma_pl": 2.1,
            "e1": 0.1,
            "e2": -0.1,
            "light": self.light,
        }
        # gamma_pl not given, hence using isothermal
        self.epl_sersic = EPL(**self.deflector_dict)

    def test_redshift(self):
        z = self.sie._light.redshift
        assert self.deflector_dict["light"].redshift == z

    def test_velocity_dispersion(self):
        vel_disp = self.sie.velocity_dispersion()
        assert vel_disp == self.deflector_dict["vel_disp"]

    def test_mass_model_lenstronomy_sie(self):
        # Should yeld SIE model as gamma = 2
        cosmo = FlatLambdaCDM(H0=70, Om0=0.3)
        lens_cosmo = LensCosmo(
            cosmo=cosmo, z_lens=self.sie._light.redshift, z_source=2.0
        )
        lens_mass_model_list, kwargs_lens_mass = self.sie.mass_model_lenstronomy(
            lens_cosmo=lens_cosmo,
            spherical=False,
        )
        assert len(lens_mass_model_list) == 1
        assert lens_mass_model_list[0] == "SIE"

        lens_mass_model_list, kwargs_lens_mass = self.sie.mass_model_lenstronomy(
            lens_cosmo=lens_cosmo,
            spherical=True,
        )
        assert len(lens_mass_model_list) == 1
        assert lens_mass_model_list[0] == "SIS"

        lens_mass_model_list, kwargs_lens_mass = self.epl_sersic.mass_model_lenstronomy(
            lens_cosmo=lens_cosmo,
            spherical=False,
        )
        assert len(lens_mass_model_list) == 1
        assert lens_mass_model_list[0] == "EPL"

        lens_mass_model_list, kwargs_lens_mass = self.epl_sersic.mass_model_lenstronomy(
            lens_cosmo=lens_cosmo,
            spherical=True,
        )
        assert len(lens_mass_model_list) == 1
        assert lens_mass_model_list[0] == "SPP"

    def test_mass_model_no_lensing(self):
        # case when z_source < z_lens
        cosmo = FlatLambdaCDM(H0=70, Om0=0.3)
        lens_cosmo = LensCosmo(
            cosmo=cosmo, z_lens=self.sie._light.redshift, z_source=0.2
        )
        lens_mass_model_list, kwargs_lens_mass = self.sie.mass_model_lenstronomy(
            lens_cosmo=lens_cosmo
        )
        assert kwargs_lens_mass[0]["theta_E"] == 0.0

    def test_halo_porperties(self):
        gamma = self.sie.mass_properties["gamma_pl"]
        assert gamma == 2.0

    def test_init(self):
        with npt.assert_raises(ValueError):
            EPL(light=self.light, e1=0, e2=0)


@pytest.fixture
def gamma_epl_sersic_instance():
    light = Source(
        z=0.5, extended_source_type="single_sersic", n_sersic=1, angular_size=1
    )
    deflector_dict = {
        "vel_disp": 200,
        "gamma_pl": 1.9,
        "e1": 0.1,
        "e2": -0.1,
        "light": light,
    }
    return EPL(**deflector_dict)


def test_mass_model_lenstronomy_gamma(gamma_epl_sersic_instance):
    # case when gamma != 2
    gamma_epl_sersic = gamma_epl_sersic_instance
    cosmo = FlatLambdaCDM(H0=70, Om0=0.3)
    lens_cosmo = LensCosmo(
        cosmo=cosmo, z_lens=gamma_epl_sersic._light.redshift, z_source=2.0
    )
    lens_mass_model_list, kwargs_lens_mass = gamma_epl_sersic.mass_model_lenstronomy(
        lens_cosmo=lens_cosmo
    )
    assert len(lens_mass_model_list) == 1
    assert lens_mass_model_list[0] == "EPL"


def test_epl_multipole_models():
    light = Source(
        z=0.5, extended_source_type="single_sersic", n_sersic=4, angular_size=0.8
    )
    cosmo = FlatLambdaCDM(H0=70, Om0=0.3)
    lens_cosmo = LensCosmo(cosmo=cosmo, z_lens=0.5, z_source=2.0)

    # Zero multipoles preserve standard SIE/EPL path and mass_properties keys
    epl_zero = EPL(light=light, vel_disp=220, gamma_pl=2.0, e1=0.1, e2=-0.05)
    assert isinstance(epl_zero, MultipoleBase)
    assert epl_zero.multipole_properties == {}
    models_zero, _ = epl_zero.mass_model_lenstronomy(lens_cosmo=lens_cosmo)
    assert models_zero == ["SIE"]
    assert "a4_a" not in epl_zero.mass_properties

    # Elliptical multipoles (default): angles stored in SLSim North-to-East
    # convention and flipped to lenstronomy East-to-North in kwargs.
    epl_mp_ell = EPL(
        light=light,
        vel_disp=220,
        gamma_pl=2.0,
        e1=0.1,
        e2=-0.05,
        a1_a=0.01,
        delta_phi_m1=0.3,
        a3_a=-0.015,
        delta_phi_m3=0.1,
        a4_a=0.02,
        delta_phi_m4=-0.05,
    )
    models_ell, kwargs_ell = epl_mp_ell.mass_model_lenstronomy(lens_cosmo=lens_cosmo)
    assert models_ell == ["EPL_MULTIPOLE_M1M3M4_ELL"]
    assert kwargs_ell[0]["gamma"] == 2.0
    assert kwargs_ell[0]["a1_a"] == 0.01
    assert kwargs_ell[0]["delta_phi_m1"] == -0.3
    assert kwargs_ell[0]["a3_a"] == -0.015
    assert kwargs_ell[0]["delta_phi_m3"] == -0.1
    assert kwargs_ell[0]["a4_a"] == 0.02
    assert kwargs_ell[0]["delta_phi_m4"] == 0.05
    props = epl_mp_ell.mass_properties
    assert props["a4_a"] == 0.02
    assert props["delta_phi_m1"] == 0.3
    assert props["delta_phi_m3"] == 0.1
    assert props["delta_phi_m4"] == -0.05
    assert props["elliptical_multipole"] is True

    # Physical orientation check: major axis along North (+y: e1_slsim > 0, e2_slsim = 0)
    # with delta_phi_m1 = +pi/4 (North-to-East) enhances kappa in the (+x, +y) quadrant
    # relative to (-x, +y).
    import numpy as np
    from lenstronomy.LensModel.lens_model import LensModel

    epl_north = EPL(
        light=light,
        theta_E=1.0,
        gamma_pl=2.0,
        e1=0.2,
        e2=0.0,
        a1_a=0.05,
        delta_phi_m1=np.pi / 4.0,
    )
    models_n, kwargs_n = epl_north.mass_model_lenstronomy(lens_cosmo=lens_cosmo)
    lm_n = LensModel(models_n)
    kappa_ne = lm_n.kappa(0.7, 0.7, kwargs_n)
    kappa_nw = lm_n.kappa(-0.7, 0.7, kwargs_n)
    assert kappa_ne > kappa_nw

    # Spherical flag overrides multipoles cleanly
    models_sph, _ = epl_mp_ell.mass_model_lenstronomy(
        lens_cosmo=lens_cosmo, spherical=True
    )
    assert models_sph == ["SIS"]

    # Circular multipoles option
    epl_mp_circ = EPL(
        light=light,
        vel_disp=220,
        gamma_pl=2.1,
        e1=0.1,
        e2=-0.05,
        a4_a=-0.02,
        elliptical_multipole=False,
    )
    models_circ, kwargs_circ = epl_mp_circ.mass_model_lenstronomy(lens_cosmo=lens_cosmo)
    assert models_circ == ["EPL_MULTIPOLE_M1M3M4"]
    assert kwargs_circ[0]["a4_a"] == -0.02
    assert kwargs_circ[0]["delta_phi_m4"] == 0.0
    assert epl_mp_circ.mass_properties["elliptical_multipole"] is False

    # No-lensing regime (z_source <= z_lens -> theta_E == 0) avoids multipole log(r/0) NaNs
    lens_cosmo_no_lens = LensCosmo(cosmo=cosmo, z_lens=0.5, z_source=0.2)
    models_nl, kwargs_nl = epl_mp_ell.mass_model_lenstronomy(
        lens_cosmo=lens_cosmo_no_lens
    )
    assert models_nl == ["SIE"]
    assert kwargs_nl[0]["theta_E"] == 0.0
    ax, ay = LensModel(models_nl).alpha(1.0, 0.0, kwargs_nl)
    assert ax == 0.0 and ay == 0.0


if __name__ == "__main__":
    pytest.main()
