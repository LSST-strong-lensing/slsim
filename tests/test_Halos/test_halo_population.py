import pytest
import numpy as np
import numpy.testing as npt
from colossus.cosmology import cosmology
from slsim.Halos.halo_population import (
    gene_e_ang_halo,
    calc_vol,
    dNhalodzdlnM_lens,
    concent_m_w_scatter,
)

# Assuming other imports are already defined, we continue from here.


def test_gene_e_ang_halo():
    Mh_ar = np.logspace(10, 16, 10)  # in units of M_sol/h
    e_h, p_h = gene_e_ang_halo(Mh_ar)
    assert all(0 <= elipticily <= 1 for elipticily in e_h)
    assert all(-180 <= p_angle <= 180 for p_angle in p_h)


def test_calc_vol():
    z_ar = np.linspace(0, 5, 10)
    cosmo = cosmology.setCosmology("planck18")
    vol_ar = calc_vol(z_ar, cosmo)
    assert all(vol > 0 for vol in vol_ar)


def test_dNhalodzdlnM_lens():
    Mh_ar = np.logspace(10, 16, 10)  # in units of M_sol/h
    z_ar = np.linspace(0, 5, 10)
    cosmo = cosmology.setCosmology("planck18")
    for z in z_ar:
        dN_ar = dNhalodzdlnM_lens(Mh_ar, z, cosmo)
        assert all(num > 0 for num in dN_ar)

    for z in z_ar:
        dN_ar = dNhalodzdlnM_lens(Mh_ar, z, cosmo, mdef="200c", model="tinker08")
        assert all(num > 0 for num in dN_ar)


def test_concent_m_w_scatter():
    Mh_ar = np.logspace(10, 16, 10)  # in units of M_sol/h
    z_ar = np.linspace(0, 5, 5)
    lnsigma = 0.3
    # cosmo = cosmology.setCosmology("planck18")
    for z in z_ar:
        con_ar = concent_m_w_scatter(Mh_ar, z, lnsigma)
        assert all(con >= 1 for con in con_ar)


def test_concent_m_w_scatter_mdef():
    from colossus.halo import concentration, mass_defs
    from slsim.Halos.halo_population import concentration_diemer19

    cosmology.setCosmology("planck18")
    Mh_ar = np.logspace(11, 15, 9)  # in units of M_sol/h
    for z in [0.1, 1.0, 3.0]:
        # default stays on the native 200c relation
        npt.assert_allclose(
            concent_m_w_scatter(Mh_ar, z, 1e-12),
            concentration.concentration(Mh_ar, "200c", z, model="diemer19"),
            rtol=1e-6,
        )
        # the fast path matches colossus' own (slow) conversion
        for mdef in ["vir", "200m", "500c", "2500c"]:
            npt.assert_allclose(
                concentration_diemer19(Mh_ar, z, mdef),
                concentration.concentration(Mh_ar, mdef, z, model="diemer19"),
                rtol=1e-3,
            )
        c_vir = concentration_diemer19(Mh_ar, z, "vir")
        # closure: (Mvir, cvir) -> (M200c, c200c) lands on the native relation
        m200c, _, c200c = mass_defs.changeMassDefinition(Mh_ar, c_vir, z, "vir", "200c")
        npt.assert_allclose(
            c200c,
            concentration.concentration(m200c, "200c", z, model="diemer19"),
            rtol=1e-3,
        )
    # a definition too far from 200c for the mass grid raises
    with pytest.raises(ValueError):
        concentration_diemer19(Mh_ar, 0.5, "100000c")
