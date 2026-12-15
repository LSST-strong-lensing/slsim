import numpy as np
import scipy.stats as st
from colossus.halo import concentration, mass_defs
from colossus.lss import mass_function


def gene_e_ang_halo(Mh):
    """Ellipticity.

     .. math::
        ellipticity = \\equic \\1 - q

    where q is axis ratio
    and Position angle of the halo.

    :param Mh: halo mass
    :type  Mh: ndarray
    :return:  e, p, ellipticity of 1-q, where q is axis ratio and position angle of halos.
    """
    n = len(Mh)
    e = gene_e_halo(Mh)
    p = gene_ang(n)
    return e, p


def gene_ang(n):
    """Position angle of the halo.

    :param n: length of halo mass nd.array
    :type  n: int
    :return: position angle of halos in units of degree
    """
    return (np.random.rand(n) - 0.5) * 360.0


def gene_e_halo(Mh):
    """Ellipticity.

     .. math::
        ellipticity = \\equic \\1 - q

    of halos in T. Okabe et al. 2020
    arxiv: 2005.11469

    :param Mh: halo mass
    :type Mh: ndarray
    :return: ellipticity of halos
    """
    log10Mh = np.log10(Mh)  # log10([Modot/h])
    elip_fit = (
        0.09427281271709388 * log10Mh - 0.9477721865885471
    )  # T. Okabe 2020 Table 3
    se = 0.13  # T. Okabe 2020 Figure 9
    n = len(Mh)
    elip_fit[elip_fit < 0.233] = 0.233
    elip = st.truncnorm.rvs(
        (0.0 - elip_fit) / se, (0.9 - elip_fit) / se, loc=elip_fit, scale=se, size=n
    )
    return elip


def calc_vol(z, cosmo_col):
    """Volume appeared in cosmological 3D integral.

    :param z: redshift
    :type z: float
    :param cosmo_col: An instance of a colossus cosmology model
    :type cosmo_col: colossus.cosmology instance
    :return: volume
    :rtype: float
    """
    dis = cosmo_col.angularDiameterDistance(z) / (cosmo_col.H0 / 100.0)
    drdz = (2997.92458 / ((1.0 + z) * cosmo_col.Ez(z))) / (cosmo_col.H0 / 100.0)

    # 3282.806350011744 is 1rad^2 = 3282.806350011744[deg^2]
    # multiply fov[deg^2] to obtain the expected number to be observed after by KA
    return (dis * dis / 3282.806350011744) * drdz * (1.0 + z) * (1.0 + z) * (1.0 + z)


def dNhalodzdlnM_lens(M, z, cosmo_col, **massfunction_kwargs):
    """Compute the differential number density of halos with respect to
    redshift and log halo mass, per a unit of solid angle [deg^2]

    :param M: The masses of the dark matter halos (solar masses / h).
    :type  M: ndarray, float
    :param z: The redshift at which to compute the differential number
        density.
    :type  z: float
    :param cosmo_col: An instance of an colossus cosmology model
    :type cosmo_col: colossus.cosmology instance
    :return: dNhalodzdlnM, The differential number density of halos per
        unit redshift per natural log mass interval per unit area in
        units of #/deg^2/dlnM[M_sol/h].

    Any kwargs are passed into `colossus.mass_function.massFunction`. Useful params are model and mdef.
    Default model is sheth99 with mdef fof.
    """

    massfunction_params = {"mdef": "fof", "model": "sheth99"}
    massfunction_params.update(**massfunction_kwargs)

    dvoldzdO = calc_vol(z, cosmo_col)
    hhh = (cosmo_col.H0 / 100.0) ** 3
    mfunc_so = (
        mass_function.massFunction(M, z, q_out="dndlnM", **massfunction_params) * hhh
    )
    return dvoldzdO * mfunc_so


def concent_m_w_scatter(m, z, sig, mdef="200c"):
    """Concentration parameter of halos in B. Diemer and A. V. Kravtsov, 2015
    with updated parameters of  Diemer & Joyce 2019 arXiv:1407.4730 [astro-
    ph.CO]. arXiv:1809.07326 [astro-ph.CO].

    :param m: halo mass in units of M_sol/h, in the mass definition mdef
    :type  m: nd.array
    :param z: redshift
    :type  z: float
    :param sig: intrinsic scatter of logarithmic concentration parameter
    :type  sig: float
    :param mdef: mass definition of m and of the returned concentration.
        Any spherical-overdensity definition supported by colossus, e.g.
        "200c", "vir", "200m" or "500c".
    :type  mdef: str
    :return: con_halo: ndarray, concentration parameter of halos
    """
    con_mean = concentration_diemer19(m, z, mdef)
    sca = np.random.lognormal(0.0, sig, len(m))
    con = con_mean * sca
    con[con < 1.0] = 1.0  # TODO check
    return con


def concentration_diemer19(m, z, mdef="200c"):
    """Mean concentration of Diemer & Joyce 2019 in any mass definition.

    The relation is native to "200c". For other definitions the native
    relation is evaluated on a grid of M200c, converted to mdef assuming
    NFW profiles, and interpolated in log mass. This equals colossus'
    concentration(m, mdef, z, model="diemer19") to < 1e-3 but is
    vectorized; colossus root-finds halo by halo for a non-native mdef.

    :param m: halo mass in units of M_sol/h, in the mass definition mdef
    :type  m: nd.array
    :param z: redshift
    :type  z: float
    :param mdef: mass definition of m and of the returned concentration.
        Any spherical-overdensity definition supported by colossus, e.g.
        "200c", "vir", "200m" or "500c".
    :type  mdef: str
    :return: mean concentration
    """
    m = np.asarray(m, dtype=float)
    if mdef == "200c":
        return concentration.concentration(m, "200c", z, model="diemer19")
    # 1 dex margin so that the converted grid covers m for definitions far
    # from 200c (e.g. "2500c")
    log_lo = np.log10(np.min(m)) - 1.0
    log_hi = np.log10(np.max(m)) + 1.0
    n_grid = int((log_hi - log_lo) / 0.05) + 1
    m200c = np.logspace(log_lo, log_hi, n_grid)
    c200c = concentration.concentration(m200c, "200c", z, model="diemer19")
    m_mdef, _, c_mdef = mass_defs.changeMassDefinition(m200c, c200c, z, "200c", mdef)
    if np.min(m) < m_mdef[0] or np.max(m) > m_mdef[-1]:
        raise ValueError(f"mass range not covered for mdef={mdef}.")
    return np.exp(np.interp(np.log(m), np.log(m_mdef), np.log(c_mdef)))
