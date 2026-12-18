MULTIPOLE_PARAM_NAMES = (
    "a1_a",
    "delta_phi_m1",
    "a3_a",
    "delta_phi_m3",
    "a4_a",
    "delta_phi_m4",
)


class MultipoleBase(object):
    """Mixin/base class managing m=1, 3, 4 angular multipole perturbations.

    Orientation angles ``delta_phi_m1``, ``delta_phi_m3``, and
    ``delta_phi_m4`` are stored in SLSim's North-to-East convention
    relative to the deflector semi-major axis and converted to
    lenstronomy's East-to-North convention (sign flip under the
    ``phi_lens = pi/2 - phi_slsim`` reflection) when building
    lenstronomy kwargs.
    """

    def __init__(
        self,
        a1_a=0.0,
        delta_phi_m1=0.0,
        a3_a=0.0,
        delta_phi_m3=0.0,
        a4_a=0.0,
        delta_phi_m4=0.0,
        elliptical_multipole=True,
    ):
        """
        :param a1_a: m=1 multipole perturbation amplitude (lopsidedness),
            scaled by theta_E in lenstronomy's ``EPL_MULTIPOLE_M1M3M4[_ELL]``
            convention (typical astrophysical values |a_m/a| ~ 0.01--0.02;
            Al Zaif et al. 2026).
        :param delta_phi_m1: m=1 multipole orientation [rad] relative to
            the deflector semi-major axis in SLSim's North-to-East
            convention (eccentric anomaly when ``elliptical_multipole=True``).
        :param a3_a: m=3 multipole perturbation amplitude, scaled by theta_E.
        :param delta_phi_m3: m=3 multipole orientation [rad] relative to
            the deflector semi-major axis in SLSim's North-to-East
            convention (eccentric anomaly when ``elliptical_multipole=True``).
        :param a4_a: m=4 multipole perturbation amplitude (positive=disky,
            negative=boxy at ``delta_phi_m4=0``; Van de Vyvere et al. 2022),
            scaled by theta_E.
        :param delta_phi_m4: m=4 multipole orientation [rad] relative to
            the deflector semi-major axis in SLSim's North-to-East
            convention (eccentric anomaly when ``elliptical_multipole=True``).
        :param elliptical_multipole: if True (default), uses elliptical
            multipoles ``EPL_MULTIPOLE_M1M3M4_ELL`` (exact for general axis
            ratio q; Paugnat & Gilman 2025). If False, uses circular
            multipoles ``EPL_MULTIPOLE_M1M3M4``.
        """
        self._a1_a = float(a1_a)
        self._delta_phi_m1 = float(delta_phi_m1)
        self._a3_a = float(a3_a)
        self._delta_phi_m3 = float(delta_phi_m3)
        self._a4_a = float(a4_a)
        self._delta_phi_m4 = float(delta_phi_m4)
        self._elliptical_multipole = bool(elliptical_multipole)
        self._has_multipoles = (
            (self._a1_a != 0.0) or (self._a3_a != 0.0) or (self._a4_a != 0.0)
        )
        self._multipole_kwargs_lenstronomy = {
            "a1_a": self._a1_a,
            "delta_phi_m1": (0.0 if self._delta_phi_m1 == 0.0 else -self._delta_phi_m1),
            "a3_a": self._a3_a,
            "delta_phi_m3": (0.0 if self._delta_phi_m3 == 0.0 else -self._delta_phi_m3),
            "a4_a": self._a4_a,
            "delta_phi_m4": (0.0 if self._delta_phi_m4 == 0.0 else -self._delta_phi_m4),
        }

    @property
    def has_multipoles(self):
        """Whether any higher-order multipole amplitude (m=1, 3, 4) is non-
        zero.

        :return: True if any multipole amplitude is non-zero, False
            otherwise.
        :rtype: bool
        """
        return self._has_multipoles

    @property
    def multipole_properties(self):
        """Multipole parameters in SLSim convention, or empty dict if inactive.

        :return: Dictionary of multipole amplitudes, North-to-East
            orientation angles, and ``elliptical_multipole`` flag when
            active; empty dict otherwise.
        :rtype: dict
        """
        if not self._has_multipoles:
            return {}
        return {
            "a1_a": self._a1_a,
            "delta_phi_m1": self._delta_phi_m1,
            "a3_a": self._a3_a,
            "delta_phi_m3": self._delta_phi_m3,
            "a4_a": self._a4_a,
            "delta_phi_m4": self._delta_phi_m4,
            "elliptical_multipole": self._elliptical_multipole,
        }

    def multipole_kwargs_lenstronomy(self):
        """Return multipole kwargs converted to lenstronomy's East-to-North
        convention.

        :return: Dictionary containing ``a1_a``, ``delta_phi_m1``,
            ``a3_a``, ``delta_phi_m3``, ``a4_a``, and ``delta_phi_m4``
            with angles converted to lenstronomy's convention.
        :rtype: dict
        """
        return self._multipole_kwargs_lenstronomy.copy()
