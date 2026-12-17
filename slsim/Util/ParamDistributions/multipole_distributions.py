import numpy as np

from slsim.Deflectors.MassTypes.multipole_base import MULTIPOLE_PARAM_NAMES

_MULTIPOLE_ALLOWED_KEYS = set(MULTIPOLE_PARAM_NAMES) | {"elliptical_multipole"}


class MultiPoleDistributions(object):
    """Class managing validation and sampling of m=1, 3, 4 multipole
    perturbations for deflector populations.

    Can be inherited by population classes such as ``DeflectorsBase`` so
    multipole sampling logic stays decoupled from the core population
    code. Orientation angles follow SLSim's North-to-East convention
    relative to the deflector semi-major axis.
    """

    def __init__(self, kwargs_multipole=None):
        """
        :param kwargs_multipole: Optional multipole perturbation configuration
            (maps to lenstronomy ``EPL_MULTIPOLE_M1M3M4_ELL`` by default, or
            ``EPL_MULTIPOLE_M1M3M4`` when ``elliptical_multipole=False``;
            Paugnat & Gilman 2025, Van de Vyvere et al. 2022, Al Zaif et al.
            2026). Allowed keys are ``a1_a``, ``delta_phi_m1``, ``a3_a``,
            ``delta_phi_m3``, ``a4_a``, ``delta_phi_m4``, and
            ``elliptical_multipole`` (bool, default True). Each numeric key
            may be a float or a distribution dict ``{"mean": ..., "std_dev": ...}``
            or ``{"min": ..., "max": ...}``. When an amplitude is set without
            an explicit angle, ``delta_phi_m1`` defaults to U(-pi, pi),
            ``delta_phi_m3`` to U(-pi/6, pi/6), and ``delta_phi_m4`` to 0.0
            (aligned with the major axis: positive ``a4_a`` is disky, negative
            is boxy).
        :type kwargs_multipole: dict or None
        """
        if kwargs_multipole is not None:
            self._validate_kwargs_multipole(kwargs_multipole)
        self._kwargs_multipole = kwargs_multipole

    @staticmethod
    def _validate_kwargs_multipole(kwargs_multipole):
        """Validate ``kwargs_multipole`` keys and parameter specifications."""
        if not isinstance(kwargs_multipole, dict):
            raise ValueError("kwargs_multipole must be a dict or None.")
        unknown_keys = set(kwargs_multipole.keys()) - _MULTIPOLE_ALLOWED_KEYS
        if unknown_keys:
            raise ValueError(
                f"Unknown keys in kwargs_multipole: {sorted(unknown_keys)}. "
                f"Allowed keys: {sorted(_MULTIPOLE_ALLOWED_KEYS)}."
            )
        for key, spec in kwargs_multipole.items():
            if key == "elliptical_multipole":
                if not isinstance(spec, bool):
                    raise ValueError("elliptical_multipole must be a bool.")
                continue
            if isinstance(spec, (int, float)) and not isinstance(spec, bool):
                continue
            if isinstance(spec, dict) and (
                ("mean" in spec and "std_dev" in spec)
                or ("min" in spec and "max" in spec)
            ):
                continue
            raise ValueError(
                f"Unsupported specification for '{key}' in kwargs_multipole: {spec}. "
                "Provide a float, {'mean': ..., 'std_dev': ...}, or {'min': ..., 'max': ...}."
            )

    @staticmethod
    def _sample_multipole_value(spec):
        """Draw a single scalar multipole parameter from a float or dict
        spec."""
        if isinstance(spec, dict):
            if "mean" in spec and "std_dev" in spec:
                return float(np.random.normal(loc=spec["mean"], scale=spec["std_dev"]))
            return float(np.random.uniform(low=spec["min"], high=spec["max"]))
        return float(spec)

    def draw_multipole_params(self):
        """Sample multipole parameters for one deflector realization."""
        if self._kwargs_multipole is None:
            return {}
        drawn = {}
        for key in MULTIPOLE_PARAM_NAMES:
            if key in self._kwargs_multipole:
                drawn[key] = self._sample_multipole_value(self._kwargs_multipole[key])
        if (
            "a1_a" in self._kwargs_multipole
            and "delta_phi_m1" not in self._kwargs_multipole
        ):
            drawn["delta_phi_m1"] = float(np.random.uniform(-np.pi, np.pi))
        if (
            "a3_a" in self._kwargs_multipole
            and "delta_phi_m3" not in self._kwargs_multipole
        ):
            drawn["delta_phi_m3"] = float(np.random.uniform(-np.pi / 6.0, np.pi / 6.0))
        if (
            "a4_a" in self._kwargs_multipole
            and "delta_phi_m4" not in self._kwargs_multipole
        ):
            drawn["delta_phi_m4"] = 0.0
        if "elliptical_multipole" in self._kwargs_multipole:
            drawn["elliptical_multipole"] = self._kwargs_multipole[
                "elliptical_multipole"
            ]
        return drawn
