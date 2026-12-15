import hashlib
import random

import numpy as np
import pytest


def _seed_from_nodeid(nodeid):
    """Return a deterministic 32-bit seed from a pytest node ID."""
    digest = hashlib.sha256(nodeid.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little")


@pytest.fixture(scope="module", autouse=True)
def _seed_rng_module(request):
    """Seed Python and NumPy RNGs before each test module."""
    seed = _seed_from_nodeid(request.node.nodeid)
    random.seed(seed)
    np.random.seed(seed)


@pytest.fixture(scope="function", autouse=True)
def _seed_rng_function(request):
    """Seed Python and NumPy RNGs before each test function."""
    seed = _seed_from_nodeid(request.node.nodeid)
    random.seed(seed)
    np.random.seed(seed)
