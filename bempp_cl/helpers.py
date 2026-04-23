"""
Basic helpers that should be available independent of the api.

This is for module level helpers that should be available without importing
bempp_cl.api first.

"""

import time as _time
import functools as _functools
import collections as _collections


def timeit(fun):
    """Time a method in Bempp."""
    pass


IndexList = _collections.namedtuple("IndexList", ["indices", "indexptr"])


def jit_logger(name):
    """Emit a log message whenever Numba jits something."""
    pass
