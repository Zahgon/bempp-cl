"""Define scalar spaces on the dual grid."""

import numpy as _np
from bempp_cl.api import log

from .scalar_spaces import (
    p1_continuous_function_space,
    p0_discontinuous_function_space,
    _numba_p0_surface_gradient,
    _numba_p1_surface_gradient,
)


def dual0_function_space(
    grid,
    support_elements=None,
    segments=None,
    swapped_normals=None,
    include_boundary_dofs=False,
    truncate_at_segment_edge=False,
):
    """Define a space of DP0 functions on the dual grid."""
    pass


def dual1_function_space(
    grid,
    support_elements=None,
    segments=None,
    swapped_normals=None,
    include_boundary_dofs=None,
    truncate_at_segment_edge=False,
):
    """Define a space of DP1 functions on the dual grid."""
    pass
