"""Definition of shapesets on the reference element."""

import numba as _numba
import numpy as _np


class Shapeset(object):
    """Definintion of a shapeset on a reference element."""

    def __init__(self, identifier):
        """Define a shapeset from its identifier."""
        data = _SHAPESETS[identifier]

        self._evaluate = data["evaluate"]
        self._gradient = data["gradient"]
        self._number_of_shape_functions = data["number_of_shape_functions"]
        self._identifier = data["identifier"]
        self._dimension = data["dimension"]

    @property
    def evaluate(self):
        """Evaluate the shapeset."""
        return self._evaluate

    @property
    def gradient(self):
        """Evaluate the gradient of the shapeset."""
        pass

    @property
    def number_of_shape_functions(self):
        """Return the number of shape functions."""
        pass

    @property
    def identifier(self):
        """Return identifier of this shapeset."""
        pass

    @property
    def dimension(self):
        """Return the dimension of the shapeset."""
        pass


@_numba.njit
def _p0_shapeset_evaluate(local_coordinates):
    """Evaluate P0 shapeset."""
    pass


@_numba.njit
def _p0_shapeset_gradient(local_coordinates):
    """Evaluate P0 gradient."""
    pass


@_numba.njit
def _p1_disc_shapeset_evaluate(local_coordinates):
    """Evaluate P1 discontinuous shapeset."""
    pass


@_numba.njit
def _p1_disc_shapeset_gradient(local_coordinates):
    """Evaluate P1 discontinuous shapeset gradient."""
    pass


@_numba.njit
def _rwg0_shapeset_evaluate(local_coordinates):
    """Evaluate RWG 0 shapeset."""
    pass


@_numba.njit
def _rwg0_shapeset_gradient(local_coordinates):
    """Evaluate RWG 0 shapeset gradient."""
    pass


@_numba.njit
def _snc0_shapeset_gradient(local_coordinates):
    """Evaluate SNC 0 shapeset gradient."""
    pass


_SHAPESETS = {
    "p0_discontinuous": {
        "evaluate": _p0_shapeset_evaluate,
        "gradient": _p0_shapeset_gradient,
        "number_of_shape_functions": 1,
        "identifier": "p0_discontinuous",
        "dimension": 1,
    },
    "p1_discontinuous": {
        "evaluate": _p1_disc_shapeset_evaluate,
        "gradient": _p1_disc_shapeset_gradient,
        "number_of_shape_functions": 3,
        "identifier": "p1_discontinuous",
        "dimension": 1,
    },
    "rwg0": {
        "evaluate": _rwg0_shapeset_evaluate,
        "gradient": _rwg0_shapeset_gradient,
        "number_of_shape_functions": 3,
        "identifier": "rwg0",
        "dimension": 2,
    },
    "snc0": {
        "evaluate": _rwg0_shapeset_evaluate,
        "gradient": _snc0_shapeset_gradient,
        "number_of_shape_functions": 3,
        "identifier": "snc0",
        "dimension": 2,
    },
}
