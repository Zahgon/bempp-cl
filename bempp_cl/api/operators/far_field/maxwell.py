"""Maxwell far-field operators."""

import numpy as _np


def electric_field(
    space,
    points,
    wavenumber,
    parameters=None,
    assembler="dense",
    device_interface=None,
    precision=None,
):
    """Return a Maxwell electric far-field potential operator."""
    pass


def magnetic_field(
    space,
    points,
    wavenumber,
    parameters=None,
    assembler="dense",
    device_interface=None,
    precision=None,
):
    """Return a Maxwell magnetic far-field potential operator."""
    pass


# def magnetic_field(
# space, points, wavenumber, parameters=None, device_interface=None, precision=None
# ):
# """Return a Maxwell magnetic field potential operator."""
# from bempp_cl.core.dense_potential_assembler import DensePotentialAssembler
# from bempp_cl.api.operators import OperatorDescriptor
# from bempp_cl.api.operators import _add_wavenumber
# from bempp_cl.api.assembly.potential_operator import PotentialOperator

# options = {}
# options["KERNEL_FUNCTION"] = "helmholtz_gradient"
# _add_wavenumber(options, wavenumber)

# return PotentialOperator(
# DensePotentialAssembler(
# space,
# OperatorDescriptor(
# "maxwell_magnetic_field_potential", options, "maxwell_magnetic_field"
# ),
# points,
# 3,
# True,
# device_interface,
# precision,
# parameters=parameters,
# )
# )
