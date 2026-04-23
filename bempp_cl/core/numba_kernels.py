"""Kernels for assembly using Numba."""

import numba as _numba
import numpy as _np

M_INV_4PI = 1.0 / (4 * _np.pi)


def select_numba_kernels(operator_descriptor, mode="regular"):
    """Select the Numba kernels."""
    assembly_functions_singular = {
        "default_scalar": default_scalar_singular_kernel,
        "laplace_hypersingular": laplace_hypersingular_singular,
        "helmholtz_hypersingular": helmholtz_hypersingular_singular,
        "modified_helmholtz_hypersingular": modified_helmholtz_hypersingular_singular,
        "maxwell_electric_field": maxwell_efield_singular,
        "maxwell_magnetic_field": maxwell_mfield_singular,
    }

    assembly_functions_regular = {
        "default_scalar": default_scalar_regular_kernel,
        "laplace_hypersingular": laplace_hypersingular_regular,
        "helmholtz_hypersingular": helmholtz_hypersingular_regular,
        "modified_helmholtz_hypersingular": modified_helmholtz_hypersingular_regular,
        "maxwell_electric_field": maxwell_efield_regular_assembler,
        "maxwell_magnetic_field": maxwell_mfield_regular_assembler,
    }
    assembly_function_potential = {
        "default_scalar": default_scalar_potential_kernel,
        "maxwell_electric_field": maxwell_efield_potential,
        "maxwell_magnetic_field": maxwell_mfield_potential,
        "maxwell_magnetic_far_field": maxwell_mfield_far_field,
        "maxwell_electric_far_field": maxwell_efield_far_field,
    }

    assembly_functions_sparse = {"default_sparse": default_sparse_kernel}

    kernel_functions_regular = {
        "laplace_single_layer": laplace_single_layer_regular,
        "laplace_double_layer": laplace_double_layer_regular,
        "laplace_adjoint_double_layer": laplace_adjoint_double_layer_regular,
        "helmholtz_single_layer": helmholtz_single_layer_regular,
        "helmholtz_double_layer": helmholtz_double_layer_regular,
        "helmholtz_far_field_single_layer": helmholtz_far_field_single_layer,
        "helmholtz_far_field_double_layer": helmholtz_far_field_double_layer,
        "helmholtz_adjoint_double_layer": helmholtz_adjoint_double_layer_regular,
        "modified_helmholtz_single_layer": modified_helmholtz_single_layer_regular,
        "modified_helmholtz_double_layer": modified_helmholtz_double_layer_regular,
        "modified_helmholtz_adjoint_double_layer": modified_helmholtz_adjoint_double_layer_regular,
    }

    kernel_functions_singular = {
        "laplace_single_layer": laplace_single_layer_singular,
        "laplace_double_layer": laplace_double_layer_singular,
        "laplace_adjoint_double_layer": laplace_adjoint_double_layer_singular,
        "helmholtz_single_layer": helmholtz_single_layer_singular,
        "helmholtz_double_layer": helmholtz_double_layer_singular,
        "helmholtz_adjoint_double_layer": helmholtz_adjoint_double_layer_singular,
        "modified_helmholtz_single_layer": modified_helmholtz_single_layer_singular,
        "modified_helmholtz_double_layer": modified_helmholtz_double_layer_singular,
        "modified_helmholtz_adjoint_double_layer": modified_helmholtz_adjoint_double_layer_singular,
    }

    kernel_functions_sparse = {
        "l2_identity": l2_identity_kernel,
        "laplace_beltrami": laplace_beltrami_kernel,
        "_vector_grad_product": _vector_grad_product_kernel,
        "_curl_curl_product": _curl_curl_product_kernel,
    }

    if mode == "regular":
        return (
            assembly_functions_regular[operator_descriptor.assembly_type],
            kernel_functions_regular[operator_descriptor.kernel_type],
        )
    elif mode == "singular":
        return (
            assembly_functions_singular[operator_descriptor.assembly_type],
            kernel_functions_singular[operator_descriptor.kernel_type],
        )
    elif mode == "sparse":
        return (
            assembly_functions_sparse[operator_descriptor.assembly_type],
            kernel_functions_sparse[operator_descriptor.kernel_type],
        )
    elif mode == "potential":
        return (
            assembly_function_potential[operator_descriptor.assembly_type],
            kernel_functions_regular[operator_descriptor.kernel_type],
        )
    else:
        raise ValueError("Unknown mode.")


@_numba.jit(nopython=True, parallel=False, error_model="numpy", fastmath=True, boundscheck=False)
def get_piola_transform(grid_data, elements, local_points):
    """Compute the Piola transform."""
    pass


@_numba.jit(nopython=True, parallel=False, error_model="numpy", fastmath=True, boundscheck=False)
def get_edge_lengths(grid_data, elements):
    """Compute the edge lengths for the given elements."""
    pass


@_numba.jit(nopython=True, parallel=False, error_model="numpy", fastmath=True, boundscheck=False)
def get_global_points(grid_data, elements, local_points):
    """Get global points."""
    pass


@_numba.jit(nopython=True, parallel=False, error_model="numpy", fastmath=True, boundscheck=False)
def get_normals(grid_data, nrepetitions, elements, multipliers):
    """Get normals to be repeated n times per element."""
    output = _np.empty((3, nrepetitions * len(elements)), dtype=grid_data.normals.dtype)
    for index, element in enumerate(elements):
        for dim in range(3):
            for n in range(nrepetitions):
                output[dim, nrepetitions * index + n] = grid_data.normals[element, dim] * multipliers[element]

    return output


@_numba.jit(nopython=True, parallel=False, error_model="numpy", fastmath=True, boundscheck=False)
def elements_adjacent(elements, index1, index2):
    """Check if two elements are adjacent."""
    pass


@_numba.jit(nopython=True, parallel=False, error_model="numpy", fastmath=True, boundscheck=False)
def laplace_single_layer_regular(test_point, trial_points, test_normal, trial_normals, kernel_parameters):
    """Evaluate Laplace single layer for regular kernels."""
    pass


@_numba.jit(nopython=True, parallel=False, error_model="numpy", fastmath=True, boundscheck=False)
def laplace_double_layer_regular(test_point, trial_points, test_normal, trial_normals, kernel_parameters):
    """Evaluate Laplace double layer for regular kernels."""
    pass


@_numba.jit(nopython=True, parallel=False, error_model="numpy", fastmath=True, boundscheck=False)
def laplace_adjoint_double_layer_regular(test_point, trial_points, test_normal, trial_normals, kernel_parameters):
    """Evaluate Laplace adjoint double layer for regular kernels."""
    pass


@_numba.jit(nopython=True, parallel=False, error_model="numpy", fastmath=True, boundscheck=False)
def laplace_single_layer_singular(test_points, trial_points, test_normal, trial_normal, kernel_parameters):
    """Evaluate Laplace single layer for singular kernels."""
    pass


@_numba.jit(nopython=True, parallel=False, error_model="numpy", fastmath=True, boundscheck=False)
def laplace_double_layer_singular(test_points, trial_points, test_normal, trial_normal, kernel_parameters):
    """Evaluate Laplace double layer for singular kernels."""
    pass


@_numba.jit(nopython=True, parallel=False, error_model="numpy", fastmath=True, boundscheck=False)
def laplace_adjoint_double_layer_singular(test_points, trial_points, test_normal, trial_normal, kernel_parameters):
    """Evaluate Laplace adjoint double layer for singular kernels."""
    pass


@_numba.jit(nopython=True, parallel=False, error_model="numpy", fastmath=True, boundscheck=False)
def helmholtz_single_layer_regular(test_point, trial_points, test_normal, trial_normals, kernel_parameters):
    """Evaluate Helmholtz single layer for regular kernels."""
    pass


@_numba.jit(nopython=True, parallel=False, error_model="numpy", fastmath=True, boundscheck=False)
def helmholtz_double_layer_regular(test_point, trial_points, test_normal, trial_normals, kernel_parameters):
    """Evaluate Helmholtz double layer for regular kernels."""
    pass


@_numba.jit(nopython=True, parallel=False, error_model="numpy", fastmath=True, boundscheck=False)
def helmholtz_adjoint_double_layer_regular(test_point, trial_points, test_normal, trial_normals, kernel_parameters):
    """Evaluate Helmholtz adjoint double layer for regular kernels."""
    pass


@_numba.jit(nopython=True, parallel=False, error_model="numpy", fastmath=True, boundscheck=False)
def helmholtz_far_field_single_layer(test_point, trial_points, test_normal, trial_normals, kernel_parameters):
    """Evaluate Helmholtz single layer for regular kernels."""
    pass


@_numba.jit(nopython=True, parallel=False, error_model="numpy", fastmath=True, boundscheck=False)
def helmholtz_far_field_double_layer(test_point, trial_points, test_normal, trial_normals, kernel_parameters):
    """Evaluate Helmholtz single layer for regular kernels."""
    pass


@_numba.jit(nopython=True, parallel=False, error_model="numpy", fastmath=True, boundscheck=False)
def helmholtz_single_layer_singular(test_points, trial_points, test_normal, trial_normal, kernel_parameters):
    """Evaluate Helmholtz single layer for regular kernels."""
    pass


@_numba.jit(nopython=True, parallel=False, error_model="numpy", fastmath=True, boundscheck=False)
def helmholtz_double_layer_singular(test_points, trial_points, test_normal, trial_normal, kernel_parameters):
    """Evaluate Helmholtz double layer for singular kernels."""
    pass


@_numba.jit(nopython=True, parallel=False, error_model="numpy", fastmath=True, boundscheck=False)
def helmholtz_adjoint_double_layer_singular(test_points, trial_points, test_normal, trial_normal, kernel_parameters):
    """Evaluate Helmholtz adjoint double layer for singular kernels."""
    pass


@_numba.jit(nopython=True, parallel=False, error_model="numpy", fastmath=True, boundscheck=False)
def modified_helmholtz_single_layer_regular(test_points, trial_points, test_normal, trial_normal, kernel_parameters):
    """Evaluate Modified Helmholtz single layer for regular kernels."""
    pass


@_numba.jit(nopython=True, parallel=False, error_model="numpy", fastmath=True, boundscheck=False)
def modified_helmholtz_single_layer_singular(test_points, trial_points, test_normal, trial_normal, kernel_parameters):
    """Evaluate Modified Helmholtz single layer for singular kernels."""
    pass


@_numba.jit(nopython=True, parallel=False, error_model="numpy", fastmath=True, boundscheck=False)
def modified_helmholtz_double_layer_regular(test_points, trial_points, test_normal, trial_normal, kernel_parameters):
    """Evaluate Modified Helmholtz double layer for regular kernels."""
    pass


@_numba.jit(nopython=True, parallel=False, error_model="numpy", fastmath=True, boundscheck=False)
def modified_helmholtz_double_layer_singular(test_points, trial_points, test_normal, trial_normal, kernel_parameters):
    """Evaluate Modified Helmholtz double layer for singular kernels."""
    pass


@_numba.jit(nopython=True, parallel=False, error_model="numpy", fastmath=True, boundscheck=False)
def modified_helmholtz_adjoint_double_layer_regular(
    test_points, trial_points, test_normal, trial_normal, kernel_parameters
):
    """Evaluate Modified Helmholtz adjoint double layer for regular kernels."""
    pass


@_numba.jit(nopython=True, parallel=False, error_model="numpy", fastmath=True, boundscheck=False)
def modified_helmholtz_adjoint_double_layer_singular(
    test_points, trial_points, test_normal, trial_normal, kernel_parameters
):
    """Evaluate Modified Helmholtz adjoint double layer for singular kernels."""
    pass


@_numba.jit(nopython=True, parallel=False, error_model="numpy", fastmath=True, boundscheck=False)
def l2_identity_kernel(
    grid_data,
    nshape_test,
    nshape_trial,
    element_index,
    elements,
    quad_points,
    quad_weights,
    test_normal_multipliers,
    trial_normal_multipliers,
    test_multipliers,
    trial_multipliers,
    test_shapeset,
    trial_shapeset,
    test_basis_evaluate,
    trial_basis_evaluate,
    result,
):
    """Evaluate kernel for L2 identity."""
    pass


@_numba.jit(nopython=True, parallel=False, error_model="numpy", fastmath=True, boundscheck=False)
def _vector_grad_product_kernel(
    grid_data,
    nshape_test,
    nshape_trial,
    element_index,
    elements,
    quad_points,
    quad_weights,
    test_normal_multipliers,
    trial_normal_multipliers,
    test_multipliers,
    trial_multipliers,
    test_shapeset,
    trial_shapeset_gradient,
    test_basis_evaluate,
    trial_basis_gradient,
    result,
):
    pass


@_numba.jit(nopython=True, parallel=False, error_model="numpy", fastmath=True, boundscheck=False)
def _curl_curl_product_kernel(
    grid_data,
    nshape_test,
    nshape_trial,
    element_index,
    elements,
    quad_points,
    quad_weights,
    test_normal_multipliers,
    trial_normal_multipliers,
    test_multipliers,
    trial_multipliers,
    test_shapeset_gradient,
    trial_shapeset_gradient,
    test_basis_curl,
    trial_basis_curl,
    result,
):
    """Evaluate kernel for L2 identity."""
    pass


@_numba.jit(nopython=True, parallel=False, error_model="numpy", fastmath=True, boundscheck=False)
def laplace_beltrami_kernel(
    grid_data,
    nshape_test,
    nshape_trial,
    element_index,
    elements,
    quad_points,
    quad_weights,
    test_normal_multipliers,
    trial_normal_multipliers,
    test_multipliers,
    trial_multipliers,
    test_shapeset_gradient,
    trial_shapeset_gradient,
    test_basis_gradient,
    trial_basis_gradient,
    result,
):
    """Evaluate kernel for Laplace-Beltrami."""
    pass


@_numba.jit(nopython=True, parallel=True, error_model="numpy", fastmath=True, boundscheck=False)
def default_sparse_kernel(
    grid_data,
    nshape_test,
    nshape_trial,
    elements,
    quad_points,
    quad_weights,
    test_normal_multipliers,
    trial_normal_multipliers,
    test_multipliers,
    trial_multipliers,
    test_shapeset,
    trial_shapeset,
    test_basis_evaluate,
    trial_basis_evaluate,
    kernel_evaluator,
    result,
):
    """Evaluate default sparse kernel."""
    pass


@_numba.jit(nopython=True, parallel=True, error_model="numpy", fastmath=True, boundscheck=False)
def default_scalar_regular_kernel(
    test_grid_data,
    trial_grid_data,
    nshape_test,
    nshape_trial,
    test_elements,
    trial_elements,
    test_multipliers,
    trial_multipliers,
    test_global_dofs,
    trial_global_dofs,
    test_normal_multipliers,
    trial_normal_multipliers,
    quad_points,
    quad_weights,
    kernel_evaluator,
    kernel_parameters,
    grids_identical,
    test_shapeset,
    trial_shapeset,
    result,
):
    """Evaulate default scalar kernel."""
    pass


@_numba.jit(nopython=True, parallel=True, error_model="numpy", fastmath=True, boundscheck=False)
def laplace_hypersingular_regular(
    test_grid_data,
    trial_grid_data,
    nshape_test,
    nshape_trial,
    test_elements,
    trial_elements,
    test_multipliers,
    trial_multipliers,
    test_global_dofs,
    trial_global_dofs,
    test_normal_multipliers,
    trial_normal_multipliers,
    quad_points,
    quad_weights,
    kernel_evaluator,
    kernel_parameters,
    grids_identical,
    test_shapeset,
    trial_shapeset,
    result,
):
    """Evaluate Laplace hypersingular kernel."""
    pass


@_numba.jit(nopython=True, parallel=True, error_model="numpy", fastmath=True, boundscheck=False)
def helmholtz_hypersingular_regular(
    test_grid_data,
    trial_grid_data,
    nshape_test,
    nshape_trial,
    test_elements,
    trial_elements,
    test_multipliers,
    trial_multipliers,
    test_global_dofs,
    trial_global_dofs,
    test_normal_multipliers,
    trial_normal_multipliers,
    quad_points,
    quad_weights,
    kernel_evaluator,
    kernel_parameters,
    grids_identical,
    test_shapeset,
    trial_shapeset,
    result,
):
    """Evaluate Helmholtz hypersingular kernel."""
    pass


@_numba.jit(nopython=True, parallel=True, error_model="numpy", fastmath=True, boundscheck=False)
def modified_helmholtz_hypersingular_regular(
    test_grid_data,
    trial_grid_data,
    nshape_test,
    nshape_trial,
    test_elements,
    trial_elements,
    test_multipliers,
    trial_multipliers,
    test_global_dofs,
    trial_global_dofs,
    test_normal_multipliers,
    trial_normal_multipliers,
    quad_points,
    quad_weights,
    kernel_evaluator,
    kernel_parameters,
    grids_identical,
    test_shapeset,
    trial_shapeset,
    result,
):
    """Evaluate Modified Helmholtz hypersingular kernel."""
    pass


@_numba.jit(nopython=True, parallel=True, error_model="numpy", fastmath=True, boundscheck=False)
def default_scalar_singular_kernel(
    grid_data,
    test_points,
    trial_points,
    quad_weights,
    test_elements,
    trial_elements,
    test_offsets,
    trial_offsets,
    weights_offsets,
    number_of_quad_points,
    test_normal_multipliers,
    trial_normal_multipliers,
    nshape_test,
    nshape_trial,
    test_shapeset,
    trial_shapeset,
    kernel_evaluator,
    kernel_parameters,
    result,
):
    """Evaluate singular kernel."""
    pass


@_numba.jit(nopython=True, parallel=True, error_model="numpy", fastmath=True, boundscheck=False)
def laplace_hypersingular_singular(
    grid_data,
    test_points,
    trial_points,
    quad_weights,
    test_elements,
    trial_elements,
    test_offsets,
    trial_offsets,
    weights_offsets,
    number_of_quad_points,
    test_normal_multipliers,
    trial_normal_multipliers,
    nshape_test,
    nshape_trial,
    test_shapeset,
    trial_shapeset,
    kernel_evaluator,
    kernel_parameters,
    result,
):
    """Evaluate Laplace hypersingular singular kernel."""
    pass


@_numba.jit(nopython=True, parallel=True, error_model="numpy", fastmath=True, boundscheck=False)
def helmholtz_hypersingular_singular(
    grid_data,
    test_points,
    trial_points,
    quad_weights,
    test_elements,
    trial_elements,
    test_offsets,
    trial_offsets,
    weights_offsets,
    number_of_quad_points,
    test_normal_multipliers,
    trial_normal_multipliers,
    nshape_test,
    nshape_trial,
    test_shapeset,
    trial_shapeset,
    kernel_evaluator,
    kernel_parameters,
    result,
):
    """Evaluate Helmholtz hypersingular singular kernel."""
    pass


@_numba.jit(nopython=True, parallel=True, error_model="numpy", fastmath=True, boundscheck=False)
def modified_helmholtz_hypersingular_singular(
    grid_data,
    test_points,
    trial_points,
    quad_weights,
    test_elements,
    trial_elements,
    test_offsets,
    trial_offsets,
    weights_offsets,
    number_of_quad_points,
    test_normal_multipliers,
    trial_normal_multipliers,
    nshape_test,
    nshape_trial,
    test_shapeset,
    trial_shapeset,
    kernel_evaluator,
    kernel_parameters,
    result,
):
    """Singular evaluator."""
    pass


@_numba.jit(nopython=True, parallel=True, error_model="numpy", fastmath=True, boundscheck=False)
def default_scalar_potential_kernel(
    dtype,
    result_type,
    kernel_dimension,
    points,
    x,
    grid_data,
    quad_points,
    quad_weights,
    number_of_shape_functions,
    shapeset_evaluate,
    kernel_function,
    kernel_parameters,
    normal_multipliers,
    support_elements,
):
    """Implement a scalar potential kernel."""
    pass


@_numba.jit(nopython=True, parallel=True, error_model="numpy", fastmath=True, boundscheck=False)
def maxwell_efield_regular_assembler(
    test_grid_data,
    trial_grid_data,
    nshape_test,
    nshape_trial,
    test_elements,
    trial_elements,
    test_multipliers,
    trial_multipliers,
    test_global_dofs,
    trial_global_dofs,
    test_normal_multipliers,
    trial_normal_multipliers,
    quad_points,
    quad_weights,
    kernel_evaluator,
    kernel_parameters,
    grids_identical,
    test_shapeset,
    trial_shapeset,
    result,
):
    """Evaluate Maxwell electric field kernel."""
    pass


@_numba.jit(nopython=True, parallel=True, error_model="numpy", fastmath=True, boundscheck=False)
def maxwell_efield_singular(
    grid_data,
    test_points,
    trial_points,
    quad_weights,
    test_elements,
    trial_elements,
    test_offsets,
    trial_offsets,
    weights_offsets,
    number_of_quad_points,
    test_normal_multipliers,
    trial_normal_multipliers,
    nshape_test,
    nshape_trial,
    test_shapeset,
    trial_shapeset,
    kernel_evaluator,
    kernel_parameters,
    result,
):
    """Singular evaluator."""
    pass


@_numba.jit(nopython=True, parallel=True, error_model="numpy", fastmath=True, boundscheck=False)
def maxwell_mfield_singular(
    grid_data,
    test_points,
    trial_points,
    quad_weights,
    test_elements,
    trial_elements,
    test_offsets,
    trial_offsets,
    weights_offsets,
    number_of_quad_points,
    test_normal_multipliers,
    trial_normal_multipliers,
    nshape_test,
    nshape_trial,
    test_shapeset,
    trial_shapeset,
    kernel_evaluator,
    kernel_parameters,
    result,
):
    """Singular evaluator."""
    pass


@_numba.jit(nopython=True, parallel=True, error_model="numpy", fastmath=True, boundscheck=False)
def maxwell_mfield_regular_assembler(
    test_grid_data,
    trial_grid_data,
    nshape_test,
    nshape_trial,
    test_elements,
    trial_elements,
    test_multipliers,
    trial_multipliers,
    test_global_dofs,
    trial_global_dofs,
    test_normal_multipliers,
    trial_normal_multipliers,
    quad_points,
    quad_weights,
    kernel_evaluator,
    kernel_parameters,
    grids_identical,
    test_shapeset,
    trial_shapeset,
    result,
):
    """Evaluate Maxwell magnetic field kernel."""
    pass


@_numba.jit(nopython=True, parallel=True, error_model="numpy", fastmath=True, boundscheck=False)
def maxwell_efield_potential(
    dtype,
    result_type,
    kernel_dimension,
    points,
    x,
    grid_data,
    quad_points,
    quad_weights,
    number_of_shape_functions,
    shapeset_evaluate,
    kernel_function,
    kernel_parameters,
    normal_multipliers,
    support_elements,
):
    """Implement the Maxwell electric field potential."""
    pass


@_numba.jit(nopython=True, parallel=True, error_model="numpy", fastmath=True, boundscheck=False)
def maxwell_mfield_potential(
    dtype,
    result_type,
    kernel_dimension,
    points,
    x,
    grid_data,
    quad_points,
    quad_weights,
    number_of_shape_functions,
    shapeset_evaluate,
    kernel_function,
    kernel_parameters,
    normal_multipliers,
    support_elements,
):
    """Implement the Maxwell magnetic field potential."""
    pass


@_numba.jit(nopython=True, parallel=True, error_model="numpy", fastmath=True, boundscheck=False)
def maxwell_efield_far_field(
    dtype,
    result_type,
    kernel_dimension,
    points,
    x,
    grid_data,
    quad_points,
    quad_weights,
    number_of_shape_functions,
    shapeset_evaluate,
    kernel_function,
    kernel_parameters,
    normal_multipliers,
    support_elements,
):
    """Implement the Maxwell electric far-field potential."""
    pass


@_numba.jit(nopython=True, parallel=True, error_model="numpy", fastmath=True, boundscheck=False)
def maxwell_mfield_far_field(
    dtype,
    result_type,
    kernel_dimension,
    points,
    x,
    grid_data,
    quad_points,
    quad_weights,
    number_of_shape_functions,
    shapeset_evaluate,
    kernel_function,
    kernel_parameters,
    normal_multipliers,
    support_elements,
):
    """Implement the Maxwell magnetic far-field potential."""
    pass
