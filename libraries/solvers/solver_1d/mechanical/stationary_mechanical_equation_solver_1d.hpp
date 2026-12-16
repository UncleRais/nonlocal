#pragma once

#include "init_problem_settings.hpp"
#include "mechanical_equation_solution_1d.hpp"
#include "spring_condition_1d.hpp"
#include "stiffness_matrix_assembler.hpp"

#include <solvers/solver_1d/base/assemble_matrix_portrait.hpp>
#include <solvers/solver_1d/base/boundary_condition_first_kind_1d.hpp>
#include <solvers/solver_1d/base/linear_solver_1d.hpp>
#include <solvers/solver_1d/base/right_part_1d.hpp>

#include <functional>

namespace nonlocal::solver_1d::mechanical {

template<std::floating_point T>
struct stationary_equation_parameters_1d final {
    std::function<T(const T)> right_part = nullptr;
    std::function<T(const T)> initial_distribution = nullptr;
    T tolerance = std::is_same_v<T, float> ? 1e-6 : 1e-15;
    size_t max_iterations = 100;
    T integral_value = T{ 0 }; // Pure Neumann problem: integral(u(x) dx) = integral_value.
};

template<std::floating_point T>
Eigen::Matrix<T, Eigen::Dynamic, 1> init_right_part(const std::shared_ptr<mesh::mesh_1d<T>>& mesh,
                                                    const mechanical_boundaries_conditions_1d<T>& boundaries_conditions,
                                                    const stationary_equation_parameters_1d<T>& additional_parameters,
                                                    const bool is_neumann = false) {
    return assemble_right_part_1d(*mesh, boundaries_conditions, additional_parameters.right_part, is_neumann,
                                  additional_parameters.integral_value);
}

template<std::floating_point T, std::integral I>
mechanical_equation_solution_1d<T> stationary_mechanical_equation_solver_1d(
    const std::shared_ptr<mesh::mesh_1d<T>>& mesh, const parameters_1d<T>& parameters,
    const mechanical_boundaries_conditions_1d<T>& boundaries,
    const stationary_equation_parameters_1d<T>& additional_parameters) {
    const auto settings = init_problem_settings(parameters, boundaries, true);
    log_problem_settings(settings);
    auto right_part = init_right_part(mesh, boundaries, additional_parameters, settings.is_neumann);

    finite_element_matrix_1d<T, I> stiffness;
    init_matrix_portrait(stiffness.inner, *mesh, settings);
    stiffness_assembler_1d<T, I> assembler{ stiffness, mesh };
    assembler.calc_matrix(parameters, settings);
    stiffness.set_first_kind_diagonal(settings.is_first_kind);
    if (!settings.is_neumann) {
        spring_condition_1d(stiffness.inner, boundaries);
        boundary_condition_first_kind_1d(right_part, stiffness.bound, boundaries);
    }

    const auto displacement = solve_linear_system_1d(stiffness.inner, right_part,
        { .is_symmetric = settings.is_symmetric(), .may_be_indefinite = settings.is_neumann });
    return mechanical_equation_solution_1d<T>{ mesh, parameters, displacement };
}

} // namespace nonlocal::solver_1d::mechanical
