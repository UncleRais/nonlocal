#pragma once

#include "convection_condition_1d.hpp"
#include "heat_equation_solution_1d.hpp"
#include "init_problem_settings.hpp"
#include "radiation_condition_1d.hpp"
#include "thermal_conductivity_assembler.hpp"

#include <mesh/mesh_1d/mesh_1d_utils.hpp>
#include <solvers/solver_1d/base/assemble_matrix_portrait.hpp>
#include <solvers/solver_1d/base/boundary_condition_first_kind_1d.hpp>
#include <solvers/solver_1d/base/linear_solver_1d.hpp>
#include <solvers/solver_1d/base/right_part_1d.hpp>

#include <functional>
#include <optional>

namespace nonlocal::solver_1d::thermal {

template<class T>
struct stationary_equation_parameters_1d final {
    std::function<T(const T)> right_part = nullptr;
    std::function<T(const T)> initial_distribution = nullptr;
    T tolerance = std::is_same_v<T, float> ? 1e-6 : 1e-15;
    size_t max_iterations = 100;
    T energy = T{ 0 };
};

template<class T>
Eigen::Matrix<T, Eigen::Dynamic, 1> init_right_part(const std::shared_ptr<mesh::mesh_1d<T>>& mesh,
                                                    const thermal_boundaries_conditions_1d<T>& boundaries_conditions,
                                                    const stationary_equation_parameters_1d<T>& additional_parameters,
                                                    const bool is_neumann = false) {
    return assemble_right_part_1d(*mesh, boundaries_conditions, additional_parameters.right_part, is_neumann,
                                  additional_parameters.energy);
}

template<class T, class I>
heat_equation_solution_1d<T> stationary_heat_equation_solver_1d(
    const std::shared_ptr<mesh::mesh_1d<T>>& mesh, const parameters_1d<T>& parameters,
    const thermal_boundaries_conditions_1d<T>& boundaries,
    const stationary_equation_parameters_1d<T>& additional_parameters) {
    const auto settings = init_problem_settings(parameters, boundaries, true);
    log_problem_settings(settings);
    using vector = Eigen::Matrix<T, Eigen::Dynamic, 1>;
    const vector initial_right_part = init_right_part(mesh, boundaries, additional_parameters, settings.is_neumann);
    vector temperature = vector::Zero(initial_right_part.size());
    if (settings.is_nonlinear() && additional_parameters.initial_distribution)
        for (const size_t node : mesh->nodes())
            temperature[node] = additional_parameters.initial_distribution(mesh->node_coord(node));

    finite_element_matrix_1d<T, I> conductivity;
    init_matrix_portrait(conductivity.inner, *mesh, settings);
    thermal_conductivity_assembler_1d<T, I> assembler{ conductivity, mesh };
    const linear_system_properties_1d properties{
        .is_symmetric = settings.is_symmetric(),
        .may_be_indefinite = settings.is_neumann || settings.is_nonlinear_boundary
    };

    size_t iteration = 0;
    T difference = T{ 0 };
    do {
        vector right_part = initial_right_part;
        if (settings.is_nonlinear())
            conductivity.set_zero();
        using nonlocal::mesh::utils::from_nodes_to_qnodes;
        assembler.calc_matrix(parameters, settings,
                              settings.is_solution_dependent ? std::optional{ from_nodes_to_qnodes(*mesh, temperature) }
                                                             : std::nullopt);
        conductivity.set_first_kind_diagonal(settings.is_first_kind);
        if (!settings.is_neumann) {
            convection_condition_1d(conductivity.inner, boundaries);
            boundary_condition_first_kind_1d(right_part, conductivity.bound, boundaries);
        }

        vector next;
        if (settings.is_nonlinear_boundary) {
            vector residual(right_part.size());
            if (properties.is_symmetric)
                residual = conductivity.inner.template selfadjointView<Eigen::Upper>() * temperature - right_part;
            else
                residual = conductivity.inner * temperature - right_part;
            radiation_condition_1d<true>(conductivity.inner, residual, boundaries, temperature);
            next = temperature - solve_linear_system_1d(conductivity.inner, residual, properties);
        } else
            next = solve_linear_system_1d(conductivity.inner, right_part, properties);

        ++iteration;
        const T norm = next.norm();
        difference = (next - temperature).norm() / (norm == T{ 0 } ? T{ 1 } : norm);
        temperature.swap(next);
    } while (settings.is_nonlinear() && iteration < additional_parameters.max_iterations &&
             difference > additional_parameters.tolerance);
    return heat_equation_solution_1d<T>{ mesh, parameters, temperature };
}

} // namespace nonlocal::solver_1d::thermal
