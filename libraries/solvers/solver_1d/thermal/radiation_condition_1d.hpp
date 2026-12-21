#pragma once

#include "thermal_boundary_conditions_1d.hpp"

#include <Eigen/Sparse>

#include <array>
#include <ranges>

namespace nonlocal::solver_1d::thermal {

template<bool Is_Stationary, class T, class I>
void radiation_condition_1d(Eigen::SparseMatrix<T, Eigen::RowMajor, I>& matrix, Eigen::Matrix<T, Eigen::Dynamic, 1>& right_part,
                            const thermal_boundaries_conditions_1d<T>& boundaries_conditions,
                            const Eigen::Matrix<T, Eigen::Dynamic, 1>& temperature_prev, const T time_step = T{ 1 }) {
    using metamath::constants::Stefan_Boltzmann_Constant;
    using metamath::functions::power;
    const std::array<size_t, 2> indices = { 0, size_t(matrix.rows() - 1) };
    for (const size_t b : std::ranges::iota_view{ 0zu, 2zu }) {
        if (const auto* const condition = dynamic_cast<const radiation_1d<T>*>(boundaries_conditions[b].get())) {
            const size_t index = indices[b];
            const T previous = temperature_prev[index];
            const T factor = time_step * condition->emissivity() * Stefan_Boltzmann_Constant<T> * power<3>(previous);
            if constexpr (Is_Stationary) {
                // In a stationary Newton step, right_part is the residual.
                matrix.coeffRef(index, index) -= T{ 4 } * factor;
                right_part[index] -= factor * previous;
            } else {
                matrix.coeffRef(index, index) += T{ 4 } * factor;
                right_part[index] += T{ 3 } * factor * previous;
            }
        }
    }
}

} // namespace nonlocal::solver_1d::thermal
