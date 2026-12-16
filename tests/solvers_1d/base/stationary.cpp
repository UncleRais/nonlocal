#include <solvers/solver_1d/base/assemble_matrix_portrait.hpp>
#include <solvers/solver_1d/base/boundary_condition_nonlinear_1d.hpp>
#include <solvers/solver_1d/base/linear_solver_1d.hpp>
#include <solvers/solver_1d/base/right_part_1d.hpp>
#include <solvers/solver_1d/base/spatial_assembler_1d.hpp>
#include <solvers/solver_1d/thermal/thermal_boundary_conditions_1d.hpp>
#include <tests/solvers_1d/utils/solution_checks.hpp>

#include <boost/ut.hpp>

namespace {

using T = double;
using I = int64_t;
using vector = Eigen::Matrix<T, Eigen::Dynamic, 1>;
using sparse_matrix = Eigen::SparseMatrix<T, Eigen::RowMajor, I>;
using namespace nonlocal;
using namespace nonlocal::solver_1d;
using namespace nonlocal::unit_tests;
using namespace boost::ut;

static constexpr T Epsilon = T{ 1e-12 };

const suite<"stationary_system_1d"> _ = [] {
    "neumann_with_volume_load"_test = [] {
        const auto mesh = make_small_mesh<T>();
        const std::array parameters{ std::pair{ model_parameters<1, T>{}, coefficient_t<T, 1>{ T{ 2 } } } };
        const thermal::thermal_boundaries_conditions_1d<T> boundaries{
            std::make_unique<thermal::flux_1d<T>>(T{ -2 }), std::make_unique<thermal::flux_1d<T>>(T{ -2 })
        };
        const std::function<T(const T)> source = [](const T) { return T{ 2 }; };
        // Volume load 4 balances boundary loads -2 - 2; integral(1 + x - x^2/2) = 8/3.
        // Its piecewise-linear interpolant has integral 5/2, so the discrete constraint shifts all nodes by 1/12.
        const problem_settings settings{ .theories = { theory_t::LOCAL }, .is_neumann = true };
        const auto right_part = assemble_right_part_1d(*mesh, boundaries, source, settings.is_neumann, T{ 8 } / T{ 3 });
        finite_element_matrix_1d<T, I> matrix;
        init_matrix_portrait(matrix.inner, *mesh, settings);
        spatial_assembler_1d<T, I>{ matrix, mesh }.calc_matrix(parameters, settings, std::identity{});
        const auto solution = solve_linear_system_1d(matrix.inner, right_part, { .may_be_indefinite = true });
        static constexpr auto Expected = std::array{ T{ 13 } / T{ 12 }, T{ 19 } / T{ 12 }, T{ 13 } / T{ 12 }, T{ 0 } };
        check_values(solution, Expected);
    };

    "cubic_boundary_newton_step"_test = [] {
        // After eliminating the interior node, v = u(2) satisfies v = 2 - v^3.
        // At v = 2 the linear part of the residual is zero.
        sparse_matrix matrix{ 1, 1 };
        matrix.insert(0, 0) = T{ 1 };
        vector residual = vector::Zero(1);
        const T v = T{ 2 };
        boundary_condition_nonlinear_1d<true>(matrix, residual, 0, v, -v * v * v, -T{ 3 } * v * v);
        const auto correction = solve_linear_system_1d(matrix, residual, {});
        expect(approx(v - correction[0], T{ 18 } / T{ 13 }, Epsilon));
    };

    "symmetric_indefinite_boundary_jacobian"_test = [] {
        // 2*u'(2) = -1 + 2*u(2). The free-node Jacobian is [4 -2; -2 0].
        sparse_matrix matrix{ 2, 2 };
        matrix.insert(0, 0) = T{ 4 };
        matrix.insert(0, 1) = T{ -2 };
        matrix.insert(1, 1) = T{ 2 };
        vector residual(2);
        residual << 0., 1.;
        boundary_condition_nonlinear_1d<true>(matrix, residual, 1, T{ 0 }, T{ 0 }, T{ 2 });
        const auto correction = solve_linear_system_1d(matrix, residual, { .may_be_indefinite = true });
        check_values(-correction, std::array{ T{ 0.5 }, T{ 1 } });
    };
};

} // namespace
