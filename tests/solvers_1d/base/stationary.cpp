#include <solvers/solver_1d/base/assemble_matrix_portrait.hpp>
#include <solvers/solver_1d/base/linear_solver_1d.hpp>
#include <solvers/solver_1d/base/right_part_1d.hpp>
#include <solvers/solver_1d/base/stiffness_assembler_base_1d.hpp>
#include <solvers/solver_1d/thermal/thermal_boundary_conditions_1d.hpp>
#include <tests/solvers_1d/utils/solution_checks.hpp>

#include <boost/ut.hpp>

namespace {

using T = double;
using I = int64_t;
using namespace nonlocal;
using namespace nonlocal::solver_1d;
using namespace nonlocal::unit_tests;
using namespace boost::ut;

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
        stiffness_assembler_base_1d<T, I>{ matrix, mesh }.calc_matrix(parameters, settings, std::identity{});
        const auto solution = solve_linear_system_1d(matrix.inner, right_part, { .may_be_indefinite = true });
        static constexpr auto Expected = std::array{ T{ 13 } / T{ 12 }, T{ 19 } / T{ 12 }, T{ 13 } / T{ 12 }, T{ 0 } };
        check_values(solution, Expected);
    };
};

} // namespace
