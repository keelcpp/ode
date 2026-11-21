#pragma once

#include "keel/array.h"
#include "keel/core.h"
#include "keel/function_ref.h"
#include "keel/math.h"
#include "keel/memory.h"
#include "keel/ref.h"

namespace keel::ode {

/// RHS callback signature: evaluate dy/dt = f(t, y).
/// `y` and `dydt` both have length `y0.size()`.
/// Return `true` on success, or `false` to abort integration with `Status::RhsError`.
using RhsFn = FunctionRef<bool(f64 t, ArrayRef<f64> y, MutArrayRef<f64> dydt)>;

/// Outcome of an ODE integration call.
enum class Status : u8 {
    Ok = 0,
    InvalidTspan,      ///< tspan has fewer than 2 elements
    DegenerateTspan,   ///< tspan.front() == tspan.back()
    NonMonotonicTspan, ///< tspan is not strictly monotonic
    EmptyState,        ///< y0 is empty
    InvalidAbsTol,     ///< abs_tol is neither empty, length 1, nor length y0.size()
    InvalidRhs,        ///< rhs callback is empty
    RhsError,          ///< rhs callback returned false
    TooManyFailures,   ///< exceeded max_consecutive_failures step rejections
    StepUnderflow,     ///< adaptive step size underflowed relative to |t|
    TooManySteps,      ///< exceeded max_steps integration iterations
};

/// Solver configuration for `ode45` and `ode23`.
struct Options {
    f64 rel_tol = 1e-3;
    /// Absolute tolerance: empty uses default scalar 1e-6; length 1 is scalar;
    /// length `y0.size()` applies per-component tolerances.
    ArrayRef<f64> abs_tol{};
    f64 max_step = Limits<f64>::infinity();
    /// Initial step size (> 0 to override automatic Hairer-Norsett-Wanner selection).
    f64 initial_step = 0.0;
    /// Output refinement factor for 2-point tspan: 0 uses solver default
    /// (4 for `ode45`, 1 for `ode23`). Ignored when `tspan.size() > 2`.
    i32 refine = 0;
    i32 max_steps = 100000;
    i32 max_consecutive_failures = 10;
};

/// Result of an ODE integration.
struct Solution {
    Status status = Status::Ok;
    Array<f64> t;          ///< Time points, length m.
    Array<f64> y_colmajor; ///< States in column-major layout (m x d): entry (step, comp) at comp * m + step.
    usize dim = 0;         ///< State dimension d.
    usize num_steps = 0;
    usize num_failed_steps = 0;
    usize num_fevals = 0;

    [[nodiscard]] bool ok() const noexcept { return status == Status::Ok; }
    [[nodiscard]] usize num_points() const noexcept { return t.size(); }
    [[nodiscard]] f64 at(usize step, usize comp) const noexcept { return y_colmajor[comp * t.size() + step]; }
};

/// Explicit Dormand-Prince 5(4) adaptive Runge-Kutta integrator with FSAL
/// and Shampine's free 4th-order dense output.
[[nodiscard]] Solution ode45(RhsFn rhs, ArrayRef<f64> tspan, ArrayRef<f64> y0, const Options& opts = {},
                             Allocator* alloc = nullptr);

/// Explicit Bogacki-Shampine 3(2) adaptive Runge-Kutta integrator with FSAL
/// and cubic Hermite dense output.
[[nodiscard]] Solution ode23(RhsFn rhs, ArrayRef<f64> tspan, ArrayRef<f64> y0, const Options& opts = {},
                             Allocator* alloc = nullptr);

} // namespace keel::ode
