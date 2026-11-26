#include "keel/ode.h"

namespace keel::ode {

namespace {

// ============================================================================
// Common helpers: validation, tolerance lookup, initial step, output assembly
// ============================================================================

[[nodiscard]] f64 atol_at(ArrayRef<f64> abs_tol, usize i) noexcept {
    if (abs_tol.empty()) return 1e-6;
    return (abs_tol.size() == 1) ? abs_tol[0] : abs_tol[i];
}

[[nodiscard]] Status validate_inputs(RhsFn rhs, ArrayRef<f64> tspan, ArrayRef<f64> y0, const Options& opts,
                                     f64& out_dir) noexcept {
    if (rhs.empty()) return Status::InvalidRhs;
    const usize nspan = tspan.size();
    if (nspan < 2) return Status::InvalidTspan;
    for (usize i = 0; i < nspan; ++i) {
        if (!is_finite(tspan[i])) return Status::InvalidTspan;
    }
    const f64 t0 = tspan[0];
    const f64 tf = tspan[nspan - 1];
    if (t0 == tf) return Status::DegenerateTspan;
    const f64 dir = (tf > t0) ? 1.0 : -1.0;
    for (usize i = 1; i < nspan; ++i) {
        if ((tspan[i] - tspan[i - 1]) * dir <= 0.0) return Status::NonMonotonicTspan;
    }
    const usize d = y0.size();
    if (d == 0) return Status::EmptyState;
    for (usize i = 0; i < d; ++i) {
        if (!is_finite(y0[i])) return Status::EmptyState;
    }
    if (!is_finite(opts.rel_tol) || !(opts.rel_tol > 0.0)) return Status::InvalidAbsTol;
    if (is_nan(opts.max_step) || !(opts.max_step > 0.0)) return Status::InvalidAbsTol;
    if (!is_finite(opts.initial_step) || opts.initial_step < 0.0) return Status::InvalidAbsTol;
    if (!opts.abs_tol.empty() && opts.abs_tol.size() != 1 && opts.abs_tol.size() != d) {
        return Status::InvalidAbsTol;
    }
    for (usize i = 0; i < opts.abs_tol.size(); ++i) {
        if (!is_finite(opts.abs_tol[i]) || !(opts.abs_tol[i] > 0.0)) return Status::InvalidAbsTol;
    }
    out_dir = dir;
    return Status::Ok;
}

void append_row(Array<f64>& rows_buf, ArrayRef<f64> row) {
    const usize old_n = rows_buf.size();
    const usize d = row.size();
    rows_buf.resize(old_n + d);
    for (usize i = 0; i < d; ++i) {
        rows_buf[old_n + i] = row[i];
    }
}

void finalize_colmajor(const Array<f64>& rows_buf, usize m, usize d, Array<f64>& out_colmajor) {
    out_colmajor.resize(m * d);
    for (usize i = 0; i < m; ++i) {
        const usize row_off = i * d;
        for (usize j = 0; j < d; ++j) {
            out_colmajor[j * m + i] = rows_buf[row_off + j];
        }
    }
}

// Hairer-Norsett-Wanner Vol I, Eq. (4.14) automatic initial step size.
// `order_exp` is 1/5 for DOPRI5 (ode45) and 1/3 for BS23 (ode23).
[[nodiscard]] bool compute_initial_step(RhsFn rhs, f64 t0, f64 tf, f64 dir, ArrayRef<f64> y, ArrayRef<f64> k1,
                                        const Options& opts, f64 order_exp, Array<f64>& y1, Array<f64>& k2_trial,
                                        usize& num_fevals, f64& out_h) {
    f64 h = opts.initial_step;
    if (h > 0.0) {
        out_h = h;
        return true;
    }

    const usize d = y.size();
    const f64 df = as<f64>(d);
    const f64 span_len = abs(tf - t0);

    f64 d0 = 0.0;
    f64 d1 = 0.0;
    for (usize i = 0; i < d; ++i) {
        const f64 sc = atol_at(opts.abs_tol, i) + opts.rel_tol * abs(y[i]);
        const f64 r0 = y[i] / sc;
        const f64 r1 = k1[i] / sc;
        d0 += r0 * r0;
        d1 += r1 * r1;
    }
    d0 = sqrt(d0 / df);
    d1 = sqrt(d1 / df);
    f64 h0 = (!is_finite(d0) || !is_finite(d1) || d0 < 1e-5 || d1 < 1e-5) ? 1e-6 : (0.01 * d0 / d1);
    h0 = min(h0, span_len);
    if (!(h0 > 0.0) || !is_finite(h0)) h0 = max(1e-6, span_len * 1e-3);

    for (usize i = 0; i < d; ++i) {
        y1[i] = y[i] + dir * h0 * k1[i];
    }
    ++num_fevals;
    if (!rhs(t0 + dir * h0, ArrayRef<f64>(y1.data(), d), MutArrayRef<f64>(k2_trial.data(), d))) {
        return false;
    }

    f64 d2 = 0.0;
    for (usize i = 0; i < d; ++i) {
        const f64 sc = atol_at(opts.abs_tol, i) + opts.rel_tol * abs(y[i]);
        const f64 diff = (k2_trial[i] - k1[i]) / sc;
        d2 += diff * diff;
    }
    d2 = sqrt(d2 / df) / h0;

    const f64 max_d12 = max(d1, d2);
    const f64 h1 = (!is_finite(max_d12) || max_d12 < 1e-15) ? max(1e-6, h0 * 1e-3) : pow(0.01 / max_d12, order_exp);

    h = min(min(100.0 * h0, h1), min(opts.max_step, span_len));
    if (!(h > 0.0) || !is_finite(h)) {
        h = min(span_len, max(1e-6, span_len * 1e-3));
    }
    out_h = h;
    return true;
}

// ============================================================================
// Dormand-Prince 5(4) tableau & Shampine's free 4th-order dense output
// ============================================================================

namespace dp5 {

constexpr f64 kC2 = 1.0 / 5.0;
constexpr f64 kC3 = 3.0 / 10.0;
constexpr f64 kC4 = 4.0 / 5.0;
constexpr f64 kC5 = 8.0 / 9.0;

constexpr f64 kA21 = 1.0 / 5.0;
constexpr f64 kA31 = 3.0 / 40.0;
constexpr f64 kA32 = 9.0 / 40.0;
constexpr f64 kA41 = 44.0 / 45.0;
constexpr f64 kA42 = -56.0 / 15.0;
constexpr f64 kA43 = 32.0 / 9.0;
constexpr f64 kA51 = 19372.0 / 6561.0;
constexpr f64 kA52 = -25360.0 / 2187.0;
constexpr f64 kA53 = 64448.0 / 6561.0;
constexpr f64 kA54 = -212.0 / 729.0;
constexpr f64 kA61 = 9017.0 / 3168.0;
constexpr f64 kA62 = -355.0 / 33.0;
constexpr f64 kA63 = 46732.0 / 5247.0;
constexpr f64 kA64 = 49.0 / 176.0;
constexpr f64 kA65 = -5103.0 / 18656.0;

constexpr f64 kB1 = 35.0 / 384.0;
constexpr f64 kB3 = 500.0 / 1113.0;
constexpr f64 kB4 = 125.0 / 192.0;
constexpr f64 kB5 = -2187.0 / 6784.0;
constexpr f64 kB6 = 11.0 / 84.0;

constexpr f64 kE1 = 71.0 / 57600.0;
constexpr f64 kE3 = -71.0 / 16695.0;
constexpr f64 kE4 = 71.0 / 1920.0;
constexpr f64 kE5 = -17253.0 / 339200.0;
constexpr f64 kE6 = 22.0 / 525.0;
constexpr f64 kE7 = -1.0 / 40.0;

struct DenseCoeffs {
    f64 b1;
    f64 b3;
    f64 b4;
    f64 b5;
    f64 b6;
    f64 b7;
};

[[nodiscard]] DenseCoeffs dense_coeffs(f64 theta) noexcept {
    const f64 t2 = theta * theta;
    const f64 t3 = t2 * theta;
    const f64 t4 = t3 * theta;
    DenseCoeffs c{};
    c.b1 = theta + (-183.0 / 64.0) * t2 + (37.0 / 12.0) * t3 + (-145.0 / 128.0) * t4;
    c.b3 = (1500.0 / 371.0) * t2 + (-1000.0 / 159.0) * t3 + (1000.0 / 371.0) * t4;
    c.b4 = (-125.0 / 32.0) * t2 + (125.0 / 12.0) * t3 + (-375.0 / 64.0) * t4;
    c.b5 = (9477.0 / 3392.0) * t2 + (-729.0 / 106.0) * t3 + (25515.0 / 6784.0) * t4;
    c.b6 = (-11.0 / 7.0) * t2 + (11.0 / 3.0) * t3 + (-55.0 / 28.0) * t4;
    c.b7 = (3.0 / 2.0) * t2 + (-4.0) * t3 + (5.0 / 2.0) * t4;
    return c;
}

void dense_eval(f64 theta, f64 dir, f64 h, ArrayRef<f64> y_n, ArrayRef<f64> k1, ArrayRef<f64> k3, ArrayRef<f64> k4,
                ArrayRef<f64> k5, ArrayRef<f64> k6, ArrayRef<f64> k7, MutArrayRef<f64> out) noexcept {
    const DenseCoeffs c = dense_coeffs(theta);
    const usize d = y_n.size();
    const f64 dh = dir * h;
    for (usize i = 0; i < d; ++i) {
        out[i] = y_n[i] + dh * (c.b1 * k1[i] + c.b3 * k3[i] + c.b4 * k4[i] + c.b5 * k5[i] + c.b6 * k6[i] + c.b7 * k7[i]);
    }
}

} // namespace dp5

// ============================================================================
// Bogacki-Shampine 3(2) tableau & cubic Hermite dense output
// ============================================================================

namespace bs23 {

constexpr f64 kC2 = 1.0 / 2.0;
constexpr f64 kC3 = 3.0 / 4.0;

constexpr f64 kA21 = 1.0 / 2.0;
constexpr f64 kA31 = 0.0;
constexpr f64 kA32 = 3.0 / 4.0;

constexpr f64 kB1 = 2.0 / 9.0;
constexpr f64 kB2 = 1.0 / 3.0;
constexpr f64 kB3 = 4.0 / 9.0;

constexpr f64 kE1 = 2.0 / 9.0 - 7.0 / 24.0; // -5/72
constexpr f64 kE2 = 1.0 / 3.0 - 1.0 / 4.0;  //  1/12
constexpr f64 kE3 = 4.0 / 9.0 - 1.0 / 3.0;  //  1/9
constexpr f64 kE4 = 0.0 - 1.0 / 8.0;        // -1/8

void hermite_interp(f64 theta, f64 dir, f64 h, ArrayRef<f64> y_n, ArrayRef<f64> y_new, ArrayRef<f64> k1,
                    ArrayRef<f64> k4, MutArrayRef<f64> out) noexcept {
    const f64 one_m_t = 1.0 - theta;
    const f64 t_tm1 = theta * (theta - 1.0);
    const f64 one_m_2t = 1.0 - 2.0 * theta;
    const f64 tm1 = theta - 1.0;
    const f64 dh = dir * h;
    const usize d = y_n.size();
    for (usize i = 0; i < d; ++i) {
        const f64 dyi = y_new[i] - y_n[i];
        out[i] = one_m_t * y_n[i] + theta * y_new[i] + t_tm1 * (one_m_2t * dyi + tm1 * dh * k1[i] + theta * dh * k4[i]);
    }
}

} // namespace bs23

} // namespace

// ============================================================================
// ode45 (Dormand-Prince 5(4))
// ============================================================================

Solution ode45(RhsFn rhs, ArrayRef<f64> tspan, ArrayRef<f64> y0, const Options& opts, Allocator* alloc) {
    Solution sol{Status::Ok, Array<f64>(alloc), Array<f64>(alloc), y0.size(), 0, 0, 0};

    f64 dir = 1.0;
    const Status st = validate_inputs(rhs, tspan, y0, opts, dir);
    if (st != Status::Ok) {
        sol.status = st;
        return sol;
    }

    const usize nspan = tspan.size();
    const f64 t0 = tspan[0];
    const f64 tf = tspan[nspan - 1];
    const usize d = y0.size();
    const f64 df = as<f64>(d);

    Array<f64> y(alloc);
    y.resize(d);
    for (usize i = 0; i < d; ++i) y[i] = y0[i];

    Array<f64> k1(alloc), k2(alloc), k3(alloc), k4(alloc), k5(alloc), k6(alloc), k7(alloc);
    Array<f64> ytmp(alloc), y_new(alloc), yint(alloc);
    k1.resize(d);
    k2.resize(d);
    k3.resize(d);
    k4.resize(d);
    k5.resize(d);
    k6.resize(d);
    k7.resize(d);
    ytmp.resize(d);
    y_new.resize(d);
    yint.resize(d);

    ++sol.num_fevals;
    if (!rhs(t0, ArrayRef<f64>(y.data(), d), MutArrayRef<f64>(k1.data(), d))) {
        sol.status = Status::RhsError;
        return sol;
    }

    f64 h = 0.0;
    if (!compute_initial_step(rhs, t0, tf, dir, ArrayRef<f64>(y.data(), d), ArrayRef<f64>(k1.data(), d), opts,
                              1.0 / 5.0, ytmp, k2, sol.num_fevals, h)) {
        sol.status = Status::RhsError;
        return sol;
    }

    Array<f64> y_rows(alloc);
    sol.t.reserve(64);
    y_rows.reserve(64 * d);
    sol.t.push_back(t0);
    append_row(y_rows, ArrayRef<f64>(y.data(), d));

    const bool emit_at_tspan = (nspan > 2);
    const i32 req_refine = (opts.refine > 0) ? opts.refine : 4;
    const i32 refine = emit_at_tspan ? 1 : max(as<i32>(1), req_refine);
    usize next_span_idx = 1;

    f64 t = t0;
    const i32 max_steps = (opts.max_steps > 0) ? opts.max_steps : 100000;
    const i32 max_fail = (opts.max_consecutive_failures > 0) ? opts.max_consecutive_failures : 10;
    i32 step_count = 0;
    i32 failed_in_a_row = 0;

    while ((dir > 0.0 ? (t < tf) : (t > tf)) && step_count < max_steps) {
        ++step_count;
        const f64 dist_to_end = (tf - t) * dir;
        f64 trial_h = min(h, dist_to_end);
        trial_h = min(trial_h, opts.max_step);
        const bool hitting_end = (trial_h == dist_to_end);
        const f64 dh = hitting_end ? (tf - t) : (dir * trial_h);

        // k2
        for (usize i = 0; i < d; ++i) {
            ytmp[i] = y[i] + dh * (dp5::kA21 * k1[i]);
        }
        ++sol.num_fevals;
        if (!rhs(t + dp5::kC2 * dh, ArrayRef<f64>(ytmp.data(), d), MutArrayRef<f64>(k2.data(), d))) {
            sol.status = Status::RhsError;
            return sol;
        }

        // k3
        for (usize i = 0; i < d; ++i) {
            ytmp[i] = y[i] + dh * (dp5::kA31 * k1[i] + dp5::kA32 * k2[i]);
        }
        ++sol.num_fevals;
        if (!rhs(t + dp5::kC3 * dh, ArrayRef<f64>(ytmp.data(), d), MutArrayRef<f64>(k3.data(), d))) {
            sol.status = Status::RhsError;
            return sol;
        }

        // k4
        for (usize i = 0; i < d; ++i) {
            ytmp[i] = y[i] + dh * (dp5::kA41 * k1[i] + dp5::kA42 * k2[i] + dp5::kA43 * k3[i]);
        }
        ++sol.num_fevals;
        if (!rhs(t + dp5::kC4 * dh, ArrayRef<f64>(ytmp.data(), d), MutArrayRef<f64>(k4.data(), d))) {
            sol.status = Status::RhsError;
            return sol;
        }

        // k5
        for (usize i = 0; i < d; ++i) {
            ytmp[i] = y[i] + dh * (dp5::kA51 * k1[i] + dp5::kA52 * k2[i] + dp5::kA53 * k3[i] + dp5::kA54 * k4[i]);
        }
        ++sol.num_fevals;
        if (!rhs(t + dp5::kC5 * dh, ArrayRef<f64>(ytmp.data(), d), MutArrayRef<f64>(k5.data(), d))) {
            sol.status = Status::RhsError;
            return sol;
        }

        // k6
        for (usize i = 0; i < d; ++i) {
            ytmp[i] = y[i] + dh * (dp5::kA61 * k1[i] + dp5::kA62 * k2[i] + dp5::kA63 * k3[i] + dp5::kA64 * k4[i] +
                                   dp5::kA65 * k5[i]);
        }
        ++sol.num_fevals;
        if (!rhs(t + dh, ArrayRef<f64>(ytmp.data(), d), MutArrayRef<f64>(k6.data(), d))) {
            sol.status = Status::RhsError;
            return sol;
        }

        // 5th-order solution
        for (usize i = 0; i < d; ++i) {
            y_new[i] = y[i] + dh * (dp5::kB1 * k1[i] + dp5::kB3 * k3[i] + dp5::kB4 * k4[i] + dp5::kB5 * k5[i] +
                                    dp5::kB6 * k6[i]);
        }

        // k7 (FSAL)
        ++sol.num_fevals;
        if (!rhs(t + dh, ArrayRef<f64>(y_new.data(), d), MutArrayRef<f64>(k7.data(), d))) {
            sol.status = Status::RhsError;
            return sol;
        }

        // Error estimate
        f64 err_norm = 0.0;
        for (usize i = 0; i < d; ++i) {
            const f64 sc = atol_at(opts.abs_tol, i) + opts.rel_tol * max(abs(y[i]), abs(y_new[i]));
            const f64 er = dh * (dp5::kE1 * k1[i] + dp5::kE3 * k3[i] + dp5::kE4 * k4[i] + dp5::kE5 * k5[i] +
                                 dp5::kE6 * k6[i] + dp5::kE7 * k7[i]);
            const f64 r = er / sc;
            err_norm += r * r;
        }
        err_norm = sqrt(err_norm / df);

        if (is_finite(err_norm) && err_norm <= 1.0) {
            ++sol.num_steps;
            const f64 t_old = t;
            const f64 t_new = hitting_end ? tf : (t + dh);

            if (emit_at_tspan) {
                while (next_span_idx < nspan) {
                    const f64 tt = tspan[next_span_idx];
                    const f64 theta = (tt - t_old) / dh;
                    if (!hitting_end && theta > 1.0 + 1e-12) break;
                    const f64 clamped = max(0.0, min(1.0, theta));
                    if (abs(clamped - 1.0) < 1e-15 || (hitting_end && next_span_idx + 1 == nspan)) {
                        sol.t.push_back(tt);
                        append_row(y_rows, ArrayRef<f64>(y_new.data(), d));
                    } else {
                        dp5::dense_eval(clamped, dir, trial_h, ArrayRef<f64>(y.data(), d), ArrayRef<f64>(k1.data(), d),
                                        ArrayRef<f64>(k3.data(), d), ArrayRef<f64>(k4.data(), d),
                                        ArrayRef<f64>(k5.data(), d), ArrayRef<f64>(k6.data(), d),
                                        ArrayRef<f64>(k7.data(), d), MutArrayRef<f64>(yint.data(), d));
                        sol.t.push_back(tt);
                        append_row(y_rows, ArrayRef<f64>(yint.data(), d));
                    }
                    ++next_span_idx;
                }
            } else if (refine > 1) {
                for (i32 r = 1; r < refine; ++r) {
                    const f64 theta = as<f64>(r) / as<f64>(refine);
                    dp5::dense_eval(theta, dir, trial_h, ArrayRef<f64>(y.data(), d), ArrayRef<f64>(k1.data(), d),
                                    ArrayRef<f64>(k3.data(), d), ArrayRef<f64>(k4.data(), d),
                                    ArrayRef<f64>(k5.data(), d), ArrayRef<f64>(k6.data(), d),
                                    ArrayRef<f64>(k7.data(), d), MutArrayRef<f64>(yint.data(), d));
                    sol.t.push_back(t_old + dh * theta);
                    append_row(y_rows, ArrayRef<f64>(yint.data(), d));
                }
                sol.t.push_back(t_new);
                append_row(y_rows, ArrayRef<f64>(y_new.data(), d));
            } else {
                sol.t.push_back(t_new);
                append_row(y_rows, ArrayRef<f64>(y_new.data(), d));
            }

            t = t_new;
            swap(y, y_new);
            swap(k1, k7); // FSAL
            failed_in_a_row = 0;

            f64 fac = (err_norm < 1e-300) ? 5.0 : (0.9 * pow(1.0 / err_norm, 1.0 / 5.0));
            fac = min(5.0, max(0.2, fac));
            h = min(trial_h * fac, opts.max_step);
        } else {
            ++sol.num_failed_steps;
            ++failed_in_a_row;
            f64 fac = is_finite(err_norm) ? (0.9 * pow(1.0 / err_norm, 1.0 / 5.0)) : 0.1;
            fac = max(0.1, min(0.5, fac));
            h = trial_h * fac;
            if (failed_in_a_row > max_fail) {
                sol.status = Status::TooManyFailures;
                return sol;
            }
            if ((t + dir * h) == t || h <= max(1e-300, abs(t) * 1e-15)) {
                sol.status = Status::StepUnderflow;
                return sol;
            }
        }
    }

    if (dir > 0.0 ? (t < tf) : (t > tf)) {
        sol.status = Status::TooManySteps;
        return sol;
    }

    finalize_colmajor(y_rows, sol.t.size(), d, sol.y_colmajor);
    return sol;
}

// ============================================================================
// ode23 (Bogacki-Shampine 3(2))
// ============================================================================

Solution ode23(RhsFn rhs, ArrayRef<f64> tspan, ArrayRef<f64> y0, const Options& opts, Allocator* alloc) {
    Solution sol{Status::Ok, Array<f64>(alloc), Array<f64>(alloc), y0.size(), 0, 0, 0};

    f64 dir = 1.0;
    const Status st = validate_inputs(rhs, tspan, y0, opts, dir);
    if (st != Status::Ok) {
        sol.status = st;
        return sol;
    }

    const usize nspan = tspan.size();
    const f64 t0 = tspan[0];
    const f64 tf = tspan[nspan - 1];
    const usize d = y0.size();
    const f64 df = as<f64>(d);

    Array<f64> y(alloc);
    y.resize(d);
    for (usize i = 0; i < d; ++i) y[i] = y0[i];

    Array<f64> k1(alloc), k2(alloc), k3(alloc), k4(alloc);
    Array<f64> ytmp(alloc), y_new(alloc), yint(alloc);
    k1.resize(d);
    k2.resize(d);
    k3.resize(d);
    k4.resize(d);
    ytmp.resize(d);
    y_new.resize(d);
    yint.resize(d);

    ++sol.num_fevals;
    if (!rhs(t0, ArrayRef<f64>(y.data(), d), MutArrayRef<f64>(k1.data(), d))) {
        sol.status = Status::RhsError;
        return sol;
    }

    f64 h = 0.0;
    if (!compute_initial_step(rhs, t0, tf, dir, ArrayRef<f64>(y.data(), d), ArrayRef<f64>(k1.data(), d), opts,
                              1.0 / 3.0, ytmp, k2, sol.num_fevals, h)) {
        sol.status = Status::RhsError;
        return sol;
    }

    Array<f64> y_rows(alloc);
    sol.t.reserve(64);
    y_rows.reserve(64 * d);
    sol.t.push_back(t0);
    append_row(y_rows, ArrayRef<f64>(y.data(), d));

    const bool emit_at_tspan = (nspan > 2);
    const i32 req_refine = (opts.refine > 0) ? opts.refine : 1;
    const i32 refine = emit_at_tspan ? 1 : max(as<i32>(1), req_refine);
    usize next_span_idx = 1;

    f64 t = t0;
    const i32 max_steps = (opts.max_steps > 0) ? opts.max_steps : 100000;
    const i32 max_fail = (opts.max_consecutive_failures > 0) ? opts.max_consecutive_failures : 10;
    i32 step_count = 0;
    i32 failed_in_a_row = 0;

    while ((dir > 0.0 ? (t < tf) : (t > tf)) && step_count < max_steps) {
        ++step_count;
        const f64 dist_to_end = (tf - t) * dir;
        f64 trial_h = min(h, dist_to_end);
        trial_h = min(trial_h, opts.max_step);
        const bool hitting_end = (trial_h == dist_to_end);
        const f64 dh = hitting_end ? (tf - t) : (dir * trial_h);

        // k2
        for (usize i = 0; i < d; ++i) {
            ytmp[i] = y[i] + dh * (bs23::kA21 * k1[i]);
        }
        ++sol.num_fevals;
        if (!rhs(t + bs23::kC2 * dh, ArrayRef<f64>(ytmp.data(), d), MutArrayRef<f64>(k2.data(), d))) {
            sol.status = Status::RhsError;
            return sol;
        }

        // k3
        for (usize i = 0; i < d; ++i) {
            ytmp[i] = y[i] + dh * (bs23::kA31 * k1[i] + bs23::kA32 * k2[i]);
        }
        ++sol.num_fevals;
        if (!rhs(t + bs23::kC3 * dh, ArrayRef<f64>(ytmp.data(), d), MutArrayRef<f64>(k3.data(), d))) {
            sol.status = Status::RhsError;
            return sol;
        }

        // 3rd-order solution
        for (usize i = 0; i < d; ++i) {
            y_new[i] = y[i] + dh * (bs23::kB1 * k1[i] + bs23::kB2 * k2[i] + bs23::kB3 * k3[i]);
        }

        // k4 (FSAL)
        ++sol.num_fevals;
        if (!rhs(t + dh, ArrayRef<f64>(y_new.data(), d), MutArrayRef<f64>(k4.data(), d))) {
            sol.status = Status::RhsError;
            return sol;
        }

        // Error estimate
        f64 err_norm = 0.0;
        for (usize i = 0; i < d; ++i) {
            const f64 sc = atol_at(opts.abs_tol, i) + opts.rel_tol * max(abs(y[i]), abs(y_new[i]));
            const f64 er = dh * (bs23::kE1 * k1[i] + bs23::kE2 * k2[i] + bs23::kE3 * k3[i] + bs23::kE4 * k4[i]);
            const f64 r = er / sc;
            err_norm += r * r;
        }
        err_norm = sqrt(err_norm / df);

        if (is_finite(err_norm) && err_norm <= 1.0) {
            ++sol.num_steps;
            const f64 t_old = t;
            const f64 t_new = hitting_end ? tf : (t + dh);

            if (emit_at_tspan) {
                while (next_span_idx < nspan) {
                    const f64 tt = tspan[next_span_idx];
                    const f64 theta = (tt - t_old) / dh;
                    if (!hitting_end && theta > 1.0 + 1e-12) break;
                    const f64 clamped = max(0.0, min(1.0, theta));
                    if (abs(clamped - 1.0) < 1e-15 || (hitting_end && next_span_idx + 1 == nspan)) {
                        sol.t.push_back(tt);
                        append_row(y_rows, ArrayRef<f64>(y_new.data(), d));
                    } else {
                        bs23::hermite_interp(clamped, dir, trial_h, ArrayRef<f64>(y.data(), d),
                                             ArrayRef<f64>(y_new.data(), d), ArrayRef<f64>(k1.data(), d),
                                             ArrayRef<f64>(k4.data(), d), MutArrayRef<f64>(yint.data(), d));
                        sol.t.push_back(tt);
                        append_row(y_rows, ArrayRef<f64>(yint.data(), d));
                    }
                    ++next_span_idx;
                }
            } else if (refine > 1) {
                for (i32 r = 1; r < refine; ++r) {
                    const f64 theta = as<f64>(r) / as<f64>(refine);
                    bs23::hermite_interp(theta, dir, trial_h, ArrayRef<f64>(y.data(), d),
                                         ArrayRef<f64>(y_new.data(), d), ArrayRef<f64>(k1.data(), d),
                                         ArrayRef<f64>(k4.data(), d), MutArrayRef<f64>(yint.data(), d));
                    sol.t.push_back(t_old + dh * theta);
                    append_row(y_rows, ArrayRef<f64>(yint.data(), d));
                }
                sol.t.push_back(t_new);
                append_row(y_rows, ArrayRef<f64>(y_new.data(), d));
            } else {
                sol.t.push_back(t_new);
                append_row(y_rows, ArrayRef<f64>(y_new.data(), d));
            }

            t = t_new;
            swap(y, y_new);
            swap(k1, k4); // FSAL
            failed_in_a_row = 0;

            f64 fac = (err_norm < 1e-300) ? 5.0 : (0.9 * pow(1.0 / err_norm, 1.0 / 3.0));
            fac = min(5.0, max(0.2, fac));
            h = min(trial_h * fac, opts.max_step);
        } else {
            ++sol.num_failed_steps;
            ++failed_in_a_row;
            f64 fac = is_finite(err_norm) ? (0.9 * pow(1.0 / err_norm, 1.0 / 3.0)) : 0.1;
            fac = max(0.1, min(0.5, fac));
            h = trial_h * fac;
            if (failed_in_a_row > max_fail) {
                sol.status = Status::TooManyFailures;
                return sol;
            }
            if ((t + dir * h) == t || h <= max(1e-300, abs(t) * 1e-15)) {
                sol.status = Status::StepUnderflow;
                return sol;
            }
        }
    }

    if (dir > 0.0 ? (t < tf) : (t > tf)) {
        sol.status = Status::TooManySteps;
        return sol;
    }

    finalize_colmajor(y_rows, sol.t.size(), d, sol.y_colmajor);
    return sol;
}

} // namespace keel::ode
