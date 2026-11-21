#include <keel/ode.h>

#include <cmath>
#include <cstdio>

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

void check_near(keel::f64 got, keel::f64 expected, keel::f64 tol, const char* msg) {
    if (std::fabs(got - expected) > tol || std::isnan(got)) {
        std::fprintf(stderr, "FAIL: %s (got %.15g, expected %.15g, tol %.3g)\n", msg, got, expected, tol);
        ++g_failures;
    }
}

void test_exponential_decay() {
    auto rhs = [](keel::f64 /*t*/, keel::ArrayRef<keel::f64> y, keel::MutArrayRef<keel::f64> dydt) -> bool {
        dydt[0] = -2.0 * y[0];
        return true;
    };

    const keel::f64 tspan[2] = {0.0, 3.0};
    const keel::f64 y0[1] = {1.0};

    keel::ode::Options opts;
    opts.rel_tol = 1e-8;
    const keel::f64 atol[1] = {1e-10};
    opts.abs_tol = atol;

    auto s45 = keel::ode::ode45(rhs, tspan, y0, opts);
    check(s45.ok(), "ode45 exp ok");
    check(s45.num_points() > 2, "ode45 exp has points");
    check_near(s45.t[s45.num_points() - 1], 3.0, 1e-14, "ode45 exp tf");
    check_near(s45.at(s45.num_points() - 1, 0), std::exp(-6.0), 1e-7, "ode45 exp end value");

    auto s23 = keel::ode::ode23(rhs, tspan, y0, opts);
    check(s23.ok(), "ode23 exp ok");
    check_near(s23.t[s23.num_points() - 1], 3.0, 1e-14, "ode23 exp tf");
    check_near(s23.at(s23.num_points() - 1, 0), std::exp(-6.0), 1e-6, "ode23 exp end value");
}

void test_harmonic_oscillator_tspan() {
    // y0' = y1, y1' = -y0; y(0) = [1, 0] => y(t) = [cos(t), -sin(t)]
    auto rhs = [](keel::f64 /*t*/, keel::ArrayRef<keel::f64> y, keel::MutArrayRef<keel::f64> dydt) -> bool {
        dydt[0] = y[1];
        dydt[1] = -y[0];
        return true;
    };

    keel::f64 tspan[21];
    for (keel::usize i = 0; i < 21; ++i) {
        tspan[i] = static_cast<keel::f64>(i) * (keel::kPi / 10.0);
    }
    const keel::f64 y0[2] = {1.0, 0.0};
    const keel::f64 atol[2] = {1e-10, 1e-10};
    keel::ode::Options opts;
    opts.rel_tol = 1e-8;
    opts.abs_tol = atol;

    auto s45 = keel::ode::ode45(rhs, tspan, y0, opts);
    check(s45.ok(), "ode45 harmonic ok");
    check(s45.num_points() == 21, "ode45 explicit tspan length");
    check(s45.dim == 2, "ode45 dim == 2");
    for (keel::usize i = 0; i < 21; ++i) {
        check_near(s45.t[i], tspan[i], 1e-14, "ode45 harmonic t");
        check_near(s45.at(i, 0), std::cos(tspan[i]), 1e-6, "ode45 harmonic cos");
        check_near(s45.at(i, 1), -std::sin(tspan[i]), 1e-6, "ode45 harmonic -sin");
    }

    auto s23 = keel::ode::ode23(rhs, tspan, y0, opts);
    check(s23.ok(), "ode23 harmonic ok");
    check(s23.num_points() == 21, "ode23 explicit tspan length");
    for (keel::usize i = 0; i < 21; ++i) {
        check_near(s23.t[i], tspan[i], 1e-14, "ode23 harmonic t");
        check_near(s23.at(i, 0), std::cos(tspan[i]), 1e-5, "ode23 harmonic cos");
        check_near(s23.at(i, 1), -std::sin(tspan[i]), 1e-5, "ode23 harmonic -sin");
    }
}

void test_backward_and_refine() {
    auto rhs = [](keel::f64 /*t*/, keel::ArrayRef<keel::f64> y, keel::MutArrayRef<keel::f64> dydt) -> bool {
        dydt[0] = y[0];
        return true;
    };

    const keel::f64 tspan[2] = {2.0, 0.0};
    const keel::f64 y0[1] = {std::exp(2.0)};
    keel::ode::Options opts;
    opts.rel_tol = 1e-7;
    opts.refine = 1;
    auto s45 = keel::ode::ode45(rhs, tspan, y0, opts);
    check(s45.ok(), "ode45 backward ok");
    check_near(s45.t[0], 2.0, 1e-15, "ode45 backward t0");
    check_near(s45.t[s45.num_points() - 1], 0.0, 1e-14, "ode45 backward tf");
    check_near(s45.at(s45.num_points() - 1, 0), 1.0, 1e-6, "ode45 backward y(0)");

    keel::ode::Options opts_r4 = opts;
    opts_r4.refine = 4;
    auto s45_r4 = keel::ode::ode45(rhs, tspan, y0, opts_r4);
    check(s45_r4.ok(), "ode45 backward refine=4 ok");
    check(s45_r4.num_points() == 1 + 4 * s45_r4.num_steps, "ode45 refine point count");

    auto s23 = keel::ode::ode23(rhs, tspan, y0, opts_r4);
    check(s23.ok(), "ode23 backward refine=4 ok");
    check(s23.num_points() == 1 + 4 * s23.num_steps, "ode23 refine point count");
    check_near(s23.at(s23.num_points() - 1, 0), 1.0, 1e-5, "ode23 backward y(0)");
}

void test_errors() {
    auto ok_rhs = [](keel::f64 /*t*/, keel::ArrayRef<keel::f64> y, keel::MutArrayRef<keel::f64> dydt) -> bool {
        dydt[0] = y[0];
        return true;
    };
    auto fail_rhs = [](keel::f64 /*t*/, keel::ArrayRef<keel::f64> /*y*/, keel::MutArrayRef<keel::f64> /*dydt*/) -> bool {
        return false;
    };

    const keel::f64 y0[1] = {1.0};
    const keel::f64 short_span[1] = {0.0};
    const keel::f64 degen_span[2] = {1.0, 1.0};
    const keel::f64 nonmono_span[3] = {0.0, 2.0, 1.0};
    const keel::f64 good_span[2] = {0.0, 1.0};

    check(keel::ode::ode45(nullptr, good_span, y0).status == keel::ode::Status::InvalidRhs, "invalid rhs");
    check(keel::ode::ode45(ok_rhs, short_span, y0).status == keel::ode::Status::InvalidTspan, "short tspan");
    check(keel::ode::ode45(ok_rhs, degen_span, y0).status == keel::ode::Status::DegenerateTspan, "degenerate tspan");
    check(keel::ode::ode45(ok_rhs, nonmono_span, y0).status == keel::ode::Status::NonMonotonicTspan, "nonmono tspan");
    check(keel::ode::ode45(ok_rhs, good_span, {}).status == keel::ode::Status::EmptyState, "empty state");
    check(keel::ode::ode45(fail_rhs, good_span, y0).status == keel::ode::Status::RhsError, "rhs error");

    const keel::f64 bad_atol[2] = {1e-6, 1e-6};
    keel::ode::Options bad_opts;
    bad_opts.abs_tol = bad_atol;
    check(keel::ode::ode23(ok_rhs, good_span, y0, bad_opts).status == keel::ode::Status::InvalidAbsTol, "bad abs_tol");

    keel::ode::Options step_opts;
    step_opts.max_steps = 1;
    step_opts.max_step = 0.01;
    check(keel::ode::ode45(ok_rhs, good_span, y0, step_opts).status == keel::ode::Status::TooManySteps, "too many steps");
}

} // namespace

int main() {
    test_exponential_decay();
    test_harmonic_oscillator_tspan();
    test_backward_and_refine();
    test_errors();
    if (g_failures == 0) {
        std::printf("ALL keel::ode TESTS PASSED\n");
        return 0;
    }
    std::fprintf(stderr, "%d FAILURE(S)\n", g_failures);
    return 1;
}
