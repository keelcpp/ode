#include "keel/format.h"
#include "keel/math.h"
#include "keel/ode.h"
#include "keel/string.h"

namespace {

keel::i32 g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        keel::eprintln("FAIL: %s", msg);
        ++g_failures;
    }
}

void check_near(keel::f64 got, keel::f64 expected, keel::f64 tol, const char* msg) {
    if (keel::abs(got - expected) > tol || keel::is_nan(got)) {
        keel::eprintln("FAIL: %s (got %.15g, expected %.15g, tol %.3g)", msg, got, expected, tol);
        ++g_failures;
    }
}

void test_exponential_decay() {
    auto rhs = [](keel::f64 /*t*/, keel::ArrayRef<keel::f64> y,
                  keel::MutArrayRef<keel::f64> dydt) -> bool {
        dydt[0] = -2.0 * y[0];
        return true;
    };

    const keel::f64 tspan[2] = {0.0, 3.0};
    const keel::f64 y0[1] = {1.0};

    keel::ode::Options opts;
    opts.rel_tol = 1e-8;
    const keel::f64 atol[1] = {1e-10};
    opts.abs_tol = atol;

    auto r45 = keel::ode::ode45(rhs, tspan, y0, opts);
    check(r45.is_ok(), "ode45 exp ok");
    const auto& s45 = r45.value();
    check(s45.num_points() > 2, "ode45 exp has points");
    check_near(s45.t[s45.num_points() - 1], 3.0, 1e-15, "ode45 exp tf exact");
    check_near(s45.at(s45.num_points() - 1, 0), keel::exp(-6.0), 1e-7, "ode45 exp end value");
    check_near(s45.y_view()(s45.num_points() - 1, 0), keel::exp(-6.0), 1e-7, "ode45 y_view");

    auto r23 = keel::ode::ode23(rhs, tspan, y0, opts);
    check(r23.is_ok(), "ode23 exp ok");
    const auto& s23 = r23.value();
    check_near(s23.t[s23.num_points() - 1], 3.0, 1e-15, "ode23 exp tf exact");
    check_near(s23.at(s23.num_points() - 1, 0), keel::exp(-6.0), 1e-6, "ode23 exp end value");
}

void test_harmonic_oscillator_tspan() {
    auto rhs = [](keel::f64 /*t*/, keel::ArrayRef<keel::f64> y,
                  keel::MutArrayRef<keel::f64> dydt) -> bool {
        dydt[0] = y[1];
        dydt[1] = -y[0];
        return true;
    };

    keel::f64 tspan[21];
    for (keel::usize i = 0; i < 21; ++i) {
        tspan[i] = keel::as<keel::f64>(i) * (keel::kPi / 10.0);
    }
    const keel::f64 y0[2] = {1.0, 0.0};
    const keel::f64 atol[2] = {1e-10, 1e-10};
    keel::ode::Options opts;
    opts.rel_tol = 1e-8;
    opts.abs_tol = atol;

    auto r45 = keel::ode::ode45(rhs, tspan, y0, opts);
    check(r45.is_ok(), "ode45 harmonic ok");
    const auto& s45 = r45.value();
    check(s45.num_points() == 21, "ode45 explicit tspan length");
    check(s45.dim == 2, "ode45 dim == 2");
    for (keel::usize i = 0; i < 21; ++i) {
        check_near(s45.t[i], tspan[i], 1e-14, "ode45 harmonic t");
        check_near(s45.at(i, 0), keel::cos(tspan[i]), 1e-6, "ode45 harmonic cos");
        check_near(s45.at(i, 1), -keel::sin(tspan[i]), 1e-6, "ode45 harmonic -sin");
    }

    auto r23 = keel::ode::ode23(rhs, tspan, y0, opts);
    check(r23.is_ok(), "ode23 harmonic ok");
    const auto& s23 = r23.value();
    check(s23.num_points() == 21, "ode23 explicit tspan length");
    for (keel::usize i = 0; i < 21; ++i) {
        check_near(s23.t[i], tspan[i], 1e-14, "ode23 harmonic t");
        check_near(s23.at(i, 0), keel::cos(tspan[i]), 1e-5, "ode23 harmonic cos");
        check_near(s23.at(i, 1), -keel::sin(tspan[i]), 1e-5, "ode23 harmonic -sin");
    }
}

void test_backward_and_refine() {
    auto rhs = [](keel::f64 /*t*/, keel::ArrayRef<keel::f64> y,
                  keel::MutArrayRef<keel::f64> dydt) -> bool {
        dydt[0] = y[0];
        return true;
    };

    const keel::f64 tspan[2] = {2.0, 0.0};
    const keel::f64 y0[1] = {keel::exp(2.0)};
    keel::ode::Options opts;
    opts.rel_tol = 1e-7;
    opts.refine = 1;
    auto r45 = keel::ode::ode45(rhs, tspan, y0, opts);
    check(r45.is_ok(), "ode45 backward ok");
    const auto& s45 = r45.value();
    check_near(s45.t[0], 2.0, 1e-15, "ode45 backward t0");
    check_near(s45.t[s45.num_points() - 1], 0.0, 1e-15, "ode45 backward tf");
    check_near(s45.at(s45.num_points() - 1, 0), 1.0, 1e-6, "ode45 backward y(0)");

    keel::ode::Options opts_r4 = opts;
    opts_r4.refine = 4;
    auto r45_r4 = keel::ode::ode45(rhs, tspan, y0, opts_r4);
    check(r45_r4.is_ok(), "ode45 backward refine=4 ok");
    check(r45_r4.value().num_points() == 1 + 4 * r45_r4.value().num_steps,
          "ode45 refine point count");

    auto r23 = keel::ode::ode23(rhs, tspan, y0, opts_r4);
    check(r23.is_ok(), "ode23 backward refine=4 ok");
    check(r23.value().num_points() == 1 + 4 * r23.value().num_steps, "ode23 refine point count");
    check_near(r23.value().at(r23.value().num_points() - 1, 0), 1.0, 1e-5, "ode23 backward y(0)");
}

void test_errors_and_edge_cases() {
    auto ok_rhs = [](keel::f64 /*t*/, keel::ArrayRef<keel::f64> y,
                     keel::MutArrayRef<keel::f64> dydt) -> bool {
        dydt[0] = y[0];
        return true;
    };
    auto const_rhs = [](keel::f64 /*t*/, keel::ArrayRef<keel::f64> /*y*/,
                        keel::MutArrayRef<keel::f64> dydt) -> bool {
        dydt[0] = 1.0;
        return true;
    };
    auto fail_rhs = [](keel::f64 /*t*/, keel::ArrayRef<keel::f64> /*y*/,
                       keel::MutArrayRef<keel::f64> /*dydt*/) -> bool { return false; };
    auto nan_rhs = [](keel::f64 /*t*/, keel::ArrayRef<keel::f64> /*y*/,
                      keel::MutArrayRef<keel::f64> dydt) -> bool {
        dydt[0] = keel::kNaN;
        return true;
    };

    const keel::f64 y0[1] = {1.0};
    const keel::f64 short_span[1] = {0.0};
    const keel::f64 degen_span[2] = {1.0, 1.0};
    const keel::f64 nonmono_span[3] = {0.0, 2.0, 1.0};
    const keel::f64 nan_span[2] = {0.0, keel::kNaN};
    const keel::f64 good_span[2] = {0.0, 1.0};

    check(keel::ode::ode45(nullptr, good_span, y0).error() == keel::ErrorCode::InvalidArgument,
          "invalid rhs");
    check(keel::ode::ode45(ok_rhs, short_span, y0).error() == keel::ErrorCode::InvalidArgument,
          "short tspan");
    check(keel::ode::ode45(ok_rhs, nan_span, y0).error() == keel::ErrorCode::InvalidArgument,
          "nan tspan");
    check(keel::ode::ode45(ok_rhs, degen_span, y0).error() == keel::ErrorCode::InvalidArgument,
          "degenerate tspan");
    check(keel::ode::ode45(ok_rhs, nonmono_span, y0).error() == keel::ErrorCode::InvalidArgument,
          "nonmono tspan");
    check(keel::ode::ode45(ok_rhs, good_span, {}).error() == keel::ErrorCode::InvalidArgument,
          "empty state");
    check(keel::ode::ode45(fail_rhs, good_span, y0).error() == keel::ErrorCode::Cancelled,
          "rhs error -> Cancelled");

    auto snan = keel::ode::ode45(nan_rhs, good_span, y0);
    check(snan.error() == keel::ErrorCode::NotConverged, "nan rhs fails cleanly");

    keel::ode::Options one_step;
    one_step.max_steps = 1;
    one_step.initial_step = 1.0;
    auto s1 = keel::ode::ode45(const_rhs, good_span, y0, one_step);
    check(s1.is_ok(), "exact max_steps==1 succeeds when tf reached");
    check_near(s1.value().at(s1.value().num_points() - 1, 0), 2.0, 1e-14, "exact 1-step y(1)==2");

    const keel::f64 bad_atol[2] = {1e-6, 1e-6};
    keel::ode::Options bad_opts;
    bad_opts.abs_tol = bad_atol;
    check(keel::ode::ode23(ok_rhs, good_span, y0, bad_opts).error() ==
              keel::ErrorCode::InvalidArgument,
          "bad abs_tol");

    keel::ode::Options neg_rtol;
    neg_rtol.rel_tol = -1e-3;
    check(keel::ode::ode45(ok_rhs, good_span, y0, neg_rtol).error() ==
              keel::ErrorCode::InvalidArgument,
          "neg rel_tol");

    keel::ode::Options neg_refine;
    neg_refine.refine = -1;
    check(keel::ode::ode45(ok_rhs, good_span, y0, neg_refine).error() ==
              keel::ErrorCode::InvalidArgument,
          "neg refine");

    keel::ode::Options zero_steps;
    zero_steps.max_steps = 0;
    check(keel::ode::ode45(ok_rhs, good_span, y0, zero_steps).error() ==
              keel::ErrorCode::InvalidArgument,
          "zero max_steps");

    keel::ode::Options step_opts;
    step_opts.max_steps = 1;
    step_opts.max_step = 0.01;
    check(keel::ode::ode45(ok_rhs, good_span, y0, step_opts).error() ==
              keel::ErrorCode::NotConverged,
          "too many steps");
}

void dump_f64_array(const char* name, keel::ArrayRef<keel::f64> v) {
    keel::print("%s:", name);
    for (keel::usize i = 0; i < v.size(); ++i) {
        keel::print(" %.17g", v[i]);
    }
    keel::println("");
}

void dump_reference() {
    auto vdp = [](keel::f64 /*t*/, keel::ArrayRef<keel::f64> y,
                  keel::MutArrayRef<keel::f64> dy) -> bool {
        dy[0] = y[1];
        dy[1] = 2.0 * (1.0 - y[0] * y[0]) * y[1] - y[0];
        return true;
    };
    const keel::f64 t_vdp[6] = {0.0, 1.0, 2.0, 3.0, 4.0, 5.0};
    const keel::f64 y0_vdp[2] = {2.0, 0.0};
    const keel::f64 atol[1] = {1e-12};
    keel::ode::Options opts;
    opts.rel_tol = 1e-10;
    opts.abs_tol = atol;

    auto s45_vdp = keel::ode::ode45(vdp, t_vdp, y0_vdp, opts).value();
    auto s23_vdp = keel::ode::ode23(vdp, t_vdp, y0_vdp, opts).value();
    dump_f64_array("ode45_vdp", s45_vdp.y_colmajor.as_ref());
    dump_f64_array("ode23_vdp", s23_vdp.y_colmajor.as_ref());

    auto lv = [](keel::f64 /*t*/, keel::ArrayRef<keel::f64> y,
                 keel::MutArrayRef<keel::f64> dy) -> bool {
        dy[0] = 1.5 * y[0] - y[0] * y[1];
        dy[1] = -3.0 * y[1] + y[0] * y[1];
        return true;
    };
    const keel::f64 t_lv[5] = {0.0, 1.5, 3.0, 4.5, 6.0};
    const keel::f64 y0_lv[2] = {10.0, 5.0};
    auto s45_lv = keel::ode::ode45(lv, t_lv, y0_lv, opts).value();
    auto s23_lv = keel::ode::ode23(lv, t_lv, y0_lv, opts).value();
    dump_f64_array("ode45_lv", s45_lv.y_colmajor.as_ref());
    dump_f64_array("ode23_lv", s23_lv.y_colmajor.as_ref());

    auto nonaut = [](keel::f64 t, keel::ArrayRef<keel::f64> y,
                     keel::MutArrayRef<keel::f64> dy) -> bool {
        dy[0] = -0.3 * t * y[0] + keel::sin(t);
        return true;
    };
    const keel::f64 t_bk[5] = {4.0, 3.0, 2.0, 1.0, 0.0};
    const keel::f64 y0_bk[1] = {0.5};
    auto s45_bk = keel::ode::ode45(nonaut, t_bk, y0_bk, opts).value();
    auto s23_bk = keel::ode::ode23(nonaut, t_bk, y0_bk, opts).value();
    dump_f64_array("ode45_back", s45_bk.y_colmajor.as_ref());
    dump_f64_array("ode23_back", s23_bk.y_colmajor.as_ref());
}

} // namespace

int main(int argc, char** argv) {
    if (argc >= 2 && keel::StringRef(argv[1]) == "--dump-ref") {
        dump_reference();
        return 0;
    }
    test_exponential_decay();
    test_harmonic_oscillator_tspan();
    test_backward_and_refine();
    test_errors_and_edge_cases();
    if (g_failures == 0) {
        keel::println("ALL keel::ode TESTS PASSED");
        return 0;
    }
    keel::eprintln("%d FAILURE(S)", g_failures);
    return 1;
}
