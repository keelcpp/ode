# stem::ode

Zero-STL C++20 explicit adaptive Runge-Kutta ODE solvers built on [`keel`](https://github.com/keelcpp/keel).

## SAST Tools

[![PVS-Studio](https://img.shields.io/badge/PVS--Studio-SAST%20Verified-01a8e5?style=for-the-badge)](https://pvs-studio.com/pvs-studio/?utm_source=website&utm_medium=github&utm_campaign=open_source)

[PVS-Studio](https://pvs-studio.com/pvs-studio/?utm_source=website&utm_medium=github&utm_campaign=open_source) - static code analyzer for Enterprise (C, C++, C#, Go, and Java) and Web (JS and TS) development.

## Features

- **`stem::ode::ode45`** — Dormand–Prince 5(4) with FSAL and Shampine's free 4th-order dense output
- **`stem::ode::ode23`** — Bogacki–Shampine 3(2) with FSAL and cubic Hermite dense output
- Hairer–Nørsett–Wanner automatic initial step-size selection
- Forward and backward integration (`tf < t0`)
- Explicit output time grids (`tspan.size() > 2`) via dense output and configurable `refine` factor
- Scalar or per-component `abs_tol`, `rel_tol`, `max_step`, `initial_step`
- Non-owning `keel::FunctionRef` RHS callback — works cleanly with `-fno-exceptions -fno-rtti`
- Zero STL headers in public headers and implementation
- Differential reference test suite (`tests/verify_reference.py`) validated against SciPy (`DOP853`) and MATLAB (`ode45`)

## Usage

```cpp
#include <stem/ode.h>

// Solve y' = -y, y(0) = 1 on [0, 5]
keel::f64 tspan[2] = {0.0, 5.0};
keel::f64 y0[1] = {1.0};

auto rhs = [](keel::f64 /*t*/, keel::ArrayRef<keel::f64> y, keel::MutArrayRef<keel::f64> dydt) -> bool {
    dydt[0] = -y[0];
    return true;
};

stem::ode::Solution sol = stem::ode::ode45(rhs, tspan, y0);
```

## Build & Test

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

`-fno-exceptions -fno-rtti` build:

```bash
cmake -S . -B build-noeh -DCMAKE_BUILD_TYPE=Release -DSTEM_ODE_NO_EXCEPTIONS_RTTI=ON
cmake --build build-noeh -j
ctest --test-dir build-noeh --output-on-failure
```
