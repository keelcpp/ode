#!/usr/bin/env python3
"""Differential reference verification for keel::ode against SciPy and MATLAB."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy import integrate


def parse_dump(text: str) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or ":" not in line:
            continue
        key, rest = line.split(":", 1)
        vals = [float(tok) for tok in rest.strip().split()] if rest.strip() else []
        out[key.strip()] = vals
    return out


def check_close(name: str, got: np.ndarray, ref: np.ndarray, tol: float, failures: list[str]) -> None:
    got = np.asarray(got, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    if got.shape != ref.shape:
        failures.append(f"{name}: shape mismatch got={got.shape} ref={ref.shape}")
        return
    scale = max(1.0, float(np.max(np.abs(ref))) if ref.size else 1.0)
    err = float(np.max(np.abs(got - ref))) / scale if ref.size else 0.0
    status = "PASS" if err <= tol else "FAIL"
    print(f"  [{status}] {name:<28s} rel_err={err:.3e} (tol={tol:.1e})")
    if err > tol:
        failures.append(f"{name}: rel_err={err:.3e} > tol={tol:.1e}")


def run_matlab_checks(dump: dict[str, list[float]], failures: list[str]) -> None:
    if not shutil.which("matlab"):
        print("  [SKIP] MATLAB not found on PATH")
        return

    script = r"""
format longg
opts = odeset('RelTol', 1e-11, 'AbsTol', 1e-13);
[~, y_vdp] = ode45(@(t, y) [y(2); 2*(1 - y(1)^2)*y(2) - y(1)], [0 1 2 3 4 5], [2; 0], opts);
[~, y_lv]  = ode45(@(t, y) [1.5*y(1) - y(1)*y(2); -3*y(2) + y(1)*y(2)], [0 1.5 3 4.5 6], [10; 5], opts);
[~, y_bk]  = ode45(@(t, y) -0.3*t*y + sin(t), [4 3 2 1 0], 0.5, opts);
fprintf('m_vdp: %s\n', sprintf('%.17g ', y_vdp(:)));
fprintf('m_lv: %s\n', sprintf('%.17g ', y_lv(:)));
fprintf('m_back: %s\n', sprintf('%.17g ', y_bk(:)));
"""
    proc = subprocess.run(["matlab", "-batch", script], capture_output=True, text=True, check=True)
    md = parse_dump(proc.stdout)
    check_close("matlab/ode45_vdp", dump["ode45_vdp"], md["m_vdp"], 1e-8, failures)
    check_close("matlab/ode23_vdp", dump["ode23_vdp"], md["m_vdp"], 1e-7, failures)
    check_close("matlab/ode45_lv", dump["ode45_lv"], md["m_lv"], 1e-8, failures)
    check_close("matlab/ode23_lv", dump["ode23_lv"], md["m_lv"], 1e-7, failures)
    check_close("matlab/ode45_back", dump["ode45_back"], md["m_back"], 1e-9, failures)
    check_close("matlab/ode23_back", dump["ode23_back"], md["m_back"], 1e-8, failures)


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: verify_reference.py <path-to-test_ode>", file=sys.stderr)
        return 2
    exe = Path(sys.argv[1])
    proc = subprocess.run([str(exe), "--dump-ref"], capture_output=True, text=True, check=True)
    dump = parse_dump(proc.stdout)
    failures: list[str] = []

    print("Running keel::ode reference verification against SciPy/MATLAB...")

    # High-accuracy DOP853 reference in SciPy
    t_vdp = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    s_vdp = integrate.solve_ivp(
        lambda t, y: [y[1], 2.0 * (1.0 - y[0] ** 2) * y[1] - y[0]],
        (0.0, 5.0),
        [2.0, 0.0],
        method="DOP853",
        t_eval=t_vdp,
        rtol=1e-13,
        atol=1e-15,
    )
    # keel stores column-major (m x d), so y.T flattened in Fortran order == y flattened in C order!
    vdp_ref = s_vdp.y.flatten(order="C")
    check_close("scipy/ode45_vdp", dump["ode45_vdp"], vdp_ref, 1e-8, failures)
    check_close("scipy/ode23_vdp", dump["ode23_vdp"], vdp_ref, 1e-7, failures)

    t_lv = np.array([0.0, 1.5, 3.0, 4.5, 6.0])
    s_lv = integrate.solve_ivp(
        lambda t, y: [1.5 * y[0] - y[0] * y[1], -3.0 * y[1] + y[0] * y[1]],
        (0.0, 6.0),
        [10.0, 5.0],
        method="DOP853",
        t_eval=t_lv,
        rtol=1e-13,
        atol=1e-15,
    )
    lv_ref = s_lv.y.flatten(order="C")
    check_close("scipy/ode45_lv", dump["ode45_lv"], lv_ref, 1e-8, failures)
    check_close("scipy/ode23_lv", dump["ode23_lv"], lv_ref, 1e-7, failures)

    t_bk = np.array([4.0, 3.0, 2.0, 1.0, 0.0])
    s_bk = integrate.solve_ivp(
        lambda t, y: [-0.3 * t * y[0] + np.sin(t)],
        (4.0, 0.0),
        [0.5],
        method="DOP853",
        t_eval=t_bk,
        rtol=1e-13,
        atol=1e-15,
    )
    bk_ref = s_bk.y.flatten(order="C")
    check_close("scipy/ode45_back", dump["ode45_back"], bk_ref, 1e-9, failures)
    check_close("scipy/ode23_back", dump["ode23_back"], bk_ref, 1e-8, failures)

    run_matlab_checks(dump, failures)

    if failures:
        print(f"\nFAILED ({len(failures)} check(s)):")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("\nALL keel::ode REFERENCE CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
