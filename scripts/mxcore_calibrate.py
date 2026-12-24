#!/usr/bin/env python3
"""Calibrate the MX tensor-core model against an MXCore Verilator run.

The simulator's tile-loop model charges one transport beat per dot-product
iteration plus the elastic pipeline fill; the RTL additionally pays a fixed
harness cost (reset, job acquire, register writes, fences). This script runs
the RTL, reads the cycle count out of the testbench's own timestamp, and prints
both the measurement and the residual so the two can be separated.

    ./scripts/mxcore_calibrate.py --mxcore ~/Sources/MXCore \\
        --dim 128 --format FP4 --vector-size 32 --npe 32 --reuse 64

It needs `make`, `verilator` and MXCore's bender dependencies (`make bender`).
The clock period is read from the testbench (`CLK_PERIOD`), not assumed.
"""

import argparse
import json
import os
import re
import subprocess
import sys

DEFAULT_MXCORE = os.path.expanduser("~/Sources/MXCore")
BIN = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "target",
    "release",
    "tensorcore",
)

# The testbench prints its own simulation time right before comparing results.
TIME_RE = re.compile(r"Comparing Output for .* @ ([0-9.]+) ns")
CLK_RE = re.compile(r"localparam\s+time\s+CLK_PERIOD\s*=\s*([0-9.]+)\s*ps")
PASS_RE = re.compile(r"Passed with no mismatches")


def clock_period_ns(mxcore):
    tb = os.path.join(mxcore, "mxcore-rtl", "tb", "hwpe", "tb_mxcore_hwpe.sv")
    text = open(tb).read()
    match = CLK_RE.search(text)
    if not match:
        sys.exit(f"error: could not read CLK_PERIOD from {tb}")
    return float(match.group(1)) / 1000.0


def run_rtl(args, period_ns):
    make = [
        "make",
        "sim",
        f"src_fmt={args.format}",
        f"vector_size={args.vector_size}",
        f"num_compute_units={args.npe}",
        f"num_out_buffers={args.reuse}",
        f"tcdm_bw={args.tcdm_bw}",
        f"mdim={args.dim}",
        f"kdim={args.dim}",
        f"ndim={args.dim}",
        f"quantize_output={1 if args.quantize else 0}",
        f"no_stalls={1 if args.no_stalls else 0}",
        "prob_stall=0" if args.no_stalls else "prob_stall=10",
    ]
    build = subprocess.run(make, cwd=args.mxcore, capture_output=True, text=True)
    if build.returncode != 0:
        sys.stderr.write(build.stdout[-2000:] + build.stderr[-2000:])
        sys.exit("error: MXCore build failed")
    sim_dir = os.path.join(args.mxcore, "mxcore-rtl", "sim", "build")
    run = subprocess.run(
        [os.path.join(sim_dir, "obj_dir", "sim_verilator")],
        cwd=sim_dir,
        capture_output=True,
        text=True,
    )
    out = run.stdout
    match = TIME_RE.search(out)
    if not match:
        sys.stderr.write(out[-2000:])
        sys.exit("error: the testbench printed no completion timestamp")
    return float(match.group(1)) / period_ns, bool(PASS_RE.search(out))


def run_model(args):
    cmd = [
        BIN,
        "gemm",
        "--impl",
        "mxcore",
        f"--m={args.dim}",
        f"--n={args.dim}",
        f"--k={args.dim}",
        f"--vector-size={args.vector_size}",
        f"--npe={args.npe}",
        f"--reuse={args.reuse}",
        f"--mx-format={args.format}",
        "--json",
    ]
    out = subprocess.run(cmd, capture_output=True, text=True)
    if out.returncode != 0:
        sys.stderr.write(out.stderr)
        sys.exit("error: the simulator rejected the configuration")
    s = json.loads(out.stdout)
    return s["compute_cycles"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mxcore", default=DEFAULT_MXCORE)
    ap.add_argument("--dim", type=int, default=128, help="M = N = K of the run")
    ap.add_argument("--format", default="FP4", choices=["FP8", "FP8ALT", "FP6", "FP6ALT", "FP4"])
    ap.add_argument("--vector-size", type=int, default=32)
    ap.add_argument("--npe", type=int, default=32)
    ap.add_argument("--reuse", type=int, default=64)
    ap.add_argument("--tcdm-bw", type=int, default=512)
    ap.add_argument("--quantize", action="store_true", default=True)
    ap.add_argument("--no-quantize", dest="quantize", action="store_false")
    ap.add_argument("--stalls", dest="no_stalls", action="store_false", default=True)
    ap.add_argument("--json", action="store_true", help="print the measurement as JSON")
    args = ap.parse_args()

    period = clock_period_ns(args.mxcore)
    rtl_cycles, passed = run_rtl(args, period)
    model_cycles = run_model(args)
    tiles = -(-args.dim // args.reuse) * -(-args.dim // args.npe)
    residual = rtl_cycles - model_cycles

    report = {
        "config": {
            "dim": args.dim,
            "format": args.format,
            "vector_size": args.vector_size,
            "npe": args.npe,
            "reuse": args.reuse,
            "quantize": args.quantize,
        },
        "clock_ns": period,
        "rtl_cycles": rtl_cycles,
        "model_cycles": model_cycles,
        "residual_cycles": residual,
        "residual_per_tile": residual / tiles if tiles else 0.0,
        "tiles": tiles,
        "passed": passed,
    }
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"clock              : {period} ns")
        print(f"RTL cycles         : {rtl_cycles:.1f} ({'passed' if passed else 'MISMATCH'})")
        print(f"model cycles       : {model_cycles}")
        print(f"residual           : {residual:+.1f} cycles over {tiles} tiles "
              f"({report['residual_per_tile']:+.1f}/tile)")
        print("The residual is the testbench harness (reset, job acquire, register")
        print("writes, fences) plus any real per-tile overhead; it must not be")
        print("folded into `tile_overhead` unless it grows with the tile count.")


if __name__ == "__main__":
    main()
