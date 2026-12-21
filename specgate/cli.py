"""Command line.

    python -m specgate gate --gsd 0.3 --parcel --theta 0.5 --k-max 3
    python -m specgate benchmarks
"""

from __future__ import annotations

import argparse

from specgate.benchmarks import BENCHMARKS
from specgate.gate import DatasetSpec, select_modules


def _print_switches(switches: dict) -> None:
    for name, on in switches.items():
        print(f"{name:<13}{'on' if on else 'off'}")


def _print_benchmarks() -> None:
    print(f"{'dataset':<16}{'GSD (m)':>8}{'pi_ref':>8}{'pi_bc':>7}")
    for name, spec in BENCHMARKS.items():
        s = select_modules(spec)
        print(f"{name:<16}{spec.gsd:>8.2f}{int(s['pamr']):>8d}{int(s['bias_correct']):>7d}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="specgate",
                                     description="Specification gate of SpecGate.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    gate = sub.add_parser("gate", help="operator switches for one dataset specification")
    gate.add_argument("--gsd", type=float, required=True,
                      help="ground sampling distance of the processed images, metres")
    gate.add_argument("--parcel", action="store_true",
                      help="the labels name parcel-scale regions")
    gate.add_argument("--bg-scored", action="store_true",
                      help="the background class enters the metric")
    gate.add_argument("--theta", type=float, required=True, help="decision threshold")
    gate.add_argument("--k-max", type=int, required=True,
                      help="largest number of synonym prompts of any class")

    sub.add_parser("benchmarks", help="switches for the ten benchmarks of the paper")

    args = parser.parse_args(argv)
    if args.cmd == "gate":
        spec = DatasetSpec(gsd=args.gsd, parcel_scale=args.parcel, bg_scored=args.bg_scored,
                           theta=args.theta, k_max=args.k_max)
        _print_switches(select_modules(spec))
    else:
        _print_benchmarks()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
