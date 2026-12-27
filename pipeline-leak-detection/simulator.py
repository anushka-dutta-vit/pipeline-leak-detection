"""Pipeline time-series simulator for leak detection.

Generates synthetic inlet/outlet flow and pressure readings for a single-segment
liquid pipeline, including normal operational variation, sensor noise, non-leak
events (pump changes and downstream demand changes), and labeled leaks of small,
medium, and large magnitudes.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
import math
from pathlib import Path
import random


@dataclass(frozen=True)
class Reading:
    """Single time-step sensor reading and ground-truth labels."""

    timestamp: str
    step: int
    inlet_flow: float
    outlet_flow: float
    inlet_pressure: float
    outlet_pressure: float
    is_leak: int
    leak_rate: float
    event_type: str


@dataclass(frozen=True)
class LeakEvent:
    """Scheduled leak interval inside a simulation run."""

    start_step: int
    end_step: int
    size_label: str
    leak_rate: float
    position_fraction: float


@dataclass(frozen=True)
class OperationalEvent:
    """Scheduled non-leak pump or demand change."""

    start_step: int
    end_step: int
    kind: str  # "pump_change" or "demand_change"
    delta_flow: float


def _non_overlapping_intervals(
    rng: random.Random,
    total_steps: int,
    count: int,
    min_len: int,
    max_len: int,
    margin: int,
    occupied: list[tuple[int, int]],
) -> list[tuple[int, int]]:
    """Sample non-overlapping [start, end) step intervals avoiding occupied ranges."""
    intervals: list[tuple[int, int]] = []
    attempts = 0
    max_attempts = count * 50 + 50

    while len(intervals) < count and attempts < max_attempts:
        attempts += 1
        length = rng.randint(min_len, max_len)
        latest_start = total_steps - margin - length
        if latest_start <= margin:
            break
        start = rng.randint(margin, latest_start)
        end = start + length

        # Keep a small buffer between events so transients settle cleanly.
        if any(not (end + margin <= s or start >= e + margin) for s, e in occupied + intervals):
            continue
        intervals.append((start, end))

    intervals.sort()
    return intervals


def simulate_pipeline(
    duration_hours: float = 24.0,
    dt_seconds: int = 10,
    seed: int = 42,
    num_leaks: int = 6,
    num_pump_changes: int = 6,
    num_demand_changes: int = 8,
    base_flow: float = 100.0,
    base_inlet_pressure: float = 40.0,
) -> list[Reading]:
    """Simulate pipeline inlet/outlet flow (L/s) and pressure (bar).

    Simplifying assumptions:
    1. Incompressible, single-phase liquid in a straight, constant-diameter pipe.
    2. Lumped hydraulic delay: flow changes at one end take a fixed 2-step lag
       to propagate to the other end (simplified line-pack / transit delay).
    3. Steady-state Darcy-Weisbach style friction approximation: pressure drop
       along the pipe scales quadratically with flow (k * Q^2).
    4. Leaks are modeled as a constant orifice outflow during the leak window,
       causing a proportional drop in outlet flow and downstream pressure.
    5. Additive white Gaussian sensor noise (no sensor drift, stuck values, or
       missing timestamps).
    """
    if duration_hours <= 0:
        raise ValueError("duration_hours must be positive")
    if dt_seconds <= 0:
        raise ValueError("dt_seconds must be positive")

    rng = random.Random(seed)
    total_steps = int((duration_hours * 3600) / dt_seconds)
    start_time = datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)

    # Hydraulic constants chosen for ~100 L/s nominal flow and ~40 bar inlet pressure.
    friction_coeff = 0.0005  # at 100 L/s -> 5.0 bar friction drop
    transit_lag_steps = 2

    # Schedule non-overlapping non-leak operational changes and leak events.
    margin_steps = max(6, int(60 / dt_seconds))
    min_op_steps = max(12, int(600 / dt_seconds))
    max_op_steps = max(min_op_steps, int(2400 / dt_seconds))
    min_leak_steps = max(12, int(300 / dt_seconds))
    max_leak_steps = max(min_leak_steps, int(1800 / dt_seconds))

    occupied: list[tuple[int, int]] = []

    pump_intervals = _non_overlapping_intervals(
        rng, total_steps, num_pump_changes, min_op_steps, max_op_steps, margin_steps, occupied
    )
    occupied.extend(pump_intervals)

    demand_intervals = _non_overlapping_intervals(
        rng, total_steps, num_demand_changes, min_op_steps, max_op_steps, margin_steps, occupied
    )
    occupied.extend(demand_intervals)

    leak_intervals = _non_overlapping_intervals(
        rng, total_steps, num_leaks, min_leak_steps, max_leak_steps, margin_steps, occupied
    )

    op_events: list[OperationalEvent] = []
    for s, e in pump_intervals:
        delta = rng.choice([-1, 1]) * rng.uniform(8.0, 18.0)
        op_events.append(OperationalEvent(s, e, "pump_change", delta))
    for s, e in demand_intervals:
        delta = rng.choice([-1, 1]) * rng.uniform(6.0, 15.0)
        op_events.append(OperationalEvent(s, e, "demand_change", delta))

    leak_size_specs = [
        ("leak_small", 1.5, 3.5),
        ("leak_medium", 4.5, 8.5),
        ("leak_large", 10.0, 18.0),
    ]
    leak_events: list[LeakEvent] = []
    for idx, (s, e) in enumerate(leak_intervals):
        size_label, low_rate, high_rate = leak_size_specs[idx % len(leak_size_specs)]
        rate = rng.uniform(low_rate, high_rate)
        pos = rng.uniform(0.2, 0.8)
        leak_events.append(LeakEvent(s, e, size_label, rate, pos))

    # Pre-compute trajectories so pump/demand changes propagate with transit lag.
    source_flow_history: list[float] = []
    demand_history: list[float] = []
    readings: list[Reading] = []

    smooth_walk = 0.0
    for step in range(total_steps):
        ts = start_time + timedelta(seconds=step * dt_seconds)
        hours = (step * dt_seconds) / 3600.0

        # Slow daily operational cycle + smooth correlated variation (AR-1 random walk).
        diurnal = 5.0 * math.sin(2.0 * math.pi * hours / 24.0)
        smooth_walk = 0.96 * smooth_walk + rng.gauss(0.0, 0.25)

        pump_offset = 0.0
        demand_offset = 0.0
        active_event = "normal"

        for op in op_events:
            if op.start_step <= step < op.end_step:
                # Ramp in over 2 steps to avoid unphysical instantaneous jumps.
                ramp = min(1.0, (step - op.start_step + 1) / 2.0)
                if op.kind == "pump_change":
                    pump_offset += op.delta_flow * ramp
                    active_event = "pump_change"
                else:
                    demand_offset += op.delta_flow * ramp
                    active_event = "demand_change"

        active_leak: LeakEvent | None = None
        for lk in leak_events:
            if lk.start_step <= step < lk.end_step:
                active_leak = lk
                active_event = lk.size_label
                break

        source_flow = base_flow + diurnal + smooth_walk + pump_offset
        source_flow_history.append(source_flow)
        demand_history.append(demand_offset)

        lagged_idx = max(0, step - transit_lag_steps)
        # Pump changes hit inlet immediately and reach outlet after transit lag;
        # demand changes hit outlet immediately and inlet compensates after lag.
        true_inlet_flow = source_flow + demand_history[lagged_idx]
        true_outlet_flow = source_flow_history[lagged_idx] + demand_offset

        leak_rate = 0.0
        is_leak = 0
        leak_pressure_drop_in = 0.0
        leak_pressure_drop_out = 0.0
        if active_leak is not None:
            is_leak = 1
            leak_rate = active_leak.leak_rate
            # Leak draws a small amount of extra inflow and reduces outflow noticeably.
            inlet_pull = 0.15 * leak_rate
            true_inlet_flow += inlet_pull
            true_outlet_flow -= 0.85 * leak_rate
            # Leak reduces pressure along the pipe, stronger near/downstream of the leak.
            leak_pressure_drop_in = 0.08 * leak_rate * (1.0 - 0.5 * active_leak.position_fraction)
            leak_pressure_drop_out = 0.18 * leak_rate * (0.5 + 0.5 * active_leak.position_fraction)

        # Pressure model: pump shifts inlet pressure; friction scales with Q^2.
        pump_pressure_shift = 0.06 * pump_offset
        demand_pressure_shift = -0.04 * demand_offset
        true_inlet_pressure = base_inlet_pressure + pump_pressure_shift - leak_pressure_drop_in
        avg_flow = max(0.0, 0.5 * (true_inlet_flow + true_outlet_flow))
        friction_drop = friction_coeff * (avg_flow ** 2)
        true_outlet_pressure = (
            true_inlet_pressure - friction_drop + demand_pressure_shift - leak_pressure_drop_out
        )

        # Add realistic independent sensor noise.
        measured_inlet_flow = true_inlet_flow + rng.gauss(0.0, 0.45)
        measured_outlet_flow = true_outlet_flow + rng.gauss(0.0, 0.45)
        measured_inlet_pressure = true_inlet_pressure + rng.gauss(0.0, 0.04)
        measured_outlet_pressure = true_outlet_pressure + rng.gauss(0.0, 0.04)

        readings.append(
            Reading(
                timestamp=ts.isoformat(),
                step=step,
                inlet_flow=round(measured_inlet_flow, 4),
                outlet_flow=round(measured_outlet_flow, 4),
                inlet_pressure=round(measured_inlet_pressure, 4),
                outlet_pressure=round(measured_outlet_pressure, 4),
                is_leak=is_leak,
                leak_rate=round(leak_rate, 4),
                event_type=active_event,
            )
        )

    return readings


def save_readings_csv(readings: list[Reading], output_path: Path) -> None:
    """Write simulated readings to a CSV file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "timestamp",
        "step",
        "inlet_flow",
        "outlet_flow",
        "inlet_pressure",
        "outlet_pressure",
        "is_leak",
        "leak_rate",
        "event_type",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in readings:
            writer.writerow(asdict(row))


def summarize_readings(readings: list[Reading]) -> dict[str, object]:
    """Compute basic summary statistics for a simulation run."""
    total = len(readings)
    leak_rows = [r for r in readings if r.is_leak == 1]
    event_counts: dict[str, int] = {}
    for r in readings:
        event_counts[r.event_type] = event_counts.get(r.event_type, 0) + 1

    normal_diffs = [r.inlet_flow - r.outlet_flow for r in readings if r.is_leak == 0]
    leak_diffs = [r.inlet_flow - r.outlet_flow for r in leak_rows]

    return {
        "total_rows": total,
        "leak_rows": len(leak_rows),
        "leak_fraction": round(len(leak_rows) / total, 4) if total else 0.0,
        "event_counts": event_counts,
        "mean_flow_diff_no_leak": round(sum(normal_diffs) / len(normal_diffs), 4) if normal_diffs else 0.0,
        "mean_flow_diff_leak": round(sum(leak_diffs) / len(leak_diffs), 4) if leak_diffs else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulate pipeline flow and pressure readings.")
    parser.add_argument("--hours", type=float, default=24.0, help="Simulation duration in hours.")
    parser.add_argument("--dt", type=int, default=10, help="Sampling interval in seconds.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument("--leaks", type=int, default=6, help="Number of leak events to inject.")
    parser.add_argument("--out", type=Path, default=Path("data/sim_run.csv"), help="Output CSV path.")
    args = parser.parse_args()

    readings = simulate_pipeline(
        duration_hours=args.hours,
        dt_seconds=args.dt,
        seed=args.seed,
        num_leaks=args.leaks,
    )
    save_readings_csv(readings, args.out)
    summary = summarize_readings(readings)
    print(f"Wrote {summary['total_rows']} rows to {args.out}")
    print(f"Leak rows: {summary['leak_rows']} ({summary['leak_fraction']:.2%})")
    print(f"Event counts: {summary['event_counts']}")
    print(f"Mean (inlet - outlet) flow [no leak]: {summary['mean_flow_diff_no_leak']} L/s")
    print(f"Mean (inlet - outlet) flow [leak]:    {summary['mean_flow_diff_leak']} L/s")


if __name__ == "__main__":
    main()
