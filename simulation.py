from __future__ import annotations

from dataclasses import dataclass, field
from itertools import pairwise
import random
from typing import Callable, Iterable, Sequence


AllocationRule = list[float]
History = list["RoundRecord"]


@dataclass(slots=True)
class RoundRecord:
    allocation_rule: AllocationRule
    values: list[float]
    bid_probabilities: list[float]
    realized_bids: list[int]
    allocated_users: list[bool]
    payments: list[float]
    welfare: float


@dataclass(slots=True)
class SimulationState:
    rounds: History = field(default_factory=list)
    total_welfare: float = 0.0

    @property
    def average_welfare(self) -> float:
        if not self.rounds:
            return 0.0
        return self.total_welfare / len(self.rounds)

    @property
    def allocation_rules(self) -> list[AllocationRule]:
        return [round_record.allocation_rule for round_record in self.rounds]

    def record_round(self, round_record: RoundRecord) -> None:
        self.rounds.append(round_record)
        self.total_welfare += round_record.welfare


def clamp(value: float, lower: float = 0.0, upper: float = 1.0) -> float:
    return max(lower, min(upper, value))


def ensure_allocation_rule(rule: Sequence[float]) -> AllocationRule:
    normalized = [clamp(float(entry)) for entry in rule]
    if any(left > right for left, right in pairwise(normalized)):
        raise ValueError("Allocation rules must be monotonically non-decreasing.")
    return normalized


def post(
    history: History,
    *,
    num_points: int,
    mechanism: str | None = None,
) -> AllocationRule:
    """
    Placeholder posting rule.

    Later, this function can branch on `mechanism` and infer a new allocation
    rule from `history`. For now it returns a valid monotone allocation rule.
    """
    if num_points <= 0:
        raise ValueError("num_points must be positive.")

    if not history:
        base_rule = [(index + 1) / num_points for index in range(num_points)]
        return ensure_allocation_rule(base_rule)

    averaged = [
        sum(previous_rule[index] for previous_rule in (r.allocation_rule for r in history))
        / len(history)
        for index in range(num_points)
    ]
    return ensure_allocation_rule(averaged)


def myerson_payment(
    value: float,
    allocation_rule: Sequence[float],
    *,
    value_grid: Sequence[float] | None = None,
) -> float:
    """
    Approximate Myerson payment:

    p(v) = v * x(v) - integral_0^v x(z) dz

    The integral is approximated on a grid, which lets us use any monotone
    allocation rule supplied as a discrete array.
    """
    if value < 0:
        raise ValueError("value must be non-negative.")

    rule = ensure_allocation_rule(allocation_rule)
    if value_grid is None:
        if len(rule) == 1:
            value_grid = [0.0]
        else:
            step = value / (len(rule) - 1) if value > 0 else 0.0
            value_grid = [index * step for index in range(len(rule))]

    if len(value_grid) != len(rule):
        raise ValueError("value_grid and allocation_rule must have the same length.")

    x_of_v = interpolate(value, value_grid, rule)
    integral = integrate_piecewise(value, value_grid, rule)
    return max(0.0, value * x_of_v - integral)


def interpolate(x: float, xs: Sequence[float], ys: Sequence[float]) -> float:
    if not xs:
        raise ValueError("Interpolation grid cannot be empty.")
    if len(xs) != len(ys):
        raise ValueError("Interpolation inputs must have the same length.")
    if len(xs) == 1:
        return float(ys[0])

    if x <= xs[0]:
        return float(ys[0])
    if x >= xs[-1]:
        return float(ys[-1])

    for left_index in range(len(xs) - 1):
        x0, x1 = xs[left_index], xs[left_index + 1]
        if x0 <= x <= x1:
            y0, y1 = ys[left_index], ys[left_index + 1]
            if x1 == x0:
                return float(y1)
            weight = (x - x0) / (x1 - x0)
            return float(y0 + weight * (y1 - y0))

    return float(ys[-1])


def integrate_piecewise(upper_bound: float, xs: Sequence[float], ys: Sequence[float]) -> float:
    if upper_bound <= 0 or len(xs) <= 1:
        return 0.0

    area = 0.0
    clipped_upper = min(upper_bound, xs[-1])
    for index in range(len(xs) - 1):
        x0, x1 = xs[index], xs[index + 1]
        if clipped_upper <= x0:
            break

        segment_upper = min(clipped_upper, x1)
        if segment_upper <= x0:
            continue

        y0 = interpolate(x0, xs, ys)
        y1 = interpolate(segment_upper, xs, ys)
        area += 0.5 * (y0 + y1) * (segment_upper - x0)

    if upper_bound > xs[-1]:
        area += ys[-1] * (upper_bound - xs[-1])

    return area


def quantal_response(signal: float, rng: random.Random | None = None) -> float:
    """
    Placeholder for quantal response.

    Takes a float and returns a random float in [0, 1]. We bias it slightly
    toward the input signal so that the scaffold has a plausible behavior.
    """
    generator = rng or random
    noisy_signal = 0.5 * clamp(signal) + 0.5 * generator.random()
    return clamp(noisy_signal)


def run_round(
    state: SimulationState,
    *,
    n: int,
    k: int,
    distribution_sampler: Callable[[], float],
    mechanism: str | None = None,
    rng: random.Random | None = None,
) -> RoundRecord:
    if n <= 0:
        raise ValueError("n must be positive.")
    if k < 0:
        raise ValueError("k must be non-negative.")

    generator = rng or random.Random()
    values = [float(distribution_sampler()) for _ in range(n)]
    allocation_rule = post(state.rounds, num_points=n, mechanism=mechanism)

    bid_probabilities = [
        quantal_response(interpolate(value, value_grid_for_rule(n), allocation_rule), generator)
        for value in values
    ]

    realized_bids: list[int] = []
    allocated_users: list[bool] = []
    goods_remaining = k
    welfare = 0.0

    for value, buy_probability in zip(values, bid_probabilities):
        bid_realized = 1 if generator.random() < buy_probability else 0
        realized_bids.append(bid_realized)

        allocated = bid_realized == 1 and goods_remaining > 0
        allocated_users.append(allocated)
        if allocated:
            goods_remaining -= 1
            welfare += value

    payments = [
        myerson_payment(value, allocation_rule, value_grid=value_grid_for_rule(n))
        if allocated
        else 0.0
        for value, allocated in zip(values, allocated_users)
    ]

    round_record = RoundRecord(
        allocation_rule=allocation_rule,
        values=values,
        bid_probabilities=bid_probabilities,
        realized_bids=realized_bids,
        allocated_users=allocated_users,
        payments=payments,
        welfare=welfare,
    )
    state.record_round(round_record)
    return round_record


def welfare_summary(state: SimulationState) -> dict[str, float]:
    latest = state.rounds[-1].welfare if state.rounds else 0.0
    return {
        "latest_round_welfare": latest,
        "average_welfare": state.average_welfare,
        "total_welfare": state.total_welfare,
    }


def variation(allocation_rules: Iterable[Sequence[float]]) -> float:
    """
    Simple convergence diagnostic based on average L1 change between
    consecutive allocation rules.
    """
    rules = [ensure_allocation_rule(rule) for rule in allocation_rules]
    if len(rules) < 2:
        return 0.0

    total_change = 0.0
    transitions = 0
    for previous, current in pairwise(rules):
        if len(previous) != len(current):
            raise ValueError("All allocation rules must have the same length.")
        total_change += sum(abs(left - right) for left, right in zip(previous, current))
        transitions += 1

    return total_change / transitions


def value_grid_for_rule(num_points: int) -> list[float]:
    if num_points <= 1:
        return [0.0]
    return [index / (num_points - 1) for index in range(num_points)]
