import random

from simulation import SimulationState, run_round, variation, welfare_summary


def main() -> None:
    rng = random.Random(7)
    state = SimulationState()

    for _ in range(3):
        run_round(
            state,
            n=8,
            k=3,
            distribution_sampler=rng.random,
            mechanism="placeholder",
            rng=rng,
        )

    print(f"Rounds simulated: {len(state.rounds)}")
    print(f"Welfare summary: {welfare_summary(state)}")
    print(f"Variation: {variation(state.allocation_rules):.4f}")


if __name__ == "__main__":
    main()
