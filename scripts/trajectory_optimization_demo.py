"""Move one unit-inertia joint by 1 rad in 1 s, starting and ending at rest.

Run with: uv run --frozen --with scipy python scripts/trajectory_optimization_demo.py
"""

import numpy as np
from scipy.optimize import minimize


def rollout(torque: np.ndarray) -> np.ndarray:
    """Integrate constant torque exactly over each interval."""
    dt = 1.0 / len(torque)
    q, v = 0.0, 0.0
    states = [(q, v)]
    for tau in torque:
        q += dt * v + 0.5 * dt**2 * tau
        v += dt * tau
        states.append((q, v))
    return np.array(states)


def main() -> None:
    steps = 4
    goal = np.array([1.0, 0.0])
    print("Cubic: q(t) = 3t² - 2t³, peak torque = 6 N·m")
    for limit in (np.inf, 4.5):
        result = minimize(
            fun=lambda tau: np.sum(tau**2) / steps,
            x0=np.zeros(steps),
            method="SLSQP",
            bounds=[(-limit, limit)] * steps,
            constraints={"type": "eq", "fun": lambda tau: rollout(tau)[-1] - goal},
        )
        if not result.success:
            raise RuntimeError(result.message)
        torque = result.x
        states = rollout(torque)
        print(f"\nTorque limit = {limit} N·m, cost = {result.fun:.2f}")
        print("torque  ", torque.round(3))
        print("position", states[:, 0].round(4))
        print("velocity", states[:, 1].round(4))
        print("terminal error", np.linalg.norm(states[-1] - goal))


if __name__ == "__main__":
    main()
