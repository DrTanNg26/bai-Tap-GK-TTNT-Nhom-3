import numpy as np
from src.core.base_problem import BaseProblem


class FMSoundProblem(BaseProblem):
    """Frequency Modulation (FM) Sound Wave Parameter Estimation (CEC 2011).
    Estimates 6 parameters theta = [a1, w1, a2, w2, a3, w3] in [-6.4, 6.35]^6.
    Target theta_0 = [1.0, 5.0, 1.5, 4.8, 2.0, 4.9], f(theta_0) = 0.0.
    """

    def __init__(self):
        lb = np.full(6, -6.4, dtype=np.float64)
        ub = np.full(6, 6.35, dtype=np.float64)
        super().__init__(name="FM_Sound_Waves", dimension=6, bounds=(lb, ub), bks=0.0)

        # Precompute target signal y0(t) for t = 0..100
        self.t = np.arange(0, 101, dtype=np.float64)
        self.theta_s = 2.0 * np.pi / 100.0
        target_theta = np.array([1.0, 5.0, 1.5, 4.8, 2.0, 4.9], dtype=np.float64)
        self.y0 = self._generate_wave(target_theta)

    def _generate_wave(self, theta: np.ndarray) -> np.ndarray:
        a1, w1, a2, w2, a3, w3 = theta
        tau = self.t * self.theta_s
        inner3 = a3 * np.sin(w3 * tau)
        inner2 = a2 * np.sin(w2 * tau + inner3)
        y = a1 * np.sin(w1 * tau + inner2)
        return y

    def _evaluate(self, theta: np.ndarray) -> float:
        theta = np.asarray(theta, dtype=np.float64)
        y = self._generate_wave(theta)
        return float(np.sum((y - self.y0)**2))
