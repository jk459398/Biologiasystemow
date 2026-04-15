# shock_environment.py

import numpy as np
from strategies import EnvironmentDynamics


class ShockEnvironment(EnvironmentDynamics):
    """
    Środowisko ze skokowymi zmianami optimum co shock_interval pokoleń.
    Między szokami optimum stoi w miejscu (brak dryfu).

        alpha(t) = alpha(t-1)                          jeśli t % shock_interval != 0
        alpha(t) = alpha(t-1) + shock_magnitude * u   jeśli t % shock_interval == 0

    gdzie u to losowy jednostkowy wektor w n-wymiarowej przestrzeni fenotypowej.

    Parametry:
        alpha_init      – początkowy optymalny fenotyp
        shock_magnitude – rozmiar skoku (euklidesowa norma przesunięcia)
        shock_interval  – co ile pokoleń następuje skok
    """

    def __init__(self, alpha_init: np.ndarray, shock_magnitude: float, shock_interval: int):
        self.alpha = np.array(alpha_init, dtype=float)
        self.shock_magnitude = float(shock_magnitude)
        self.shock_interval = int(shock_interval)
        self._generation = 0

    def update(self) -> None:
        self._generation += 1
        if self._generation % self.shock_interval == 0:
            n = len(self.alpha)
            direction = np.random.randn(n)
            direction /= np.linalg.norm(direction)          # jednostkowy wektor
            self.alpha = self.alpha + self.shock_magnitude * direction

    def get_optimal_phenotype(self) -> np.ndarray:
        return self.alpha.copy()

    def next_shock_in(self) -> int:
        """Ile pokoleń pozostało do następnego szoku."""
        return self.shock_interval - (self._generation % self.shock_interval)
