# sexual_reproduction.py

import numpy as np
from strategies import ReproductionStrategy
from individual import Individual


class SexualReproduction(ReproductionStrategy):
    """
    Reprodukcja płciowa z uniform crossover:
    Dla każdego potomka losujemy dwóch różnych rodziców spośród ocalałych.
    Każda cecha fenotypu jest niezależnie dziedziczona od jednego z rodziców
    z równym prawdopodobieństwem p=0.5.

    Reszta pętli (mutacja, selekcja, środowisko) identyczna jak w baseline.
    """

    def __init__(self):
        self._last_counts: np.ndarray = np.array([])

    def reproduce(self, survivors: list, target_size: int) -> list:
        if not survivors:
            self._last_counts = np.array([])
            return []

        n = len(survivors)
        usage = np.zeros(n, dtype=int)
        offspring = []

        for _ in range(target_size):
            if n >= 2:
                i1, i2 = np.random.choice(n, size=2, replace=False)
            else:
                # tylko jeden ocalały – klonujemy (brak wyboru)
                i1 = i2 = 0

            p1 = survivors[i1].get_phenotype()
            p2 = survivors[i2].get_phenotype()

            # Uniform crossover: każda cecha niezależnie od rodzica 1 lub 2
            mask = np.random.rand(len(p1)) < 0.5
            child_phenotype = np.where(mask, p1, p2)

            usage[i1] += 1
            usage[i2] += 1
            offspring.append(Individual(child_phenotype.copy()))

        self._last_counts = usage
        return offspring

    def get_reproduction_stats(self) -> dict:
        """
        Zwraca statystyki z ostatniego reproduce():
          n_parents        – ilu osobników miało ≥1 potomka
          median_offspring – mediana użyć wśród aktywnych rodziców
          max_offspring    – maksymalna liczba użyć jednego osobnika
        """
        if len(self._last_counts) == 0:
            return {'n_parents': 0, 'median_offspring': 0.0, 'max_offspring': 0}
        active = self._last_counts[self._last_counts > 0]
        return {
            'n_parents':        int(len(active)),
            'median_offspring': float(np.median(active)) if len(active) else 0.0,
            'max_offspring':    int(self._last_counts.max()),
        }

