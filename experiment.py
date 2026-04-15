# experiment.py
"""
Eksperyment: Reprodukcja płciowa vs bezpłciowa w środowisku ze skokami.

Uruchomienie:
    python experiment.py

Wyniki zapisywane do: results/
"""

import os
import numpy as np
import matplotlib.pyplot as plt

import config
from population import Population
from mutation import IsotropicMutation
from selection import TwoStageSelection
from reproduction import AsexualReproduction
from sexual_reproduction import SexualReproduction
from shock_environment import ShockEnvironment
from main import run_simulation

# ---------------------------------------------------------------------------
# Parametry eksperymentu
# ---------------------------------------------------------------------------

N_REPLICATES   = 20
SHOCK_MAG      = 0.5
SHOCK_INTERVAL = 20
MAX_GEN        = config.max_generations
RESULTS_DIR    = "results"

os.makedirs(RESULTS_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Funkcja pomocnicza: jeden przebieg
# ---------------------------------------------------------------------------

def single_run(reproduction_strategy, seed: int):
    np.random.seed(seed)
    env = ShockEnvironment(
        alpha_init=config.alpha0.copy(),
        shock_magnitude=SHOCK_MAG,
        shock_interval=SHOCK_INTERVAL,
    )
    pop = Population(
        size=config.N,
        n_dim=config.n,
        init_scale=config.init_scale,
        alpha_init=config.alpha0,
    )
    selection = TwoStageSelection(
        sigma=config.sigma,
        threshold=config.threshold,
        N=config.N,
    )
    mutation = IsotropicMutation(mu=config.mu, mu_c=config.mu_c, xi=config.xi)

    stats = run_simulation(
        population=pop,
        environment=env,
        selection_strategy=selection,
        reproduction_strategy=reproduction_strategy,
        mutation_strategy=mutation,
        max_generations=MAX_GEN,
        frames_dir=None,
        verbose=False,
    )
    return stats


# ---------------------------------------------------------------------------
# Zbieranie replik
# ---------------------------------------------------------------------------

def collect_replicates(label: str, use_sexual: bool):
    print(f"\n--- {label} ({N_REPLICATES} replik) ---")
    all_fitness  = []
    all_lag      = []
    extinct_gens = []

    for i in range(N_REPLICATES):
        repro = SexualReproduction() if use_sexual else AsexualReproduction()
        stats = single_run(repro, seed=i)

        # Wypełniamy NaN po wymarciu żeby wyrównać długość tablic
        fitness = np.full(MAX_GEN, np.nan)
        lag     = np.full(MAX_GEN, np.nan)

        gens = stats.generations
        fitness[gens] = stats.mean_fitnesses
        lag[gens]     = stats.distances_from_optimum

        all_fitness.append(fitness)
        all_lag.append(lag)

        if not stats.survived():
            extinct_gens.append(stats.extinct_at)
            marker = f"❌ wymarła w gen. {stats.extinct_at}"
        else:
            marker = f"✅ przeżyła | końc. fitness={stats.final_mean_fitness():.3f}"
        print(f"  Replika {i+1:2d}: {marker}")

    survival_rate = (N_REPLICATES - len(extinct_gens)) / N_REPLICATES * 100
    print(f"  Przeżywalność: {survival_rate:.0f}%  ({N_REPLICATES - len(extinct_gens)}/{N_REPLICATES})")

    return {
        "label":         label,
        "fitness":       np.array(all_fitness),   # (N_REPLICATES, MAX_GEN)
        "lag":           np.array(all_lag),
        "extinct_gens":  extinct_gens,
        "survival_rate": survival_rate,
    }


# ---------------------------------------------------------------------------
# Wizualizacja
# ---------------------------------------------------------------------------

def plot_comparison(asex: dict, sex: dict):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    gen = np.arange(MAX_GEN)

    for ax, key, ylabel, title in [
        (axes[0], "fitness", "Mean fitness",     "Mean fitness over time"),
        (axes[1], "lag",     "Distance from optimum","Lag (distance from optimum)"),
    ]:
        for data, color, ls in [(asex, "steelblue", "--"), (sex, "tomato", "-")]:
            mat = data[key]
            mean = np.nanmean(mat, axis=0)
            std  = np.nanstd(mat, axis=0)
            survived_mask = ~np.isnan(mean)
            label = f"{data['label']} (survival.: {data['survival_rate']:.0f}%)"
            ax.plot(gen[survived_mask], mean[survived_mask],
                    color=color, ls=ls, lw=2, label=label)
            ax.fill_between(gen[survived_mask],
                            mean[survived_mask] - std[survived_mask],
                            mean[survived_mask] + std[survived_mask],
                            color=color, alpha=0.2)
        ax.set_xlabel("Generation")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)

    fig.suptitle(
        f"Sexual vs Asexual Reproduction | ShockEnv (mag={SHOCK_MAG}, every {SHOCK_INTERVAL} gen.) | "
        f"n={N_REPLICATES} replicates",
        fontsize=11
    )
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, "comparison.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"\nPlot saved: {path}")


def plot_extinction(asex: dict, sex: dict):
    """Histogram pokoleń wymierania."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, data, color in [(axes[0], asex, "steelblue"), (axes[1], sex, "tomato")]:
        if data["extinct_gens"]:
            ax.hist(data["extinct_gens"], bins=range(0, MAX_GEN + 10, 10),
                    color=color, edgecolor="white", alpha=0.8)
        ax.set_title(f"{data['label']}\n(extinct: {len(data['extinct_gens'])}/{N_REPLICATES})")
        ax.set_xlabel("Extinction generation")
        ax.set_ylabel("Number of replicates")
        ax.set_xlim(0, MAX_GEN)
        ax.grid(True, alpha=0.3)
    fig.suptitle("Distribution of extinction generations", fontsize=11)
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, "extinction.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Plot saved: {path}")


# ---------------------------------------------------------------------------
# Główna funkcja
# ---------------------------------------------------------------------------

def main():
    print(f"Experiment: shock_magnitude={SHOCK_MAG}, shock_interval={SHOCK_INTERVAL}")
    print(f"Number of replicates: {N_REPLICATES}, generations: {MAX_GEN}")

    asex = collect_replicates("Asexual + Shock", use_sexual=False)
    sex  = collect_replicates("Sexual + Shock",  use_sexual=True)

    # Podsumowanie liczbowe
    print("\n=== SUMMARY ===")
    for data in [asex, sex]:
        surviving = data["fitness"][np.array([i not in range(len(data["extinct_gens"]))
                                               for i in range(N_REPLICATES)])]
        # średnie końcowe fitness (tylko przeżywające replikaty)
        final = []
        for row in data["fitness"]:
            last = row[~np.isnan(row)]
            if len(last):
                final.append(last[-1])
        print(f"{data['label']:25s} | survival rate: {data['survival_rate']:5.1f}% | "
              f"mean final fitness: {np.mean(final):.3f} ± {np.std(final):.3f}")

    plot_comparison(asex, sex)
    plot_extinction(asex, sex)


if __name__ == "__main__":
    main()
