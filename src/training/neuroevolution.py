"""
Elitist genetic algorithm for the HyperNEAT-inspired prototype.

Two mechanisms guard against overfitting during evolution:

1. Dynamic seed rotation. Every generation draws a fresh seed (derived
   reproducibly from the run seed and the generation number) and uses it to
   sample the training and validation windows that generation is scored on.
   All candidates of one generation see exactly the same windows, so their
   fitness values are directly comparable, while the windows change from one
   generation to the next, so no genome can specialise on a fixed subset.

2. Overfitting penalty. When a validation loader is available, fitness is

       fitness = train_acc - overfit_penalty * max(0, train_acc - val_acc)

   The term in max(...) is the generalisation gap. With overfit_penalty = 0
   fitness is plain training accuracy; with overfit_penalty = 1 it equals
   validation accuracy whenever the genome overfits.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset


# ---------------------------------------------------------------------------
# Data sampling and scoring
# ---------------------------------------------------------------------------

def generation_seed(base_seed: int, generation_idx: int, rotate: bool = True) -> int:
    """Seed used to sample the windows of one generation.

    With rotation, SeedSequence mixes (base_seed, generation_idx) into a
    well-spread 32-bit seed, so consecutive generations get unrelated samples
    and the whole run is still reproducible. Without rotation every generation
    reuses the same seed (and therefore the same windows).
    """
    if not rotate:
        return int(base_seed)
    return int(np.random.SeedSequence([int(base_seed), int(generation_idx)]).generate_state(1)[0])


def sample_batches(
    loader: Optional[DataLoader],
    num_batches: Optional[int],
    seed: int,
    device: torch.device,
) -> List[tuple]:
    """Draw ``num_batches`` batches of windows from ``loader.dataset`` using ``seed``.

    Sampling is without replacement. ``num_batches=None`` uses the whole
    dataset. The batches are moved to ``device`` once, so every candidate of a
    generation is scored on identical tensors without re-reading data.
    """
    if loader is None:
        return []
    dataset = loader.dataset
    total = len(dataset)
    batch_size = loader.batch_size or 32
    if num_batches is None:
        indices = np.arange(total)
    else:
        count = min(total, int(num_batches) * batch_size)
        indices = np.sort(np.random.default_rng(seed).choice(total, size=count, replace=False))

    sampled = DataLoader(Subset(dataset, indices.tolist()), batch_size=batch_size, shuffle=False, num_workers=0)
    return [(batch["x"].to(device), batch["y"].to(device)) for batch in sampled]


def _accuracy(model, batches: List[tuple]) -> float:
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in batches:
            pred = model(x).argmax(dim=1)
            correct += int((pred == y).sum().item())
            total += int(y.numel())
    return float(correct / total) if total > 0 else 0.0


def score_genome(
    model,
    genome: Dict[str, torch.Tensor],
    train_batches: List[tuple],
    val_batches: List[tuple],
    overfit_penalty: float,
) -> Dict[str, Optional[float]]:
    """Load ``genome`` into ``model`` and compute its fitness components."""
    model.set_genome(genome)
    model.eval()
    train_acc = _accuracy(model, train_batches)

    if val_batches and overfit_penalty > 0:
        val_acc = _accuracy(model, val_batches)
        gap = max(0.0, train_acc - val_acc)
        fitness = train_acc - overfit_penalty * gap
    else:
        val_acc, gap, fitness = None, None, train_acc

    return {"fitness": fitness, "train_acc": train_acc, "val_acc": val_acc, "gap": gap}


# ---------------------------------------------------------------------------
# Variation operators
# ---------------------------------------------------------------------------

def _clone_genome(genome: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {key: value.clone() for key, value in genome.items()}


def _mutate_genome(genome: Dict[str, torch.Tensor], mutation_std: float, generator: torch.Generator) -> Dict[str, torch.Tensor]:
    mutated = {}
    for key, value in genome.items():
        noise = torch.randn(value.shape, generator=generator, dtype=value.dtype) * mutation_std
        mutated[key] = value + noise
    return mutated


def _crossover_genome(genome_a: Dict[str, torch.Tensor], genome_b: Dict[str, torch.Tensor], generator: torch.Generator) -> Dict[str, torch.Tensor]:
    child = {}
    for key in genome_a:
        mix = torch.rand(genome_a[key].shape, generator=generator, dtype=genome_a[key].dtype)
        child[key] = torch.where(mix > 0.5, genome_a[key], genome_b[key])
    return child


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def evolve_model(
    model,
    train_loader,
    device: torch.device,
    training_cfg: Dict[str, Any],
    seed: int,
    val_loader: Optional[DataLoader] = None,
) -> tuple[list[float], Dict[str, Any]]:
    """Evolve the model's genome; returns (best fitness per generation, summary dict).

    Config keys (``training.neuroevolution``):
        population_size, generations, elite_fraction, mutation_std, crossover_rate,
        eval_batches     training batches per generation (None = whole training set)
        val_batches      validation batches per generation (None = whole validation set)
        seed_rotation    re-sample the scoring windows every generation (default True)
        overfit_penalty  weight of the generalisation-gap penalty (default 0.5; 0 disables)
    """
    evolution_cfg = training_cfg.get("neuroevolution", {})
    population_size = int(evolution_cfg.get("population_size", 18))
    generations = int(evolution_cfg.get("generations", 12))
    elite_fraction = float(evolution_cfg.get("elite_fraction", 0.25))
    mutation_std = float(evolution_cfg.get("mutation_std", 0.12))
    crossover_rate = float(evolution_cfg.get("crossover_rate", 0.35))
    eval_batches = evolution_cfg.get("eval_batches")
    eval_batches = int(eval_batches) if eval_batches is not None else None
    val_batches_cfg = evolution_cfg.get("val_batches", eval_batches)
    val_batches_cfg = int(val_batches_cfg) if val_batches_cfg is not None else None
    seed_rotation = bool(evolution_cfg.get("seed_rotation", True))
    overfit_penalty = float(evolution_cfg.get("overfit_penalty", 0.5))

    if population_size < 2:
        raise ValueError("neuroevolution.population_size must be at least 2")
    if generations < 1:
        raise ValueError("neuroevolution.generations must be at least 1")
    if overfit_penalty < 0:
        raise ValueError("neuroevolution.overfit_penalty must be >= 0")

    penalty_active = overfit_penalty > 0 and val_loader is not None and len(val_loader.dataset) > 0
    if overfit_penalty > 0 and not penalty_active:
        print("Note: no validation data available; overfitting penalty disabled (fitness = training accuracy).")

    elite_count = max(1, int(math.ceil(population_size * elite_fraction)))
    rng = torch.Generator(device="cpu")
    rng.manual_seed(int(seed))

    model.to(device)
    base_genome = model.clone_genome()
    population: List[Dict[str, torch.Tensor]] = [_clone_genome(base_genome)]
    for _ in range(population_size - 1):
        population.append(_mutate_genome(base_genome, mutation_std, rng))

    history = {
        "best_fitness": [], "avg_fitness": [],
        "best_train_acc": [], "best_val_acc": [], "best_gap": [],
        "generation_seeds": [],
    }
    best_genome = _clone_genome(base_genome)
    best_fitness = float("-inf")
    best_scores: Dict[str, Optional[float]] = {}
    best_generation = 0

    for generation_idx in range(generations):
        gen_seed = generation_seed(seed, generation_idx, rotate=seed_rotation)
        train_batches = sample_batches(train_loader, eval_batches, gen_seed, device)
        # +1 keeps the validation sample independent of the training sample's RNG stream.
        val_batches = sample_batches(val_loader, val_batches_cfg, gen_seed + 1, device) if penalty_active else []

        scored = []
        for genome in population:
            scores = score_genome(model, genome, train_batches, val_batches, overfit_penalty if penalty_active else 0.0)
            scored.append((scores, genome))
        scored.sort(key=lambda item: item[0]["fitness"], reverse=True)

        top = scored[0][0]
        generation_avg = float(sum(s["fitness"] for s, _ in scored) / len(scored))
        history["best_fitness"].append(float(top["fitness"]))
        history["avg_fitness"].append(generation_avg)
        history["best_train_acc"].append(float(top["train_acc"]))
        history["best_val_acc"].append(top["val_acc"])
        history["best_gap"].append(top["gap"])
        history["generation_seeds"].append(gen_seed)

        message = (
            f"Generation {generation_idx + 1}/{generations} | seed={gen_seed} | "
            f"best_fitness={top['fitness']:.4f} | avg_fitness={generation_avg:.4f} | train_acc={top['train_acc']:.4f}"
        )
        if top["val_acc"] is not None:
            message += f" | val_acc={top['val_acc']:.4f} | gap={top['gap']:.4f}"
        print(message)

        if top["fitness"] > best_fitness:
            best_fitness = float(top["fitness"])
            best_genome = _clone_genome(scored[0][1])
            best_scores = dict(top)
            best_generation = generation_idx + 1

        elites = [_clone_genome(genome) for _, genome in scored[:elite_count]]
        next_population: List[Dict[str, torch.Tensor]] = elites[:]
        while len(next_population) < population_size:
            parent_a = elites[int(torch.randint(len(elites), (1,), generator=rng).item())]
            if len(elites) > 1 and float(torch.rand(1, generator=rng).item()) < crossover_rate:
                parent_b = elites[int(torch.randint(len(elites), (1,), generator=rng).item())]
                child = _crossover_genome(parent_a, parent_b, rng)
            else:
                child = _clone_genome(parent_a)
            next_population.append(_mutate_genome(child, mutation_std, rng))

        population = next_population

    model.set_genome(best_genome)
    model.to(device)
    return history["best_fitness"], {
        "algorithm": "hypernea_prototype_evolution",
        "population_size": population_size,
        "generations": generations,
        "elite_fraction": elite_fraction,
        "mutation_std": mutation_std,
        "crossover_rate": crossover_rate,
        "eval_batches": eval_batches,
        "val_batches": val_batches_cfg if penalty_active else None,
        "seed_rotation": seed_rotation,
        "overfit_penalty": overfit_penalty if penalty_active else 0.0,
        "fitness": "train_acc - overfit_penalty * max(0, train_acc - val_acc)" if penalty_active else "train_acc",
        "best_fitness": best_fitness,
        "best_generation": best_generation,
        "best_scores": best_scores,
        "avg_fitness_history": history["avg_fitness"],
        "best_train_acc_history": history["best_train_acc"],
        "best_val_acc_history": history["best_val_acc"],
        "best_gap_history": history["best_gap"],
        "generation_seeds": history["generation_seeds"],
    }
