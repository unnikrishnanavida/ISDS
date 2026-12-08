from __future__ import annotations

import random
from typing import Callable, Optional

import numpy as np
from tqdm import tqdm


class SBPSO:
    """Deterministic-capable SBPSO implementation.

    Defaults preserve the original fixed-coefficient behavior.  A local RNG,
    ordered universe, fitness cache, early stopping, and optional adaptive
    coefficients are added as explicit controls rather than hidden globals.
    """
    def __init__(self, particles_num, rules, fitness_function, velocities=None,
                 max_iter=100, c_1=1, c_2=1, c_3=1, c_4=1,
                 seed: Optional[int] = 42, early_stop_patience: int = 0,
                 adaptive: bool = False):
        if not rules:
            raise ValueError("SBPSO requires at least one rule")
        if int(particles_num) <= 0:
            raise ValueError("SBPSO requires at least one particle")
        if int(max_iter) < 0:
            raise ValueError("max_iter must be non-negative")
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)
        self.U = tuple(range(len(rules)))
        self.particles = self._random_subsets(particles_num)
        self.velocities = velocities
        self.fitness_function = fitness_function
        self.N = len(self.particles)
        self.max_iter = int(max_iter)
        self.rules = rules
        self.max_rule_len = max(len(rule.pattern) for rule in rules)
        self.c_1, self.c_2 = c_1, c_2
        self.c_3, self.c_4 = c_3 * self.N, c_4 * self.N
        self.adaptive = bool(adaptive)
        self.early_stop_patience = int(early_stop_patience)
        self.iter = 0
        self._stagnation = 0
        self.diversity_enabled = bool(adaptive)  # restart/mutation when stagnant
        self.gbest_value_hist = []
        self.p_bests = [set(p) for p in self.particles]
        self._fitness_cache = {}
        self.p_bests_values = self._fitness(self.particles)
        self.fits = list(self.p_bests_values)
        best_idx = self._best_index(self.particles, self.fits)
        self.g_best = set(self.particles[best_idx])
        self.g_best_value = self.p_bests_values[best_idx]
        self.update_bests()

    def _random_subsets(self, count):
        particles = []
        for _ in range(int(count)):
            k = self.rng.randint(1, len(self.U))
            particles.append(set(self.rng.sample(self.U, k)))
        return particles

    def _fitness(self, particles):
        values = []
        missing = []
        missing_idx = []
        for i, particle in enumerate(particles):
            key = tuple(sorted(particle))
            if key in self._fitness_cache:
                values.append(self._fitness_cache[key])
            else:
                values.append(None)
                missing.append(particle)
                missing_idx.append(i)
        if missing:
            computed = self.fitness_function(missing, self.rules, self.max_rule_len)
            for i, value, particle in zip(missing_idx, computed, missing):
                key = tuple(sorted(particle))
                self._fitness_cache[key] = float(value)
                values[i] = float(value)
        return values

    @staticmethod
    def _best_index(particles, values):
        return max(range(len(particles)), key=lambda i: (values[i], -len(particles[i]), tuple(sorted(particles[i]))))

    def _tournament(self, candidates, particle, count, k=5):
        if count <= 0 or not candidates:
            return set()
        candidates = tuple(sorted(candidates))
        selected = set()
        for _ in range(count):
            sampled = [self.rng.choice(candidates) for _ in range(min(k, len(candidates)))]
            best = max(sampled, key=lambda e: (self._fitness([particle | {e}])[0], -e))
            selected.add(("+", best))
        return selected

    def _adaptive_coefficients(self):
        """Phase-6 adaptive schedule (only active when self.adaptive=True).

        Early iterations emphasise exploration (cognitive c1 + random adds c3);
        later iterations emphasise exploitation (social c2 + removal c4).
        """
        progress = min(1.0, self.iter / max(1, self.max_iter))
        c1 = self.c_1 * (1.0 - 0.5 * progress)
        c2 = self.c_2 * (1.0 + 0.5 * progress)
        c3 = self.c_3 * (1.0 - 0.5 * progress)
        c4 = self.c_4 * (0.5 + 0.5 * progress)
        return c1, c2, c3, c4

    def _diversify(self):
        """Stagnation recovery: reinitialize non-best particles around g_best."""
        for i in range(self.N):
            if i == self._best_index(self.particles, self.fits):
                continue
            keep = self.rng.sample(self.U, self.rng.randint(1, len(self.U)))
            self.particles[i] = set(keep)
        self._stagnation = 0

    def move_particles(self):
        r1 = self.np_rng.random(self.N)
        r2 = self.np_rng.random(self.N)
        r3 = self.np_rng.random(self.N)
        r4 = self.np_rng.random(self.N)
        new_velocities = [set() for _ in range(self.N)]
        for idx, (p_best, particle) in enumerate(zip(self.p_bests, self.particles)):
            if self.adaptive:
                c1, c2, c3, c4 = self._adaptive_coefficients()
            else:
                c1, c2, c3, c4 = self.c_1, self.c_2, self.c_3, self.c_4
            add1 = sorted(p_best - particle)
            rem1 = sorted(particle - p_best)
            temp1 = [("+", x) for x in add1] + [("-", x) for x in rem1]
            n1 = max(0, min(len(temp1), int(len(temp1) * c1 * r1[idx])))
            if n1:
                new_velocities[idx].update(self.rng.sample(temp1, n1))

            add2 = sorted(self.g_best - particle)
            rem2 = sorted(particle - self.g_best)
            temp2 = [("+", x) for x in add2] + [("-", x) for x in rem2]
            n2 = max(0, min(len(temp2), int(len(temp2) * c2 * r2[idx])))
            if n2:
                new_velocities[idx].update(self.rng.sample(temp2, n2))

            ai = set(self.U) - (particle | p_best | self.g_best)
            n3 = int(c3 * r3[idx]) if ai else 0
            if n3:
                new_velocities[idx].update(self._tournament(ai, particle, n3))

            si = particle & p_best & self.g_best
            beta = int(c4 * r4[idx]) if si else 0
            if beta:
                n4 = min(len(si), self.rng.randint(0, beta))
                new_velocities[idx].update(("-", x) for x in self.rng.sample(sorted(si), n4))

        self.velocities = new_velocities
        for idx, velocity in enumerate(new_velocities):
            for op, item in sorted(velocity, key=lambda x: (x[0], x[1])):
                if op == "+":
                    self.particles[idx].add(item)
                elif op == "-":
                    self.particles[idx].discard(item)

    def update_bests(self):
        self.fits = self._fitness(self.particles)
        for i, value in enumerate(self.fits):
            if value > self.p_bests_values[i]:
                self.p_bests_values[i] = value
                self.p_bests[i] = set(self.particles[i])
        best_idx = self._best_index(self.particles, self.fits)
        candidate_value = self.fits[best_idx]
        if (candidate_value > self.g_best_value or
                (candidate_value == self.g_best_value and
                 (len(self.particles[best_idx]), tuple(sorted(self.particles[best_idx]))) <
                 (len(self.g_best), tuple(sorted(self.g_best))))):
            self.g_best_value = candidate_value
            self.g_best = set(self.particles[best_idx])

    def run(self):
        patience = 0
        best_before = self.g_best_value
        diversity_patience = max(5, self.max_iter // 5) if self.diversity_enabled else 0
        for iteration in tqdm(range(self.max_iter), desc="SBPSO", leave=False):
            self.iter = iteration
            self.move_particles()
            self.update_bests()
            self.gbest_value_hist.append(self.g_best_value)
            if self.g_best_value <= best_before:
                patience += 1
                self._stagnation += 1
            else:
                patience = 0
                best_before = self.g_best_value
            if diversity_patience and self._stagnation >= diversity_patience:
                self._diversify()
            if self.early_stop_patience and patience >= self.early_stop_patience:
                break
        return self.g_best, self.g_best_value

    fit = run
