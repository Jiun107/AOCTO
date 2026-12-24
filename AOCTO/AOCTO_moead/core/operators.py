from __future__ import annotations

import torch


def _polynomial_mutation_scalar(
    self,
    x: torch.Tensor,
    xl: torch.Tensor,
    xu: torch.Tensor,
    eta_m: float,
) -> torch.Tensor:
    xv = float(x.item())
    xlv = float(xl.item())
    xuv = float(xu.item())
    if xuv - xlv < 1e-15:
        return x

    delta1 = (xv - xlv) / (xuv - xlv)
    delta2 = (xuv - xv) / (xuv - xlv)
    rnd = float(torch.rand(1, generator=self.rng).item())
    mut_pow = 1.0 / (eta_m + 1.0)

    if rnd <= 0.5:
        xy = 1.0 - delta1
        val = 2.0 * rnd + (1.0 - 2.0 * rnd) * (xy ** (eta_m + 1.0))
        deltaq = val ** mut_pow - 1.0
    else:
        xy = 1.0 - delta2
        val = 2.0 * (1.0 - rnd) + 2.0 * (rnd - 0.5) * (xy ** (eta_m + 1.0))
        deltaq = 1.0 - val ** mut_pow

    xv = xv + deltaq * (xuv - xlv)
    xv = min(max(xv, xlv), xuv)
    return torch.tensor(xv, dtype=torch.float64)


def _de_crossover_prefix_batch(self, pop: torch.Tensor, i: int) -> torch.Tensor:
    P, W, D = pop.shape
    lb, ub = self._decision_bounds()
    nb = self.neighbors[i].tolist()
    cand = [j for j in nb if j != i]
    if len(cand) < 3:
        cand = [j for j in range(W) if j != i]
    if len(cand) < 3:
        raise ValueError("MOEA/D population must have at least 4 weight subproblems for DE crossover")

    child_batch = torch.zeros((P, D), dtype=torch.float64)
    for p in range(P):
        perm = torch.randperm(len(cand), generator=self.rng).tolist()
        r1, r2, r3 = cand[perm[0]], cand[perm[1]], cand[perm[2]]

        x_i = pop[p, i].clone()
        mutant = pop[p, r1] + float(self.moead_cfg.de_F) * (pop[p, r2] - pop[p, r3])

        child = x_i.clone()
        j_rand = int(torch.randint(0, D, (1,), generator=self.rng).item())
        for j in range(D):
            if float(torch.rand(1, generator=self.rng).item()) < float(self.moead_cfg.de_CR) or j == j_rand:
                child[j] = mutant[j]

        for j in range(D):
            if float(torch.rand(1, generator=self.rng).item()) < float(self.moead_cfg.pm):
                child[j] = self._polynomial_mutation_scalar(
                    child[j],
                    lb[j],
                    ub[j],
                    float(self.moead_cfg.eta_m),
                )

        child_batch[p] = self._quantize_decision(self._repair(child, lb, ub))

    return child_batch
