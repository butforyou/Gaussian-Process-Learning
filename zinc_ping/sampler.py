"""Block MCMC matching Algorithm 1 of the ZINC--PING manuscript."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .model import ZINCPINGModel


def elliptical_slice(
    current: np.ndarray,
    log_likelihood: Callable[[np.ndarray], float],
    rng: np.random.Generator,
    max_shrinks: int = 10_000,
) -> np.ndarray:
    """Elliptical slice update for a vector with a standard-normal prior."""
    direction = rng.normal(size=current.shape)
    threshold = log_likelihood(current) + np.log(rng.uniform())
    angle = rng.uniform(0.0, 2.0 * np.pi)
    angle_min, angle_max = angle - 2.0 * np.pi, angle
    for _ in range(max_shrinks):
        candidate = current * np.cos(angle) + direction * np.sin(angle)
        if log_likelihood(candidate) >= threshold:
            return candidate
        if angle < 0:
            angle_min = angle
        else:
            angle_max = angle
        angle = rng.uniform(angle_min, angle_max)
    raise RuntimeError("elliptical slice sampler failed to find the slice")


@dataclass
class MCMCResult:
    """Retained posterior draws and Metropolis diagnostics."""

    occurrence_probability: np.ndarray
    prevalence_mean: np.ndarray
    near_zero_probability: np.ndarray
    marginal_mean: np.ndarray
    alpha: np.ndarray
    tau_o: np.ndarray
    sigma2_p: np.ndarray
    beta_o: np.ndarray
    beta_p: np.ndarray
    occurrence_field: np.ndarray
    ping_factors: np.ndarray
    phi_o: np.ndarray
    phi_p: np.ndarray
    acceptance_rate: dict[str, float]

    def posterior_mean(self) -> dict[str, np.ndarray]:
        return {
            "occurrence_probability": self.occurrence_probability.mean(axis=0),
            "prevalence_mean": self.prevalence_mean.mean(axis=0),
            "near_zero_probability": self.near_zero_probability.mean(axis=0),
            "marginal_mean": self.marginal_mean.mean(axis=0),
        }


class ZINCPINGSampler:
    """ESS-within-Metropolis sampler for the fixed-site ZINC--PING model.

    Lengthscales are GPflow Parameters and are updated in log space.  Their
    proposals rebuild GPflow covariance matrices, exactly as Algorithm 1
    rebuilds the predictive-process basis.  This reference implementation uses
    the full n-by-n basis; it favors clarity and exactness for small demos.
    """

    def __init__(
        self,
        model: ZINCPINGModel,
        seed: int = 0,
        step_scale: float = 0.08,
        update_lengthscales: bool = True,
    ) -> None:
        self.model = model
        self.rng = np.random.default_rng(seed)
        self.step_scale = float(step_scale)
        self.update_lengthscales = bool(update_lengthscales)

        self.beta = np.zeros(model.p)
        self.beta_p_white = np.zeros(model.q)
        self.theta_o = self.rng.normal(size=model.n)
        self.theta_p = self.rng.normal(
            size=(model.config.num_ping_factors, model.n)
        )
        self.log_tau = np.log(0.7)
        self.log_sigma2 = np.log(0.5)
        self.log_alpha = np.log(3.0)
        self.log_phi_o = np.log(
            float(model.occurrence_kernel.lengthscales.numpy())
        )
        self.log_phi_p = np.log(
            float(model.prevalence_kernel.lengthscales.numpy())
        )
        self._refresh()

    def _refresh(self) -> None:
        self.Lo = self.model.kernel_cholesky(self.model.occurrence_kernel)
        self.Lp = self.model.kernel_cholesky(self.model.prevalence_kernel)
        self._recompute()

    def _recompute(self) -> None:
        self.eta = self.model.Xo @ self.beta + np.exp(self.log_tau) * (
            self.Lo @ self.theta_o
        )
        innovations = self.theta_p.copy()
        rho = self.model.config.cross_correlation
        innovations[0] = rho*self.theta_o + np.sqrt(1-rho**2)*innovations[0]
        self.factors = (self.Lp @ innovations.T).T
        self.h = np.prod(self.factors, axis=0)
        if self.model.config.positive_likelihood == "lognormal":
            self.mean = (
                self.model.Xp @ (self.model.config.beta_prior_sd*self.beta_p_white)
                + np.log(self.model.config.epsilon + np.exp(self.log_sigma2)*self.h**2)
                - 0.5*self.model.config.lognormal_tau2
            )
        else:
            self.mean = self.model.config.epsilon + np.exp(self.log_sigma2)*self.h**2

    @staticmethod
    def _log_prior_log_parameter(value: float) -> float:
        # Weak N(0, 1.5^2) prior on every log positive scalar.
        return -0.5 * (value / 1.5) ** 2

    def _rw_update(self, name: str, log_target: Callable[[float], float]) -> bool:
        old = float(getattr(self, name))
        proposal = old + self.rng.normal(scale=self.step_scale)
        log_ratio = log_target(proposal) - log_target(old)
        if np.log(self.rng.uniform()) < log_ratio:
            setattr(self, name, proposal)
            return True
        return False

    def _update_occurrence_block(self) -> None:
        joint = np.concatenate([self.beta, self.theta_o])

        def loglik(value: np.ndarray) -> float:
            beta, theta = value[: self.model.p], value[self.model.p :]
            eta = self.model.Xo @ beta + np.exp(self.log_tau) * self.Lo @ theta
            total = self.model.occurrence_log_likelihood(eta)
            if self.model.config.positive_likelihood == "lognormal" and self.model.config.cross_correlation != 0:
                factors = self.factors.copy()
                rho = self.model.config.cross_correlation
                factors[0] = self.Lp @ (rho*theta + np.sqrt(1-rho**2)*self.theta_p[0])
                h = np.prod(factors, axis=0)
                latent = self.model.Xp @ (self.model.config.beta_prior_sd*self.beta_p_white) + np.log(self.model.config.epsilon + np.exp(self.log_sigma2)*h**2) - 0.5*self.model.config.lognormal_tau2
                total += self.model.lognormal_log_likelihood(latent)
            return total

        joint = elliptical_slice(joint, loglik, self.rng)
        self.beta, self.theta_o = joint[: self.model.p], joint[self.model.p :]
        self._recompute()

    def _update_ping_factors(self) -> None:
        for j in range(self.theta_p.shape[0]):
            other = np.prod(np.delete(self.factors, j, axis=0), axis=0)

            def loglik(theta: np.ndarray) -> float:
                innovation = theta
                if j == 0:
                    rho = self.model.config.cross_correlation
                    innovation = rho*self.theta_o + np.sqrt(1-rho**2)*theta
                h = (self.Lp @ innovation)*other
                if self.model.config.positive_likelihood == "lognormal":
                    state = self.model.Xp @ (self.model.config.beta_prior_sd*self.beta_p_white) + np.log(self.model.config.epsilon + np.exp(self.log_sigma2)*h**2) - 0.5*self.model.config.lognormal_tau2
                else:
                    state = self.model.config.epsilon + np.exp(self.log_sigma2)*h**2
                return self.model.positive_log_likelihood(state, np.exp(self.log_alpha))

            self.theta_p[j] = elliptical_slice(
                self.theta_p[j], loglik, self.rng
            )
            self._recompute()

    def _update_prevalence_beta(self) -> None:
        if self.model.config.positive_likelihood != "lognormal":
            return
        def loglik(value: np.ndarray) -> float:
            latent = self.model.Xp @ (self.model.config.beta_prior_sd*value) + np.log(self.model.config.epsilon + np.exp(self.log_sigma2)*self.h**2) - 0.5*self.model.config.lognormal_tau2
            return self.model.lognormal_log_likelihood(latent)
        self.beta_p_white = elliptical_slice(self.beta_p_white, loglik, self.rng)
        self._recompute()

    def _update_scalars(self) -> dict[str, bool]:
        accepted: dict[str, bool] = {}

        def tau_target(value: float) -> float:
            eta = self.model.Xo @ self.beta + np.exp(value) * self.Lo @ self.theta_o
            return self.model.occurrence_log_likelihood(
                eta
            ) + self._log_prior_log_parameter(value)

        accepted["tau_o"] = self._rw_update("log_tau", tau_target)
        self._recompute()

        def sigma_target(value: float) -> float:
            if self.model.config.positive_likelihood == "lognormal":
                state = self.model.Xp @ (self.model.config.beta_prior_sd*self.beta_p_white) + np.log(self.model.config.epsilon + np.exp(value)*self.h**2) - 0.5*self.model.config.lognormal_tau2
            else:
                state = self.model.config.epsilon + np.exp(value)*self.h**2
            return self.model.positive_log_likelihood(state, np.exp(self.log_alpha)) + self._log_prior_log_parameter(value)

        accepted["sigma2_p"] = self._rw_update("log_sigma2", sigma_target)
        self._recompute()

        def alpha_target(value: float) -> float:
            return self.model.prevalence_log_likelihood(
                self.mean, np.exp(value)
            ) + self._log_prior_log_parameter(value)

        accepted["alpha"] = (self._rw_update("log_alpha", alpha_target)
                             if self.model.config.positive_likelihood == "gamma" else False)
        self._recompute()
        accepted["phi_o"] = (
            self._update_lengthscale(True) if self.update_lengthscales else False
        )
        accepted["phi_p"] = (
            self._update_lengthscale(False) if self.update_lengthscales else False
        )
        return accepted

    def _update_lengthscale(self, occurrence: bool) -> bool:
        name = "log_phi_o" if occurrence else "log_phi_p"
        kernel = (
            self.model.occurrence_kernel
            if occurrence
            else self.model.prevalence_kernel
        )
        old_log = float(getattr(self, name))
        proposed_log = old_log + self.rng.normal(scale=self.step_scale)
        old_lengthscale = float(kernel.lengthscales.numpy())
        old_L = self.Lo.copy() if occurrence else self.Lp.copy()
        old_ll = (
            self.model.occurrence_log_likelihood(self.eta)
            if occurrence
            else self.model.positive_log_likelihood(self.mean, np.exp(self.log_alpha))
        )
        # In the correlated lognormal version, changing the occurrence
        # covariance also changes the first prevalence innovation.
        if occurrence and self.model.config.positive_likelihood == "lognormal" and self.model.config.cross_correlation != 0:
            old_ll += self.model.positive_log_likelihood(self.mean, np.exp(self.log_alpha))
        kernel.lengthscales.assign(np.exp(proposed_log))
        try:
            proposed_L = self.model.kernel_cholesky(kernel)
        except np.linalg.LinAlgError:
            kernel.lengthscales.assign(old_lengthscale)
            return False
        if occurrence:
            self.Lo = proposed_L
        else:
            self.Lp = proposed_L
        self._recompute()
        new_ll = (
            self.model.occurrence_log_likelihood(self.eta)
            if occurrence
            else self.model.positive_log_likelihood(self.mean, np.exp(self.log_alpha))
        )
        if occurrence and self.model.config.positive_likelihood == "lognormal" and self.model.config.cross_correlation != 0:
            new_ll += self.model.positive_log_likelihood(self.mean, np.exp(self.log_alpha))
        ratio = (
            new_ll
            + self._log_prior_log_parameter(proposed_log)
            - old_ll
            - self._log_prior_log_parameter(old_log)
        )
        if np.log(self.rng.uniform()) < ratio:
            setattr(self, name, proposed_log)
            return True
        kernel.lengthscales.assign(old_lengthscale)
        if occurrence:
            self.Lo = old_L
        else:
            self.Lp = old_L
        self._recompute()
        return False

    def sample(
        self, num_results: int = 200, burnin: int = 200, thin: int = 1
    ) -> MCMCResult:
        """Run the chain and retain posterior quantities at observed sites."""
        if num_results < 1 or burnin < 0 or thin < 1:
            raise ValueError("invalid MCMC iteration settings")
        total = burnin + num_results * thin
        stored: dict[str, list[np.ndarray | float]] = {
            "occurrence_probability": [],
            "prevalence_mean": [],
            "near_zero_probability": [],
            "marginal_mean": [],
            "alpha": [],
            "tau_o": [],
            "sigma2_p": [],
            "beta_o": [],
            "beta_p": [],
            "occurrence_field": [],
            "ping_factors": [],
            "phi_o": [],
            "phi_p": [],
        }
        attempts = {k: 0 for k in ("tau_o", "sigma2_p", "alpha", "phi_o", "phi_p")}
        accepts = attempts.copy()
        for iteration in range(total):
            self._update_occurrence_block()
            self._update_ping_factors()
            self._update_prevalence_beta()
            decisions = self._update_scalars()
            for key, decision in decisions.items():
                attempts[key] += 1
                accepts[key] += int(decision)
            if iteration >= burnin and (iteration - burnin) % thin == 0:
                q = self.model.posterior_quantities(
                    self.eta, self.mean, np.exp(self.log_alpha)
                )
                for key in q:
                    stored[key].append(q[key].copy())
                stored["alpha"].append(np.exp(self.log_alpha))
                stored["tau_o"].append(np.exp(self.log_tau))
                stored["sigma2_p"].append(np.exp(self.log_sigma2))
                stored["beta_o"].append(self.beta.copy())
                stored["beta_p"].append((self.model.config.beta_prior_sd*self.beta_p_white).copy())
                stored["occurrence_field"].append((self.Lo @ self.theta_o).copy())
                stored["ping_factors"].append(self.factors.copy())
                stored["phi_o"].append(np.exp(self.log_phi_o))
                stored["phi_p"].append(np.exp(self.log_phi_p))
        return MCMCResult(
            **{k: np.asarray(v) for k, v in stored.items()},
            acceptance_rate={k: accepts[k] / attempts[k] for k in attempts},
        )
