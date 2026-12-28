"""Tree-structured Parzen estimator, in the standard library.

Heretic tunes its ablation with Optuna's TPE. The idea is worth having; the
dependency is not, for a tool whose install weight is already dominated by
torch. This module implements the sampler Optuna runs — Bergstra et al.,
*Algorithms for Hyper-Parameter Optimization* (2011) — over a bounded parameter
space, with no third-party import.

The algorithm, exactly:

1. Split the completed trials at the ``gamma`` quantile of the objective, giving
   ``good`` (below the quantile) and ``bad`` (the rest).
2. Model ``good`` as a mixture of Gaussians, one component per observation, and
   ``bad`` as a single Gaussian.
3. Draw ``candidates`` points from the ``good`` mixture, and keep the one with
   the highest ``log good(x) - log bad(x)``. That ratio is the expected
   improvement surrogate: it favours regions the good trials occupy and the bad
   ones do not.

Two deliberate departures from Optuna, both stated rather than hidden:

* **No multivariate model.** Optuna also fits a correlation-aware density; this
  sampler treats parameters as independent. Heretic searches ~10 parameters and
  Apostate searches 4, where the independence assumption costs little and the
  multivariate model costs a covariance estimate from very few samples.
* **Deterministic.** Every draw comes from a seeded ``random.Random``, so a run
  with the same ``search.seed`` reproduces its trial sequence. Optuna's sampler
  is seedable too, but its thread-local RNG is not part of its compatibility
  surface.

Numeric parameters are modelled in their sampling space: a log-uniform parameter
is modelled in log space, so a mixture component there corresponds to a
multiplicative neighbourhood, which is the reason to use log sampling at all.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "Categorical",
    "Numeric",
    "TPESampler",
    "Trial",
]

Trial = dict[str, Any]


@dataclass(frozen=True)
class Numeric:
    """A bounded numeric parameter, linear or log-uniform.

    Attributes:
        name: key in the trial dictionary.
        low, high: bounds. ``low < high``; a log parameter also needs ``low > 0``.
        log: sample and model in log space.
        integer: round the drawn value; bounds stay inclusive.
    """

    name: str
    low: float
    high: float
    log: bool = False
    integer: bool = False

    def __post_init__(self) -> None:
        if self.high <= self.low:
            raise ValueError(f"{self.name}: high must be greater than low")

    @property
    def _lo(self) -> float:
        return math.log(self.low) if self.log else float(self.low)

    @property
    def _hi(self) -> float:
        return math.log(self.high) if self.log else float(self.high)

    def encode(self, value: float) -> float:
        """Map a value into the unit interval used for modelling."""
        clamped = min(max(float(value), self.low), self.high)
        transformed = math.log(clamped) if self.log else clamped
        span = self._hi - self._lo
        return (transformed - self._lo) / span if span else 0.5

    def decode(self, unit: float) -> float:
        """Map a unit value back into the parameter's own space."""
        clamped = min(max(float(unit), 0.0), 1.0)
        transformed = self._lo + clamped * (self._hi - self._lo)
        value = math.exp(transformed) if self.log else transformed
        if self.integer:
            return float(min(max(round(value), self.low), self.high))
        return min(max(value, self.low), self.high)

    def sample_uniform(self, rng: random.Random) -> float:
        """Uniform draw in the parameter's own space (log when ``log``)."""
        return self.decode(rng.random())


@dataclass(frozen=True)
class Categorical:
    """A finite choice parameter."""

    name: str
    choices: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.choices:
            raise ValueError(f"{self.name}: choices must not be empty")


Parameter = Numeric | Categorical


@dataclass
class _Gaussian:
    """A diagonal Gaussian density over one transformed coordinate."""

    mean: float
    sigma: float

    def log_pdf(self, value: float) -> float:
        if self.sigma <= 0.0:
            # Degenerate: every observation was identical. Treat it as an
            # indicator with a small tolerance, not a division by zero.
            return 0.0 if abs(value - self.mean) <= 1e-12 else -1e3
        delta = value - self.mean
        return -0.5 * (delta / self.sigma) ** 2 - math.log(self.sigma) - 0.5 * math.log(2 * math.pi)

    def sample(self, rng: random.Random) -> float:
        if self.sigma <= 0.0:
            return self.mean
        return rng.gauss(self.mean, self.sigma)


@dataclass
class _Mixture:
    """An equal-weight mixture of Gaussians, one per observation."""

    components: list[_Gaussian] = field(default_factory=list)

    @classmethod
    def fit(cls, observations: list[float]) -> _Mixture:
        """Fit with the Parzen bandwidth rule TPE actually uses.

        Optuna's bandwidth is ``(max - min) / (n + 1)``: it shrinks as the
        number of observations grows, which is what makes the density sharpen
        onto the good region. Using the sample standard deviation instead — the
        first version of this module did — keeps the bandwidth proportional to
        the *range* no matter how many samples arrive, so the model never
        narrows and a proposal is no better than a uniform draw from the good
        region. That is measurable, and it is why the first sweep showed TPE
        losing to random search at every budget.

        A floor of ``1e-3`` in unit space keeps a single observation, or a
        cluster of identical values, from collapsing to a delta function: the
        ratio would be undefined everywhere else.
        """
        if not observations:
            return cls([])
        count = len(observations)
        if count == 1:
            return cls([_Gaussian(observations[0], 0.1)])
        spread = max(observations) - min(observations)
        sigma = max(spread / (count + 1), 1e-3)
        return cls([_Gaussian(value, sigma) for value in observations])

    def log_pdf(self, value: float) -> float:
        if not self.components:
            return 0.0
        # log of a mean of densities, in a numerically safe form.
        terms = [component.log_pdf(value) for component in self.components]
        peak = max(terms)
        total = sum(math.exp(term - peak) for term in terms)
        return peak + math.log(total / len(terms))

    def sample(self, rng: random.Random) -> float:
        if not self.components:
            return rng.random()
        return rng.choice(self.components).sample(rng)


class _MultivariateGaussian:
    """A full-covariance Gaussian over the numeric coordinates' unit space.

    Used for the *good* group only. The bad group stays a product of
    one-dimensional mixtures: it is the larger group and the one whose shape
    matters least, and a second covariance estimate would spend samples on the
    half of the model that only supplies a denominator.

    The covariance is shrunk toward a scaled identity before the Cholesky
    factorisation. With ``n`` observations in ``d`` dimensions and ``n`` close
    to ``d``, an unshrunk estimate is singular or worse; the ridge keeps the
    factorisation defined and biases proposals toward the independent model,
    which is the conservative direction.
    """

    __slots__ = ("chol", "dimension", "log_det", "mean")

    def __init__(self, mean: list[float], chol: list[list[float]], log_det: float) -> None:
        self.mean = mean
        self.chol = chol
        self.log_det = log_det
        self.dimension = len(mean)

    @classmethod
    def fit(
        cls,
        points: list[list[float]],
        *,
        shrinkage: float = 1e-3,
    ) -> _MultivariateGaussian | None:
        """Fit from unit-space rows, or return ``None`` when underdetermined."""
        count = len(points)
        if count < 2 or not points or not points[0]:
            return None
        dimension = len(points[0])
        mean = [sum(point[i] for point in points) / count for i in range(dimension)]
        covariance = [[0.0] * dimension for _ in range(dimension)]
        for point in points:
            delta = [point[i] - mean[i] for i in range(dimension)]
            for i in range(dimension):
                for j in range(i, dimension):
                    covariance[i][j] += delta[i] * delta[j]
        for i in range(dimension):
            for j in range(i, dimension):
                value = covariance[i][j] / max(1, count - 1)
                covariance[i][j] = value
                covariance[j][i] = value
            covariance[i][i] += shrinkage
        chol, log_det = _cholesky(covariance)
        if chol is None:
            return None
        return cls(mean, chol, log_det)

    def log_pdf(self, point: list[float]) -> float:
        residual = [point[i] - self.mean[i] for i in range(self.dimension)]
        solved = [0.0] * self.dimension
        for i in range(self.dimension):
            value = residual[i] - sum(self.chol[i][k] * solved[k] for k in range(i))
            solved[i] = value / self.chol[i][i]
        quadratic = sum(value * value for value in solved)
        return -0.5 * quadratic - self.log_det - 0.5 * self.dimension * math.log(2 * math.pi)

    def sample(self, rng: random.Random) -> list[float]:
        normal = [rng.gauss(0.0, 1.0) for _ in range(self.dimension)]
        return [
            self.mean[i] + sum(self.chol[i][k] * normal[k] for k in range(i + 1))
            for i in range(self.dimension)
        ]


def _cholesky(
    matrix: list[list[float]],
) -> tuple[list[list[float]] | None, float]:
    """Lower Cholesky factor and log-determinant, with escalating jitter."""
    dimension = len(matrix)
    jitter = 0.0
    for _attempt in range(6):
        working = [row[:] for row in matrix]
        for i in range(dimension):
            working[i][i] += jitter
        lower = [[0.0] * dimension for _ in range(dimension)]
        try:
            for i in range(dimension):
                for j in range(i + 1):
                    accumulated = sum(lower[i][k] * lower[j][k] for k in range(j))
                    if i == j:
                        diagonal = working[i][i] - accumulated
                        if diagonal <= 1e-12:
                            raise ValueError("not positive definite")
                        lower[i][j] = math.sqrt(diagonal)
                    else:
                        lower[i][j] = (working[i][j] - accumulated) / lower[j][j]
        except ValueError:
            jitter = 1e-6 if jitter == 0.0 else jitter * 10.0
            continue
        log_det = 2.0 * sum(math.log(lower[i][i]) for i in range(dimension))
        return lower, log_det
    return None, 0.0


class TPESampler:
    """Sequential model-based proposals over a bounded parameter space.

    Args:
        parameters: the space, in the order the trial dictionary is built.
        gamma: fraction of completed trials treated as ``good``. Optuna's
            default of 0.25 is used; a floor of one trial keeps the density
            defined when the budget is small.
        startup: trials drawn uniformly before the model is trusted. A density
            fitted to two points proposes noise; the warm-up is what makes the
            first modelled proposal better than a random one.
        candidates: draws per proposal; the best-scoring one is returned.
        seed: RNG seed, so a run reproduces its trial sequence.

    Raises:
        ValueError: on an empty space or out-of-range hyper-parameters.
    """

    def __init__(
        self,
        parameters: list[Parameter] | tuple[Parameter, ...],
        *,
        gamma: float = 0.25,
        startup: int = 8,
        candidates: int = 24,
        seed: int = 0,
        multivariate: bool = False,
    ) -> None:
        if not parameters:
            raise ValueError("TPESampler needs at least one parameter")
        if not 0.0 < gamma <= 1.0:
            raise ValueError("gamma must be in (0, 1]")
        if startup < 1:
            raise ValueError("startup must be >= 1")
        if candidates < 1:
            raise ValueError("candidates must be >= 1")
        self.parameters = tuple(parameters)
        self.gamma = float(gamma)
        self.startup = int(startup)
        self.candidates = int(candidates)
        self.multivariate = bool(multivariate)
        self._rng = random.Random(seed)
        self._observations: list[tuple[Trial, float]] = []
        self.last_source: str = "startup"

    @property
    def trials(self) -> int:
        """Completed observations the model has seen."""
        return len(self._observations)

    def _sample_uniform(self) -> Trial:
        trial: Trial = {}
        for parameter in self.parameters:
            if isinstance(parameter, Categorical):
                trial[parameter.name] = self._rng.choice(parameter.choices)
            else:
                value = parameter.sample_uniform(self._rng)
                trial[parameter.name] = int(value) if parameter.integer else value
        return trial

    def _split(self) -> tuple[list[tuple[Trial, float]], list[tuple[Trial, float]]]:
        ordered = sorted(self._observations, key=lambda item: item[1])
        count = len(ordered)
        good_count = max(1, math.ceil(self.gamma * count))
        good_count = min(good_count, count)
        return ordered[:good_count], ordered[good_count:]

    def _score(
        self,
        trial: Trial,
        good: list[tuple[Trial, float]],
        bad: list[tuple[Trial, float]],
        *,
        numeric_model: _MultivariateGaussian | None = None,
    ) -> float:
        total = 0.0
        for parameter in self.parameters:
            if not isinstance(parameter, Categorical):
                continue
            good_counts: dict[str, int] = {}
            bad_counts: dict[str, int] = {}
            for observation, _value in good:
                key = str(observation.get(parameter.name))
                good_counts[key] = good_counts.get(key, 0) + 1
            for observation, _value in bad:
                key = str(observation.get(parameter.name))
                bad_counts[key] = bad_counts.get(key, 0) + 1
            key = str(trial.get(parameter.name))
            choices = len(parameter.choices)
            good_p = (good_counts.get(key, 0) + 1) / (len(good) + choices)
            bad_p = (bad_counts.get(key, 0) + 1) / (len(bad) + choices)
            total += math.log(good_p) - math.log(bad_p)

        numeric = [parameter for parameter in self.parameters if isinstance(parameter, Numeric)]
        if not numeric:
            return total
        if numeric_model is not None:
            point = [
                parameter.encode(float(trial.get(parameter.name, parameter.low)))
                for parameter in numeric
            ]
            return total + numeric_model.log_pdf(point)

        for parameter in numeric:
            good_values = [
                parameter.encode(float(observation.get(parameter.name, parameter.low)))
                for observation, _value in good
            ]
            bad_values = [
                parameter.encode(float(observation.get(parameter.name, parameter.low)))
                for observation, _value in bad
            ]
            unit = parameter.encode(float(trial.get(parameter.name, parameter.low)))
            total += _Mixture.fit(good_values).log_pdf(unit)
            if bad_values:
                total -= _Mixture.fit(bad_values).log_pdf(unit)
        return total

    def _good_model(
        self,
        numeric: list[Numeric],
        good: list[tuple[Trial, float]],
    ) -> _MultivariateGaussian | None:
        """Fit the correlated good-group density, when the sample allows it."""
        if not self.multivariate or len(numeric) < 2 or len(good) < 2:
            return None
        points = [
            [
                parameter.encode(float(observation.get(parameter.name, parameter.low)))
                for parameter in numeric
            ]
            for observation, _value in good
        ]
        return _MultivariateGaussian.fit(points)

    def _propose(self, good: list[tuple[Trial, float]], bad: list[tuple[Trial, float]]) -> Trial:
        numeric = [parameter for parameter in self.parameters if isinstance(parameter, Numeric)]
        model = self._good_model(numeric, good)
        best: Trial | None = None
        best_score = -math.inf
        for _ in range(self.candidates):
            trial: Trial = {}
            for parameter in self.parameters:
                if isinstance(parameter, Categorical):
                    counts: dict[str, int] = {}
                    for observation, _value in good:
                        key = str(observation.get(parameter.name))
                        counts[key] = counts.get(key, 0) + 1
                    weights = [counts.get(choice, 0) + 1 for choice in parameter.choices]
                    trial[parameter.name] = self._rng.choices(
                        parameter.choices, weights=weights, k=1
                    )[0]
            if model is not None:
                vector = model.sample(self._rng)
                for parameter, unit in zip(numeric, vector, strict=True):
                    decoded = parameter.decode(unit)
                    trial[parameter.name] = int(decoded) if parameter.integer else decoded
            else:
                for parameter in numeric:
                    values = [
                        parameter.encode(float(observation.get(parameter.name, parameter.low)))
                        for observation, _value in good
                    ]
                    unit = _Mixture.fit(values).sample(self._rng)
                    decoded = parameter.decode(unit)
                    trial[parameter.name] = int(decoded) if parameter.integer else decoded
            score = self._score(trial, good, bad, numeric_model=model)
            if score > best_score:
                best, best_score = trial, score
        assert best is not None  # candidates >= 1 guarantees a proposal
        return best

    def ask(self) -> Trial:
        """Propose the next trial.

        Uniform during the warm-up, model-driven afterwards. ``last_source``
        reports which, so a caller can log why a trial looked random.
        """
        if len(self._observations) < self.startup:
            self.last_source = "startup"
            return self._sample_uniform()
        good, bad = self._split()
        self.last_source = "model"
        if not bad:
            # Every completed trial is "good": there is no contrast to learn a
            # ratio from, so resample around the good region instead of
            # pretending the ratio means something.
            bad = good[-1:]
        return self._propose(good, bad)

    def tell(self, trial: Trial, value: float) -> None:
        """Record a completed trial and its objective."""
        self._observations.append((dict(trial), float(value)))

    def best(self) -> tuple[Trial, float] | None:
        """The lowest-objective observation, when one exists."""
        if not self._observations:
            return None
        trial, value = min(self._observations, key=lambda item: item[1])
        return dict(trial), value


def describe(parameters: list[Parameter] | tuple[Parameter, ...]) -> list[dict[str, Any]]:
    """A JSON-safe description of a space, for the run report."""
    rows: list[dict[str, Any]] = []
    for parameter in parameters:
        if isinstance(parameter, Categorical):
            rows.append(
                {"name": parameter.name, "kind": "categorical", "choices": list(parameter.choices)}
            )
        else:
            rows.append(
                {
                    "name": parameter.name,
                    "kind": "numeric",
                    "low": parameter.low,
                    "high": parameter.high,
                    "log": parameter.log,
                    "integer": parameter.integer,
                }
            )
    return rows
