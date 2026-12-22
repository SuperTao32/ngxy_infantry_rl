"""系统辨识共用的参数配置和种群优化器。"""

import math
import re

import numpy as np
from scipy.optimize import differential_evolution


class FitParameters:
    def __init__(self, names, parameters, *, log_scaled=(), signed=()):
        if not isinstance(parameters, dict):
            raise ValueError("parameters must be a mapping from names to values or bounds")
        self.names = names
        pairs = []
        for name in names:
            if name not in parameters:
                raise ValueError(f"missing value or bounds for parameter {name}")
            value = parameters[name]
            pair = np.asarray(value, dtype=float)
            if pair.ndim == 0:
                pair = np.repeat(pair, 2)
            if pair.shape != (2,) or not np.isfinite(pair).all() or pair[0] > pair[1]:
                raise ValueError(f"parameter {name} requires a finite value or [lower, upper]")
            if name not in signed and pair[0] < 0:
                raise ValueError(f"parameter {name} must be nonnegative")
            if name == "torque_scale" and pair[0] == 0:
                raise ValueError("torque_scale must be positive")
            if name in log_scaled and pair[0] <= 0 and pair[0] < pair[1]:
                raise ValueError(f"fitting {name} requires a positive lower bound")
            pairs.append(pair)
        self.minimum, self.maximum = np.array(pairs).T
        self.free = self.minimum < self.maximum
        self.free_names = tuple(name for name, free in zip(names, self.free, strict=True) if free)
        self.dimension = len(self.free_names)
        self.log_scaled = np.array([name in log_scaled for name in self.free_names], dtype=bool)
        self.lower, self.upper = self.minimum[self.free], self.maximum[self.free]
        self.lower[self.log_scaled] = np.log(self.lower[self.log_scaled])
        self.upper[self.log_scaled] = np.log(self.upper[self.log_scaled])

    def encode(self, params):
        values = np.clip(params, self.minimum, self.maximum)[self.free]
        values[self.log_scaled] = np.log(values[self.log_scaled])
        return 2.0 * (values - self.lower) / (self.upper - self.lower) - 1.0

    def decode(self, coordinates):
        values = self.lower + ((np.asarray(coordinates) + 1.0) * 0.5) * (self.upper - self.lower)
        values[..., self.log_scaled] = np.exp(values[..., self.log_scaled])
        params = np.empty((*values.shape[:-1], len(self.names)))
        params[..., self.free] = values
        params[..., ~self.free] = self.minimum[~self.free]
        return params


def configure_optimizer(options, *, torque_response=False, device=None):
    defaults = {
        "method": "least_squares" if torque_response else "differential_evolution",
        "device": "cpu",
        "population_size": 32,
        "max_iterations": 300,
        "seed": 42,
        "workers": 1,
    }
    settings = {**defaults, **options}
    if device is not None:
        settings["device"] = device
    methods = ("cma_es", "differential_evolution")
    if torque_response:
        methods += ("least_squares",)
    if settings["method"] not in methods:
        raise ValueError(f"optimizer.method must be one of {', '.join(methods)}")
    if not re.fullmatch(r"cpu|cuda(?::[0-9]+)?", settings["device"]):
        raise ValueError("optimizer.device must be cpu, cuda, or cuda:N")
    if torque_response and settings["device"] != "cpu":
        raise ValueError("torque_response.optimizer.device must be cpu")
    if settings["method"] == "least_squares":
        integer_options = {"max_nfev": 1, "delay_starts": 1}
        settings.setdefault("max_nfev", 300)
        settings.setdefault("delay_starts", 6)
    else:
        integer_options = {"workers": 1, "population_size": 5, "max_iterations": 1, "seed": 0}
        if settings["method"] == "cma_es":
            sigma = settings.get("sigma", 0.5)
            if not math.isfinite(sigma) or sigma <= 0:
                raise ValueError("optimizer.sigma must be finite and positive")
    for name, minimum in integer_options.items():
        if type(settings[name]) is not int or settings[name] < minimum:
            raise ValueError(f"optimizer.{name} must be an integer >= {minimum}")
    return settings


def optimizer_method(method, dimension):
    if dimension == 0:
        return "fixed"
    # pycma 的 CMAEvolutionStrategy 不支持一维搜索。
    if method == "cma_es" and dimension == 1:
        return "differential_evolution"
    return method


def run_population(settings, dimension, score_population, record=lambda *_: None):
    method = optimizer_method(settings["method"], dimension)
    if method == "fixed":
        x = np.empty(0)
        loss, = score_population([x])
        record(x, loss, [loss])
        return x, loss
    if method == "cma_es":
        return run_cma(settings, dimension, score_population, record)
    if method != "differential_evolution":
        raise ValueError(f"unsupported population optimizer {method}")

    last_loss = math.inf

    def callback(intermediate_result):
        nonlocal last_loss
        last_loss = intermediate_result.fun
        record(intermediate_result.x, last_loss, intermediate_result.population_energies)

    result = differential_evolution(
        lambda population: np.asarray(score_population(population.T)),
        [(-1.0, 1.0)] * dimension, maxiter=settings["max_iterations"],
        popsize=math.ceil(settings["population_size"] / dimension), rng=settings["seed"],
        vectorized=True, updating="deferred", callback=callback, tol=1e-7, atol=1e-12,
    )
    if result.fun < last_loss:
        record(result.x, result.fun, result.population_energies)
    return result.x, result.fun


def run_cma(settings, dimension, score_population, record):
    try:
        import cma
    except ImportError as exc:
        raise ValueError("CMA-ES dependency is missing, run uv sync --locked") from exc
    rng = np.random.default_rng(settings["seed"])
    solver = cma.CMAEvolutionStrategy(
        np.zeros(dimension), settings.get("sigma", 0.5),
        {"bounds": [-1.0, 1.0], "popsize": settings["population_size"], "maxiter": settings["max_iterations"],
         "seed": np.nan, "randn": lambda *shape: rng.standard_normal(shape),
         "verb_disp": 0, "verb_log": 0, "tolfun": 1e-12},
    )
    while not solver.stop():
        candidates = solver.ask()
        losses = score_population(candidates)
        solver.tell(candidates, losses)
        record(solver.result.xbest, solver.result.fbest, losses)
    return solver.result.xbest, solver.result.fbest
