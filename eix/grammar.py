from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List
import numpy as np

@dataclass(frozen=True)
class Expression:
    name: str
    fn: Callable[[Dict[str, np.ndarray]], np.ndarray]
    depth: int
    ast_family: str

    def evaluate(self, d):
        x = np.asarray(self.fn(d), dtype=float).ravel()
        return np.nan_to_num(x, nan=0.0, posinf=1e6, neginf=-1e6)


def heldout_logratio_expressions() -> List[Expression]:
    """Generic composition grammar. The target AST log(a)-log(b) is not a listed primitive."""
    eps = 1e-8
    return [
        Expression("a_plus_b", lambda d: d["a"] + d["b"], 2, "binary-add"),
        Expression("a_minus_b", lambda d: d["a"] - d["b"], 2, "binary-sub"),
        Expression("a_times_b", lambda d: d["a"] * d["b"], 2, "binary-mul"),
        Expression("log_a", lambda d: np.log(d["a"] + eps), 2, "unary-log"),
        Expression("log_b", lambda d: np.log(d["b"] + eps), 2, "unary-log"),
        Expression("log_a_minus_log_b", lambda d: np.log(d["a"] + eps) - np.log(d["b"] + eps), 3, "log-difference"),
        Expression("log_a_plus_log_b", lambda d: np.log(d["a"] + eps) + np.log(d["b"] + eps), 3, "log-sum"),
    ]


def physics_expressions() -> List[Expression]:
    """Generic arithmetic grammar for the dynamical-system stress test.

    No EnergyDrift operator is supplied. The energy-drift expression is reachable only by
    composing primitive square, addition and temporal-difference operations.
    """
    return [
        Expression("x0", lambda d: d["x0"], 1, "primitive"),
        Expression("v0", lambda d: d["v0"], 1, "primitive"),
        Expression("x1", lambda d: d["x1"], 1, "primitive"),
        Expression("v1", lambda d: d["v1"], 1, "primitive"),
        Expression("x0_sq", lambda d: d["x0"] ** 2, 2, "square"),
        Expression("v0_sq", lambda d: d["v0"] ** 2, 2, "square"),
        Expression("x1_sq", lambda d: d["x1"] ** 2, 2, "square"),
        Expression("v1_sq", lambda d: d["v1"] ** 2, 2, "square"),
        Expression("x0_sq_plus_v0_sq", lambda d: d["x0"] ** 2 + d["v0"] ** 2, 3, "sum-of-squares"),
        Expression("x1_sq_plus_v1_sq", lambda d: d["x1"] ** 2 + d["v1"] ** 2, 3, "sum-of-squares"),
        Expression("delta_x_sq", lambda d: d["x1"] ** 2 - d["x0"] ** 2, 3, "difference-of-squares"),
        Expression("delta_v_sq", lambda d: d["v1"] ** 2 - d["v0"] ** 2, 3, "difference-of-squares"),
        Expression("delta_sum_of_squares", lambda d: (d["x1"] ** 2 + d["v1"] ** 2) - (d["x0"] ** 2 + d["v0"] ** 2), 4, "temporal-difference-of-sum-of-squares"),
        Expression("delta_x_plus_delta_v", lambda d: (d["x1"] - d["x0"]) + (d["v1"] - d["v0"]), 3, "sum-of-differences"),
        Expression("delta_x_times_delta_v", lambda d: (d["x1"] - d["x0"]) * (d["v1"] - d["v0"]), 3, "product-of-differences"),
    ]


# Primitive vocabulary shared with easier tasks; the target composition below is structurally
# held out from the listed library. This is compositional transfer, not invention of a new operator.
def structural_transfer_expressions() -> List[Expression]:
    eps = 1e-8
    return [
        Expression("sum_sq_t0", lambda d: d["x0"]**2 + d["y0"]**2, 3, "sum-of-squares"),
        Expression("sum_sq_t1", lambda d: d["x1"]**2 + d["y1"]**2, 3, "sum-of-squares"),
        Expression("ratio_t0", lambda d: (d["x0"]**2 + d["y0"]**2)/(np.abs(d["z0"])+eps), 4, "normalized-sumsq"),
        Expression("ratio_t1", lambda d: (d["x1"]**2 + d["y1"]**2)/(np.abs(d["z1"])+eps), 4, "normalized-sumsq"),
        Expression("delta_raw_sumsq", lambda d: (d["x1"]**2+d["y1"]**2)-(d["x0"]**2+d["y0"]**2), 4, "temporal-difference-sumsq"),
        Expression("delta_normalized_sumsq", lambda d: ((d["x1"]**2+d["y1"]**2)/(np.abs(d["z1"])+eps))-((d["x0"]**2+d["y0"]**2)/(np.abs(d["z0"])+eps)), 5, "temporal-normalized-sumsq"),
        Expression("squared_delta_normalized_sumsq", lambda d: (((d["x1"]**2+d["y1"]**2)/(np.abs(d["z1"])+eps))-((d["x0"]**2+d["y0"]**2)/(np.abs(d["z0"])+eps)))**2, 6, "heldout-squared-temporal-normalized-sumsq"),
        Expression("delta_z", lambda d: d["z1"]-d["z0"], 2, "temporal-difference"),
        Expression("x1_minus_x0", lambda d: d["x1"]-d["x0"], 2, "temporal-difference"),
        Expression("y1_minus_y0", lambda d: d["y1"]-d["y0"], 2, "temporal-difference"),
    ]
