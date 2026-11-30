"""The strategies that choose the penalty strength lambda of a leaf refit.

A strategy runs one or more fits of the C++ core (each for one lambda) and keeps the best result. To add one, write
a function that returns its lambdas and whether a run stops on the holdout, and add it to ``STRATEGIES``.
"""

import copy
import math
import sys

# The lambdas of the path, from strong to weak; it stops after PATH_PATIENCE lambdas in a row without a lower
# holdout loss.
PATH_LAMBDAS = (1e2, 1e1, 1.0, 1e-1, 1e-2, 1e-3, 1e-4)
PATH_PATIENCE = 2


def fixed(lam: float) -> "tuple[list[float], bool]":
    """One run with ``lam``.

    Args:
        lam: The penalty strength.

    Returns:
        ``([lam], False)``: the lambdas and whether a run stops on the holdout.
    """
    return [lam], False


def path(lam: float) -> "tuple[list[float], bool]":
    """The warm-started path over ``PATH_LAMBDAS``; ``lam`` is not used.

    Args:
        lam: Ignored.

    Returns:
        ``(PATH_LAMBDAS, False)``: each run goes until its stop rule ends it; the path compares the runs.
    """
    return list(PATH_LAMBDAS), False


def early_stop(lam: float) -> "tuple[list[float], bool]":
    """One run with ``lam`` that keeps its best step by holdout loss.

    Args:
        lam: The penalty strength.

    Returns:
        ``([lam], True)``.
    """
    return [lam], True


STRATEGIES = {"fixed": fixed, "path": path, "early_stop": early_stop}
NEEDS_HOLDOUT = {"path", "early_stop"}


def run(strategy: str, lam: float, model, fit_once, has_holdout: bool, verbose: bool = False):
    """Run the fits of a strategy and keep the best.

    Every run starts from the result of the previous one and is anchored at the start. With a holdout, a run is
    better only with a strictly lower holdout loss than the best so far, and if no run beats the holdout loss of
    the start, the start is kept ("no gain").

    Args:
        strategy: A key of ``STRATEGIES``.
        lam: The lambda the strategy gets.
        model: The native ``RefinableEnsemble`` to start from; the runs change it.
        fit_once: ``fit_once(model, lam, use_holdout, anchor) -> dict``, one fit of the core (see
            ``_boxwood.RefinableEnsemble.fit``).
        has_holdout: Whether the fits have holdout observations.
        verbose: Print one line per run to stderr.

    Returns:
        ``(model, report, lam_best)``: the kept native ensemble, the report dict (``objective_start``,
        ``objective``, ``holdout_loss``, ``iterations``, ``converged``, ``lambda``, ``no_gain``,
        ``holdout_loss_start``, ``path``, ``sigma``) and the lambda of the best run (also with no gain).

    Raises:
        ValueError: If the strategy is unknown, or needs a holdout and there is none.
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}; use {', '.join(STRATEGIES)}")
    if strategy in NEEDS_HOLDOUT and not has_holdout:
        raise ValueError(f"the {strategy} strategy needs a holdout")
    lambdas, use_holdout = STRATEGIES[strategy](lam)
    start = copy.copy(model)
    best = best_result = first = None
    best_hold, best_lam, no_improve, steps = math.inf, math.nan, 0, []
    for i, lam_i in enumerate(lambdas):
        r = fit_once(model, lam_i, use_holdout, start)
        first = first or r
        hold = r["holdout_loss"]
        steps.append(dict(objective=r["objective"], holdout_loss=hold, iterations=r["iterations"], **{"lambda": lam_i}))
        if verbose:
            print(f"boxwood fit: lambda {lam_i:.0e}, objective {r['objective']:.6g}, holdout loss {hold:.6g}, "
                  f"{r['iterations']} iterations", file=sys.stderr)
        if not has_holdout or hold < best_hold:
            best_hold, best_result, best_lam, no_improve = hold, r, lam_i, 0
            best = copy.copy(model) if i + 1 < len(lambdas) else model
        else:
            no_improve += 1
            if strategy == "path" and no_improve >= PATH_PATIENCE:
                break

    hold_start = first["holdout_loss_start"]
    report = dict(objective_start=first["objective_start"], holdout_loss_start=hold_start, path=steps,
                  sigma=first["sigma"])
    report["no_gain"] = has_holdout and not best_hold < hold_start
    if report["no_gain"]:
        # J at the start: the penalty is 0 there.
        report.update(objective=first["objective_start"], holdout_loss=hold_start, iterations=0, converged=True,
                      **{"lambda": math.nan})
        return start, report, best_lam
    report.update(objective=best_result["objective"], holdout_loss=best_hold, iterations=best_result["iterations"],
                  converged=best_result["converged"], **{"lambda": best_lam})
    return best, report, best_lam
