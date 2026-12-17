"""Compare all predictor/criterion outputs with an externally generated fixture."""

import json
from pathlib import Path

import numpy as np

from gabriel_rank.methods.gabriel import cross_validate
from gabriel_rank.methods.wmax import select_wmax, w_statistics


def compare_reference(path, *, rtol=1e-8, atol=1e-10):
    """Fixture schema is documented in README.md.

    A passing fixture does not change the scientific gate. Provenance and paper
    protocol must be reviewed independently; self-generated fixtures prove no parity.
    """
    fixture = json.loads(Path(path).read_text())
    if "cases" in fixture:
        return compare_author_reference(path, rtol=rtol, atol=atol)
    x = np.asarray(fixture["x"], dtype=float)
    config = fixture["protocol"]
    results = cross_validate(
        x,
        config["max_rank"],
        shrinkage=config["shrinkage"],
        rtol=config.get("rtol"),
        keep_predictions=True,
    )
    comparisons = []
    for name, actual in results.items():
        expected = fixture["methods"][name]
        w = w_statistics(actual.press, *x.shape, convention=config["w_convention"])
        for field, value in (
            ("predictions", actual.predictions),
            ("press", actual.press),
            ("w", w),
        ):
            target = np.array(expected[field], dtype=float)
            if value.shape != target.shape:
                raise AssertionError(f"{name}.{field}: shape {value.shape} != {target.shape}")
            np.testing.assert_allclose(
                value, target, rtol=rtol, atol=atol, equal_nan=True, err_msg=f"{name}.{field}"
            )
            comparisons.append(f"{name}.{field}: matched")
        selected = select_wmax(w)
        if selected != expected["selected_rank"] or selected != expected["wmax"]:
            raise AssertionError(f"{name}: selected rank/Wmax mismatch")
        if int(np.count_nonzero(w > 0.9)) != expected["w_count"]:
            raise AssertionError(f"{name}: criterion W count mismatch")
        comparisons.append(f"{name}.W/Wmax/selected_rank: matched")
    return {
        "comparison": comparisons,
        "rtol": rtol,
        "atol": atol,
        "provenance": fixture.get("provenance", "UNSPECIFIED"),
        "scientific_validation": "requires independent provenance/protocol review",
    }


def compare_author_reference(path, *, solver="gram", rtol=1e-8, atol=1e-10):
    """Compare full author-R fixtures, including native rank bounds and all held-out cells.

    W magnitudes at roundoff-level PRESS are ill-conditioned. In that one domain,
    compare the significance decision and record the excluded magnitude explicitly.
    """
    import hashlib

    from gabriel_rank.methods.author2024 import cross_validate_author

    path = Path(path)
    fixture = json.loads(path.read_text())
    rows = []
    for case in fixture["cases"]:
        x = np.asarray(case["x"], dtype=float)
        for name, expected in case["methods"].items():
            if expected["status"] != "ok":
                rows.append(
                    dict(
                        case=case["name"],
                        method=name,
                        status="author_error",
                        message=expected["message"],
                    )
                )
                continue
            actual = cross_validate_author(
                x, solver=solver, methods=(name,), keep_predictions=True
            )[name]
            prediction = np.asarray(expected["predictions"])
            press = np.atleast_1d(expected["press"])
            ew = np.atleast_1d(expected["w"])
            np.testing.assert_allclose(actual.predictions, prediction, rtol=rtol, atol=atol)
            np.testing.assert_allclose(actual.press, press, rtol=rtol, atol=atol)
            w = w_statistics(actual.press, *x.shape, convention="author2024")
            stable = np.minimum(actual.press[1:], press[1:]) > (
                100 * np.finfo(float).eps * max(press.max(), actual.press.max())
            )
            stable |= (w == 0) & (ew == 0)  # exact zero-residual-df endpoint
            np.testing.assert_allclose(w[stable], ew[stable], rtol=rtol, atol=atol)
            np.testing.assert_array_equal(w > 0.9, ew > 0.9)
            assert select_wmax(w) == expected["wmax"] == expected["selected_rank"]
            assert int(np.sum(w > 0.9)) == expected["w_count"]
            assert len(actual.press) - 1 == expected["max_rank"]
            rows.append(
                dict(
                    case=case["name"],
                    method=name,
                    status="matched",
                    max_prediction_error=float(np.max(abs(actual.predictions - prediction))),
                    max_press_error=float(np.max(abs(actual.press - press))),
                    max_rank=expected["max_rank"],
                    wmax=select_wmax(w),
                    w_magnitude_excluded_components=(np.flatnonzero(~stable) + 1).tolist(),
                )
            )
    return dict(
        status="passed",
        cases=rows,
        rtol=rtol,
        atol=atol,
        fixture_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        provenance=fixture["provenance"],
        w_roundoff_policy="Magnitude excluded only for PRESS <= 100*eps*max(PRESS); "
        "all significance decisions, W counts and Wmax must match",
    )
