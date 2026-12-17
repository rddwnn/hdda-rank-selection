"""Strict configuration validation to catch accidental protocol changes."""

import math
from pathlib import Path

import yaml

from gabriel_rank.data.synthetic import GENERATORS, NOISES
from gabriel_rank.methods.gabriel import METHODS

REQUIRED = {
    "name",
    "stage",
    "generator",
    "seed",
    "repetitions",
    "snrs",
    "noises",
    "scenarios",
    "methods",
    "preprocessing",
    "shrinkage",
    "w_convention",
    "threshold",
    "max_rank",
    "rtol",
    "validation_status",
}


def integer(value, minimum):
    return isinstance(value, int) and not isinstance(value, bool) and value >= minimum


def validate(config):
    c = config
    optional = {"shared_svd", "solver"}
    if c.get("solver", "svd") not in ("gram", "svd"):
        raise ValueError("Invalid solver")
    if c.get("solver") == "gram" and not c["shrinkage"].startswith("author2024"):
        raise ValueError("Gram requires the author protocol")
    if not isinstance(c, dict) or REQUIRED - set(c) or set(c) - REQUIRED - optional:
        raise ValueError(
            f"Configuration requires {sorted(REQUIRED)}; optional: {sorted(optional)}"
        )
    if "shared_svd" in c and not isinstance(c["shared_svd"], bool):
        raise ValueError("shared_svd must be boolean")
    if not isinstance(c["name"], str) or not c["name"]:
        raise ValueError("name must be a nonempty string")
    if c["stage"] not in ("reproduction", "extension") or c["generator"] not in GENERATORS:
        raise ValueError("Invalid stage/generator")
    if (c["stage"] == "reproduction") != (c["generator"] == "lrsim"):
        raise ValueError("Reproduction requires lrsim; extension requires normalized")
    if not integer(c["seed"], 0) or not integer(c["repetitions"], 1):
        raise ValueError("Invalid seed/repetitions")
    for field, allowed in (("noises", NOISES), ("methods", METHODS)):
        values = c[field]
        if not isinstance(values, list) or not values or len(set(values)) != len(values):
            raise ValueError(f"{field} must be a nonempty unique list")
        if set(values) - set(allowed):
            raise ValueError(f"Unknown {field}")
    if c["stage"] == "reproduction" and c["noises"] != ["gaussian"]:
        raise ValueError("Paper reproduction uses Gaussian noise only")
    if (
        not isinstance(c["snrs"], list)
        or not c["snrs"]
        or len(set(c["snrs"])) != len(c["snrs"])
    ):
        raise ValueError("snrs must be a nonempty unique list")
    if any(
        not isinstance(s, (float, int)) or not math.isfinite(s) or s <= 0 for s in c["snrs"]
    ):
        raise ValueError("SNR must be finite and positive")
    author = c["shrinkage"] in ("author2024", "author2024_common")
    if author:
        if c["preprocessing"] != "author_scale" or c["w_convention"] != "author2024":
            raise ValueError(
                "Author profile requires author_scale preprocessing and author2024 W"
            )
    elif c["preprocessing"] != "none" or c["shrinkage"] != "guide":
        raise ValueError("Unsupported preprocessing/shrinkage combination")
    if c["w_convention"] not in ("guide_uncentered", "ek_centered", "author2024"):
        raise ValueError("Unknown W convention")
    if c["threshold"] != 0.9:
        raise ValueError("The study fixes Wmax threshold at 0.9")
    if c["rtol"] is not None and (not math.isfinite(c["rtol"]) or c["rtol"] < 0):
        raise ValueError("rtol must be null or finite nonnegative")
    if not isinstance(c["validation_status"], str):
        raise ValueError("validation_status must be a string")
    if not isinstance(c["scenarios"], list) or not c["scenarios"]:
        raise ValueError("At least one scenario required")
    seen = set()
    for s in c["scenarios"]:
        if set(s) != {"n", "p", "rank"} or not all(integer(s[k], 3) for k in ("n", "p")):
            raise ValueError("Scenario requires integer n,p >= 3 and rank")
        key = (s["n"], s["p"], s["rank"])
        if key in seen:
            raise ValueError("Duplicate scenario")
        seen.add(key)
        if not integer(s["rank"], 0) or s["rank"] >= min(s["n"], s["p"]):
            raise ValueError("Invalid true rank")
        if "heteroskedastic" in c["noises"] and s["p"] % 2:
            raise ValueError("Heteroskedastic columns must form equal groups")
        if c["max_rank"] is not None and not (
            integer(c["max_rank"], 1)
            and c["max_rank"] <= min(s["n"], s["p"]) - (1 if author else 2)
        ):
            raise ValueError("Candidate rank exceeds common method range")
    return c


def read_config(path):
    return validate(yaml.safe_load(Path(path).read_text()))
