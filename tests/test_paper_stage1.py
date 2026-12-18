"""Stage-1 outputs from the paper's fitted parameters must be bit-identical to the populations used in the paper
(sha256 of core float32 + state int64, n = 3000)."""
import hashlib
import importlib
import json
import os

import numpy as np

from mecogen.paper import fitted_stage1

REF = json.load(open(os.path.join(os.path.dirname(__file__), "reference", "paper_stage1.json")))


def _sha(X, Z):
    return hashlib.sha256(np.ascontiguousarray(X, np.float32).tobytes() + np.ascontiguousarray(Z, np.int64).tobytes()).hexdigest()


def _check(dataset):
    S = importlib.import_module(f"mecogen.stage1.{dataset}")
    loaded = {}
    for r in REF[dataset].values():
        if r["split"] not in loaded:
            loaded[r["split"]] = S.load(fitted_stage1(dataset, r["split"]))
        X, Z = loaded[r["split"]].predict(r["day"], n=3000, seed=r["seed"])
        assert _sha(X, Z) == r["sha256"], (dataset, r)


def test_ipsc():
    _check("ipsc")


def test_mef():
    _check("mef")


def test_scislet():
    _check("scislet")


if __name__ == "__main__":
    for ds in REF:
        _check(ds)
        print(f"{ds}: passed")
