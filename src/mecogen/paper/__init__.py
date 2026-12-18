"""Settings, scoring and fitted Stage-1 parameters used for the paper's results."""
import json
import os

FITTED = os.path.join(os.path.dirname(__file__), "fitted")


def fitted_stage1(dataset, split="main"):
    """Fitted Stage-1 parameters used in the paper ({"train_days", "theta"[, "qmax_correction"]}),
    to pass to mecogen.stage1.<dataset>.load()."""
    return json.load(open(os.path.join(FITTED, f"{dataset}_{split}.json")))
