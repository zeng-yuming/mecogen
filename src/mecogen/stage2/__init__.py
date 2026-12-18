"""Stage 2: downstream-gene generator conditioned on Stage-1 core genes and states.
Y = B * A, with B from the joint occurrence model and A from the joint magnitude model."""
import numpy as np
import torch

from .flow import FlowVelocityNet, fit_flow, sample_flow
from .mask import JointMaskDiffusionNet, cosine_alpha_bar, fit_mask, sample_mask


def clean(Y):
    return np.clip(np.nan_to_num(np.asarray(Y, np.float64), nan=0.0, posinf=0.0, neginf=0.0), 0, None)


class Generator:
    def __init__(self, mask, flow):
        self.mask, self.flow = mask, flow

    @classmethod
    def fit(cls, state, core, Y, n_states, core_raw=None, lambda_ot=0.0, mask_steps=60000, flow_steps=30000,
            mask_seed=2, flow_seed=3, device=None, logfn=print):
        """state (n,), core (n, n_core) as fed to Stage 2, Y (n, n_genes) downstream expression."""
        mask = fit_mask(state, core, Y > 0, n_states, n_steps=mask_steps, seed=mask_seed, device=device, logfn=logfn)
        flow = fit_flow(state, core, Y, n_states, core_raw_tr=core_raw, lambda_ot=lambda_ot, mask_model=mask,
                        n_steps=flow_steps, seed=flow_seed, device=device, logfn=logfn)
        return cls(mask, flow)

    def sample(self, state, core, seed, flow_seed=None):
        """Mask sampled with `seed`, magnitudes with `flow_seed` (default seed + 1)."""
        state, core = np.asarray(state, np.int64), np.asarray(core, np.float32)
        B = sample_mask(self.mask, state, core, seed=seed)
        A = sample_flow(self.flow, B, state, core, seed=seed + 1 if flow_seed is None else flow_seed)
        return clean(B * A).astype(np.float32)

    def to(self, device):
        device = torch.device(device)
        for m in (self.mask, self.flow):
            m["model"] = m["model"].to(device)
            m["device"] = device
        self.mask["alpha_bar"] = self.mask["alpha_bar"].to(device)
        return self

    def save(self, path):
        torch.save({"mask": {"state_dict": self.mask["model"].state_dict(), "t_diff": self.mask["t_diff"],
                             "n_genes": self.mask["n_genes"]},
                    "flow": {"state_dict": self.flow["model"].state_dict(), "n_genes": self.flow["n_genes"],
                             "mag_mean": torch.from_numpy(self.flow["mag_mean"]),
                             "mag_std": torch.from_numpy(self.flow["mag_std"]),
                             "lambda_ot": float(self.flow.get("lambda_ot", 0.0))}}, path)

    @classmethod
    def load(cls, path, device=None):
        device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ck = torch.load(path, map_location="cpu", weights_only=True)
        m, f = ck["mask"], ck["flow"]
        n_states, mask_core = _dims(m["state_dict"], m["n_genes"], 32 + 16)
        mnet = JointMaskDiffusionNet(m["n_genes"], n_states, mask_core)
        mnet.load_state_dict(m["state_dict"])
        n_states_f, flow_core = _dims(f["state_dict"], 2 * f["n_genes"], 32 + 16)
        fnet = FlowVelocityNet(f["n_genes"], n_states_f, flow_core)
        fnet.load_state_dict(f["state_dict"])
        mask = {"model": mnet.to(device).eval(), "alpha_bar": cosine_alpha_bar(m["t_diff"], device),
                "t_diff": m["t_diff"], "device": device, "n_genes": m["n_genes"]}
        flow = {"model": fnet.to(device).eval(), "mag_mean": f["mag_mean"].numpy(), "mag_std": f["mag_std"].numpy(),
                "device": device, "n_genes": f["n_genes"], "lambda_ot": f["lambda_ot"]}
        return cls(mask, flow)


def _dims(sd, n_other, n_emb):
    n_states = sd["state_emb.weight"].shape[0]
    return n_states, sd["net.0.weight"].shape[1] - n_other - n_emb
