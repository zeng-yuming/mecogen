"""Joint occurrence model: conditional discrete diffusion over the binary activation mask of all
downstream genes, conditioned on core-gene expression and cell state."""
import time

import numpy as np
import torch
import torch.nn as nn


def sinusoidal_embed(t, dim, device):
    half = dim // 2
    freqs = torch.exp(-np.log(10000) * torch.arange(half, device=device).float() / half)
    args = t.float()[:, None] * freqs[None, :]
    return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class JointMaskDiffusionNet(nn.Module):
    def __init__(self, n_genes, n_states, core_dim, time_dim=32, state_dim=16, hidden=256):
        super().__init__()
        self.time_dim = time_dim
        self.state_emb = nn.Embedding(n_states, state_dim)
        self.net = nn.Sequential(
            nn.Linear(n_genes + time_dim + state_dim + core_dim, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, n_genes),
        )

    def forward(self, b_tau, tau, z, core_x):
        temb = sinusoidal_embed(tau, self.time_dim, b_tau.device)
        return self.net(torch.cat([b_tau, temb, self.state_emb(z), core_x], dim=-1))


def cosine_alpha_bar(t_diff, device, s_=0.008):
    steps = torch.arange(t_diff + 1, dtype=torch.float64)
    f = torch.cos((steps / t_diff + s_) / (1 + s_) * np.pi / 2) ** 2
    return (f / f[0]).to(device=device, dtype=torch.float32)


def fit_mask(state_tr, core_tr, B_tr, n_states, t_diff=50, n_steps=60000, batch_size=4096, seed=1,
             device=None, logfn=print):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    n_genes, core_dim = B_tr.shape[1], core_tr.shape[1]
    alpha_bar = cosine_alpha_bar(t_diff, device)
    model = JointMaskDiffusionNet(n_genes, n_states, core_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps)
    B_t = torch.tensor(B_tr.astype(np.float32), device=device)
    Z_t = torch.tensor(state_tr, dtype=torch.long, device=device)
    core_t = torch.tensor(core_tr, dtype=torch.float32, device=device)
    n_train = B_t.shape[0]
    t1, recent = time.time(), []
    for step in range(1, n_steps + 1):
        idx = torch.randint(0, n_train, (batch_size,), device=device)
        b0, z, cx = B_t[idx], Z_t[idx], core_t[idx]
        tau = torch.randint(1, t_diff + 1, (batch_size,), device=device)
        retain = torch.rand_like(b0) < alpha_bar[tau][:, None]
        fresh = (torch.rand_like(b0) < 0.5).float()
        b_tau = torch.where(retain, b0, fresh)
        loss = nn.functional.binary_cross_entropy_with_logits(model(b_tau, tau, z, cx), b0)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        recent.append(loss.item())
        if step % 10000 == 0:
            logfn(f"mask step {step}/{n_steps} loss {np.mean(recent[-1000:]):.4f} ({time.time() - t1:.0f}s)")
    model.eval()
    return {"model": model, "alpha_bar": alpha_bar, "t_diff": t_diff, "device": device, "n_genes": n_genes}


@torch.no_grad()
def sample_mask(mask_model, state, core_X, seed=0):
    """Ancestral sampling from pure noise."""
    model, alpha_bar, t_diff, device = (mask_model["model"], mask_model["alpha_bar"],
                                        mask_model["t_diff"], mask_model["device"])
    n_genes, n = mask_model["n_genes"], len(state)
    g = torch.Generator(device=device).manual_seed(seed)
    z = torch.tensor(state, dtype=torch.long, device=device)
    core_t = torch.tensor(core_X, dtype=torch.float32, device=device)
    b_tau = (torch.rand((n, n_genes), generator=g, device=device) < 0.5).float()
    for tau in range(t_diff, 0, -1):
        tau_t = torch.full((n,), tau, device=device, dtype=torch.long)
        p0_hat = torch.sigmoid(model(b_tau, tau_t, z, core_t))
        ab_prev = alpha_bar[tau - 1]
        p_renoise = p0_hat * ab_prev + 0.5 * (1 - ab_prev)
        b_tau = (torch.rand((n, n_genes), generator=g, device=device) < p_renoise).float()
    return b_tau.cpu().numpy().astype(bool)
