"""SC-islet mechanism: Hill gene-regulatory network with transcriptional bursting, coupled to a
gene-gated continuous-time Markov chain over cell states, with a weighted-particle growth layer.

States: Prog -> EndoProg -> EndoPrec -> {SCbeta, SCec, SSTHhex}. Edge EndoPrec -> SCalpha is
listed in the parameterization but carries no transitions (inactive_edges); SC-alpha cells in the
model are those present at day 0.

Parameter vector theta (13): log qmax (6 edges), log trigger_k (6 edges), log het_sigma.
The entries of inactive edges are not used.
"""
import json
import os

import numpy as np

PARAMS = os.path.join(os.path.dirname(__file__), "params.json")
NEUROG3_TARGETS = ["NEUROD1", "PAX4", "NKX2-2", "CHGA", "SLC30A8", "PCSK1", "RFX6"]


class SCisletMechanism:
    def __init__(self, data, params=PARAMS):
        p = json.load(open(params)) if isinstance(params, str) else params
        f = p["fixed"]
        self.init = p["init"]
        self.genes = data.genes
        self.states = f["states"]
        assert self.states == data.states
        self.idx = {g: i for i, g in enumerate(self.genes)}
        self.sidx = {s: i for i, s in enumerate(self.states)}
        self.ng, self.ns = len(self.genes), len(self.states)
        self.record_days = f["record_days"]
        self.T, self.dt = f["T"], f["dt"]
        self.h = f["hill_h"]
        self.gamma = np.array([f["gamma"][g] for g in self.genes])
        self.burst = np.array([f["burst_size"][g] for g in self.genes])
        self.jump_idx = np.array([self.idx[g] for g in f["jump_genes"]])
        self.snap_eps = f["snap_eps"]
        # graded production gate of each gene in each state, (n_genes, n_states)
        self.gmask = np.array([f["competence_gate"][g] for g in self.genes])
        self.kprod, self.kij, self.kh = f["kprod"], f["kij"], f["khalf"]
        # Notch input: 0 throughout, the gamma-secretase inhibitor XXI is in the stage-5 medium
        self.notch = f["notch_input"]
        self.tau_g, self.dosage_cycling, self.kappa_cc = f["tau_g"], f["dosage_cycling"], f["kappa_cc"]
        self.ext_sigma, self.growth_scale = f["ext_sigma"], f["growth_rate_scale"]
        self.cyc_frac = np.array([f["cycling_fraction"][s] for s in self.states])
        self.cyc_frac_day = np.array([f["cycling_fraction_by_day"][s] for s in self.states])
        self.competence = np.eye(self.ns)
        # decay of each gene weighted by the relaxed competence; the same rate gamma in every state
        self.decay_weight = np.ones((self.ns, self.ng))
        self.edges = [tuple(e) for e in f["edges"]]
        self.ne = len(self.edges)
        self.edge_gene_idx = [None if g is None else [self.idx[x] for x in g] for _, _, g in self.edges]
        self.inactive_edges = list(f["inactive_edges"])
        self.out_edges = {}
        for ei, (src, _, _) in enumerate(self.edges):
            if ei not in self.inactive_edges:
                self.out_edges.setdefault(self.sidx[src], []).append(ei)
        self.x0_pool = data.initial_cells()

    def theta0(self):
        i = self.init
        return np.concatenate([np.log(i["qmax"]), np.log(i["trigger_k"]), [np.log(i["het_sigma"])]])

    def unpack(self, theta):
        theta = np.asarray(theta, dtype=float)
        ne = self.ne
        return np.exp(theta[:ne]), np.exp(theta[ne:2 * ne]), float(np.exp(theta[2 * ne]))

    def hillp(self, x):
        return np.clip(x, 0, None) ** self.h

    @staticmethod
    def hillf(x_h, k_h):
        return x_h / (k_h + x_h)

    def gate(self, G, gene):
        return G @ self.gmask[self.idx[gene]]

    def drift(self, X, G):
        """dX/dt: gated basal production of every gene plus the regulatory terms, minus decay."""
        I, kp, kij, kh, hp, hf, gate = self.idx, self.kprod, self.kij, self.kh, self.hillp, self.hillf, self.gate
        dX = np.zeros_like(X)
        for g in self.genes:
            dX[:, I[g]] = kp[g] * gate(G, g)
        SOX9, HES1 = X[:, I["SOX9"]], X[:, I["HES1"]]
        NGN3, NKX22, CDX2 = X[:, I["NEUROG3"]], X[:, I["NKX2-2"]], X[:, I["CDX2"]]
        ARX, PAX4, LMX1A = X[:, I["ARX"]], X[:, I["PAX4"]], X[:, I["LMX1A"]]
        NKX61, PTF1A = X[:, I["NKX6-1"]], X[:, I["PTF1A"]]
        # Notch -> HES1, Notch -> SOX9, NEUROG3 -| SOX9
        dX[:, I["HES1"]] += kp["HES1_notch"] * self.notch * gate(G, "HES1")
        dX[:, I["SOX9"]] += kij["SOX9_notch"] * self.notch * gate(G, "SOX9")
        dX[:, I["SOX9"]] /= (1.0 + hf(hp(NGN3), kh["SOX9_NEUROG3"]))
        # SOX9 -> NEUROG3, NEUROG3 -> NEUROG3, HES1 -| NEUROG3
        dX[:, I["NEUROG3"]] += gate(G, "NEUROG3") * (
            kij["NEUROG3_SOX9"] * hf(hp(SOX9), kh["NEUROG3_SOX9"])
            + kij["NEUROG3_auto"] * hf(hp(NGN3), kh["NEUROG3_auto"])
        ) / (1.0 + hf(hp(HES1), kh["NEUROG3_HES1"]))
        # NEUROG3 -> direct targets
        for tgt in NEUROG3_TARGETS:
            dX[:, I[tgt]] += (kij[f"{tgt}_NEUROG3"] * gate(G, tgt) * hf(hp(NGN3), kh[f"{tgt}_NEUROG3"]))
        # ARX <-| PAX4, NKX2-2 -| ARX
        dX[:, I["PAX4"]] /= (1.0 + hf(hp(ARX), kh["PAX4_ARX"]))
        dX[:, I["ARX"]] /= (1.0 + hf(hp(PAX4), kh["ARX_PAX4"]) + hf(hp(NKX22), kh["ARX_NKX2-2"]))
        # NKX6-1 <-| PTF1A
        dX[:, I["NKX6-1"]] /= (1.0 + hf(hp(PTF1A), kh["NKX6-1_PTF1A"]))
        dX[:, I["PTF1A"]] /= (1.0 + hf(hp(NKX61), kh["PTF1A_NKX6-1"]))
        # NKX2-2, CDX2 -> LMX1A -> TPH1; ARX -> GCG
        dX[:, I["LMX1A"]] += (kij["LMX1A_NKX2-2_CDX2"] * gate(G, "LMX1A") * hf(hp(NKX22 + CDX2), kh["LMX1A_NKX2-2_CDX2"]))
        dX[:, I["TPH1"]] += (kij["TPH1_LMX1A"] * gate(G, "TPH1") * hf(hp(LMX1A), kh["TPH1_LMX1A"]))
        dX[:, I["GCG"]] += (kij["GCG_ARX"] * gate(G, "GCG") * hf(hp(ARX), kh["GCG_ARX"]))
        dX -= self.gamma[None, :] * np.clip(X, 0, None)
        return dX

    def noise(self, X, production):
        return np.sqrt(2 * np.clip(production, 0, None) / self.burst[None, :]
                       + self.gamma[None, :] * np.clip(X, 0, None) + 1e-8)

    def edge_shape(self, ei, X, trigger_k):
        """Edge 0: SOX9 activation with HES1 repression; other edges: Hill of the summed edge genes."""
        if ei == 0:
            sox9 = self.hillp(X[:, self.idx["SOX9"]])
            hes1 = self.hillp(X[:, self.idx["HES1"]])
            return (sox9 / (trigger_k ** self.h + sox9)) / (1.0 + self.hillf(hes1, self.kh["NEUROG3_HES1"]))
        score_h = self.hillp(X[:, self.edge_gene_idx[ei]].sum(axis=1))
        return score_h / (trigger_k ** self.h + score_h)

    def growth_rate(self, t):
        """Net growth rate of each state: growth_rate_scale x its cycling fraction, interpolated between record days."""
        f = np.array([np.interp(t, self.record_days, self.cyc_frac_day[i]) for i in range(self.ns)])
        return self.growth_scale * f

    def step_cell_cycle(self, in_g1, Z, dt, rng):
        p_cyc = self.cyc_frac[Z]
        rate = np.where(in_g1, 2 * self.kappa_cc * p_cyc, 2 * self.kappa_cc * (1 - p_cyc))
        flip = rng.random(len(Z)) < (1 - np.exp(-rate * dt))
        return np.where(flip, ~in_g1, in_g1)

    def sample_x0(self, N, seed):
        x, cyc, z = self.x0_pool
        pick = np.random.default_rng(seed).choice(len(z), size=N, replace=True)
        return x[pick].astype(float).copy(), ~cyc[pick].copy(), z[pick].copy()

    def simulate(self, theta, N, seed, qmax_correction=None, record_days=None):
        """Returns {day: (X (N, 45) normalized expression, Z (N,) state index, w (N,) growth weight)}.

        Transitions fire only in G1. Genes in jump_genes are advanced by the exact compound-Poisson
        burst process (with values below snap_eps set to 0) instead of the diffusion step."""
        qmax, trigger_k, het_sigma = self.unpack(theta)
        if qmax_correction is not None:
            qmax = qmax * np.asarray(qmax_correction)
        record_days = self.record_days if record_days is None else record_days
        X, in_g1, Z = self.sample_x0(N, seed)
        rng = np.random.default_rng(seed)
        dt = self.dt
        nsteps = int(round(self.T / dt))
        w = np.ones(N)
        ext = rng.lognormal(mean=-0.5 * self.ext_sigma ** 2, sigma=self.ext_sigma, size=(N, 1))
        G = self.competence[Z].copy()
        het = np.ones((self.ne, N))
        for ei in range(self.ne):
            het[ei] = rng.lognormal(mean=0.0, sigma=het_sigma, size=N)
        record_steps = {int(round(d / dt)): d for d in record_days}
        snapshots = {}
        t = 0.0
        for step in range(nsteps + 1):
            if step in record_steps:
                snapshots[record_steps[step]] = (X.copy(), Z.copy(), w.copy())
            if step == nsteps:
                break
            G += (self.competence[Z] - G) * (dt / self.tau_g)
            gam = self.gamma[None, :] * (G @ self.decay_weight)
            production = self.drift(X, G) + gam * np.clip(X, 0, None)
            production *= np.where(in_g1, 1.0, self.dosage_cycling)[:, None] * ext
            noise = self.noise(X, production)
            dX = production - gam * np.clip(X, 0, None)
            X_new = X + dX * dt + noise * rng.normal(size=X.shape) * np.sqrt(dt)
            np.clip(X_new, 0, None, out=X_new)
            for gi in self.jump_idx:
                lam = np.clip(production[:, gi], 0, None) / self.burst[gi] * dt
                jump = rng.gamma(rng.poisson(lam).astype(float), self.burst[gi])
                newval = X[:, gi] * np.exp(-gam[:, gi] * dt) + jump
                newval[newval < self.snap_eps] = 0.0
                X_new[:, gi] = newval
            X = X_new
            in_g1 = self.step_cell_cycle(in_g1, Z, dt, rng)
            for s_idx, e_idxs in self.out_edges.items():
                mask = (Z == s_idx) & in_g1
                if not mask.any():
                    continue
                rates = np.array([qmax[ei] * self.edge_shape(ei, X, trigger_k[ei]) * het[ei] for ei in e_idxs])
                rates = np.clip(rates[:, mask], 0, None)
                qtot = rates.sum(axis=0)
                do_trans = rng.random(mask.sum()) < (1 - np.exp(-qtot * dt))
                if do_trans.any():
                    if len(e_idxs) == 1:
                        choice = np.zeros(do_trans.sum(), dtype=int)
                    else:
                        cum = np.cumsum(rates[:, do_trans] / np.clip(qtot[do_trans], 1e-12, None), axis=0)
                        choice = np.argmax(rng.random(do_trans.sum())[None, :] < cum, axis=0)
                    Z[np.where(mask)[0][do_trans]] = [self.sidx[self.edges[e_idxs[c]][1]] for c in choice]
            w *= np.exp(self.growth_rate(t)[Z] * dt)
            w /= w.mean()
            t += dt
        return snapshots

    def state_fractions(self, snapshots, days):
        """Growth-weighted percent of cells in each state, one row per day."""
        rows = []
        for d in days:
            _, Z, w = snapshots[d]
            tot = np.array([w[Z == i].sum() for i in range(self.ns)])
            rows.append(tot / tot.sum() * 100)
        return np.array(rows)
