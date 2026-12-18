"""MEF-to-iPSC reprogramming mechanism: Hill gene-regulatory network with transcriptional bursting
(41 genes), coupled to a gene-gated continuous-time Markov chain over 6 cell states, with serum/2i
culture arms after the day-8.25 media split and state-dependent growth/death carried as particle
weights.

Parameter vector theta (33): log qmax (6 edges), log leak, log het_sigma, log trigger_k (6 edges),
log kappa_2i, log kappa_serum, log kappa_serum_epi, beta (6 edges), growth r_max (5 states),
growth t0 (5 states).
"""
import json
import os

import numpy as np

PARAMS = os.path.join(os.path.dirname(__file__), "params.json")


class MEFMechanism:
    def __init__(self, data, params=PARAMS):
        p = json.load(open(params)) if isinstance(params, str) else params
        f = p["fixed"]
        self.init = p["init"]
        self.genes, self.states = f["genes"], f["states"]
        assert self.genes == data.genes and self.states == data.states
        self.idx = {g: i for i, g in enumerate(self.genes)}
        self.sidx = {s: i for i, s in enumerate(self.states)}
        self.ng, self.ns = len(self.genes), len(self.states)
        self.record_days = f["record_days"]
        self.T, self.dt = f["T"], f["dt"]
        self.t_dox_off, self.t_split = f["t_dox_off"], f["t_split"]
        self.h = f["hill_h"]
        self.gamma = np.full(self.ng, f["gamma"])
        self.decay_mult = np.ones((self.ns, self.ng))
        for g, m in f["decay_state_mult"].items():
            self.decay_mult[:, self.idx[g]] = m
        self.kprod, self.kij = f["kprod"], f["kij"]
        self.KH = {k: v ** self.h for k, v in f["k_half"].items()}
        self.burst = np.array([f["burst_rate"][g] for g in self.genes])
        self.snap_eps = f["snap_eps"]
        self.tau_g, self.dosage_cycling, self.kappa_cc = f["tau_g"], f["dosage_cycling"], f["kappa_cc"]
        self.cyc_frac = np.array([f["cycling_fraction"][s] for s in self.states])
        self.frac_2i = f["frac_2i"]
        self.edges = [tuple(e) for e in f["edges"]]
        self.ne = len(self.edges)
        self.edge_genes = [None if e[2] is None else np.array([self.idx[g] for g in e[2]]) for e in self.edges]
        self.edge_h = np.full(self.ne, self.h)
        self.out_edges = {}
        for ei, (src, _, _) in enumerate(self.edges):
            self.out_edges.setdefault(self.sidx[src], []).append(ei)
        ke = f["kappa_edges"]
        self.e_2i, self.e_serum, self.e_serum_epi = ke["2i"], ke["serum"], ke["serum_epi"]
        self.growth_states = f["growth_states"]
        self.tau_growth, self.r_max_clip, self.t0_clip = f["tau_growth"], f["r_max_clip"], f["t0_clip"]
        self.r_max2 = np.zeros(self.ns)
        self.t02 = np.full(self.ns, f["growth_phase2_t0_default"])
        for s, v in f["growth_phase2"].items():
            self.r_max2[self.sidx[s]], self.t02[self.sidx[s]] = v["r_max"], v["t0"]
        self.x0_pool = data.initial_cells()

    def theta0(self):
        i = self.init
        return np.concatenate([i["log_qmax"], [i["log_leak"], i["log_het_sigma"]], i["log_trigger_k"],
                               [i["log_kappa_2i"], i["log_kappa_serum"], i["log_kappa_serum_epi"]], i["beta"],
                               i["growth_r_max"], i["growth_t0"]])

    def unpack(self, theta):
        ne, nk = self.ne, len(self.growth_states)
        qmax, leak, het_sigma = np.exp(theta[:ne]), np.exp(theta[ne]), np.exp(theta[ne + 1])
        trigger_k = np.exp(theta[ne + 2:2 * ne + 2])
        k2i, kser, kser_epi = np.exp(theta[2 * ne + 2]), np.exp(theta[2 * ne + 3]), np.exp(theta[2 * ne + 4])
        beta = theta[2 * ne + 5:3 * ne + 5]
        r_max, t0 = np.zeros(self.ns), np.full(self.ns, 10.0)
        g0 = 3 * ne + 5
        for k, s in enumerate(self.growth_states):
            r_max[self.sidx[s]] = np.clip(theta[g0 + k], -self.r_max_clip, self.r_max_clip)
            t0[self.sidx[s]] = np.clip(theta[g0 + nk + k], *self.t0_clip)
        return qmax, leak, het_sigma, trigger_k, k2i, kser, kser_epi, beta, r_max, t0

    def hillp(self, x):
        return np.clip(x, 0, None) ** self.h

    @staticmethod
    def hillf(x_h, K_h):
        return x_h / (K_h + x_h)

    def u_dox(self, t):
        return 1.0 * (t < self.t_dox_off)

    def drift(self, X, G, t):
        """dX/dt (production minus first-order decay) for competence G (N, 6)."""
        I, kp, kij, KH, gam, hp, hf = self.idx, self.kprod, self.kij, self.KH, self.gamma, self.hillp, self.hillf
        dX = np.zeros_like(X)
        g_str, g_met, g_ips, g_tro, g_neu, g_epi = G[:, 0], G[:, 1], G[:, 2], G[:, 3], G[:, 4], G[:, 5]
        x = {g: X[:, i] for g, i in I.items()}
        u = self.u_dox(t)
        h_oskm = hp(x["Pou5f1"] + x["Sox2"] + x["Klf4"] + x["Myc"])
        h_tfap4, h_myc, h_cbfa, h_klf4 = hp(x["Tfap4"]), hp(x["Myc"]), hp(x["Cbfa2t3"]), hp(x["Klf4"])
        h_klfmyc, h_irfovol = hp(x["Klf4"] + x["Myc"]), hp(x["Irf6"] + x["Ovol1"])
        h_rcantfap4, h_tfcp = hp(x["Rcan1"] + x["Tfap4"]), hp(x["Tfcp2l1"])
        h_cdx2, h_elf5, h_nanog = hp(x["Cdx2"]), hp(x["Elf5"]), hp(x["Nanog"])
        h_gli2, h_ovol1, h_snai1 = hp(x["Gli2"]), hp(x["Ovol1"]), hp(x["Snai1"])
        h_met_proxy = hp(x["Cdh1"] + x["Epcam"])

        # OSKM: doxycycline-driven transgene plus an endogenous term in iPS cells
        for g in ("Pou5f1", "Sox2", "Klf4", "Myc"):
            dX[:, I[g]] = kp[f"{g}_dox"] * u + kp[f"{g}_endo"] * g_ips - gam[I[g]] * x[g]
        dX[:, I["Cbfa2t3"]] = (kij["Cbfa2t3_OSKM"] * hf(h_oskm, KH["Cbfa2t3_OSKM"])
                               + kij["Cbfa2t3_Gli2"] * hf(h_gli2, KH["Cbfa2t3_Gli2"]) - gam[I["Cbfa2t3"]] * x["Cbfa2t3"])
        dX[:, I["Ovol1"]] = (kij["Ovol1_OSKM"] * hf(h_oskm, KH["Ovol1_OSKM"])
                             + kij["Ovol1_Tfap4"] * hf(h_tfap4, KH["Ovol1_Tfap4"]) - gam[I["Ovol1"]] * x["Ovol1"])
        dX[:, I["Nanog"]] = ((kij["Nanog_OSKM"] * hf(h_oskm, KH["Nanog_OSKM"])
                              + kij["Nanog_Tfap4"] * hf(h_tfap4, KH["Nanog_Tfap4"])
                              + kij["Nanog_IrfOvol"] * hf(h_irfovol, KH["Nanog_IrfOvol"]))
                             / (1 + h_cdx2 / KH["Nanog_by_Cdx2"]) - gam[I["Nanog"]] * x["Nanog"])
        dX[:, I["Tfap4"]] = (kp["Tfap4_basal"] * g_met + kij["Tfap4_KlfMyc"] * hf(h_klfmyc, KH["Tfap4_KlfMyc"])
                             + kij["Tfap4_Gli2"] * hf(h_gli2, KH["Tfap4_Gli2"]) - gam[I["Tfap4"]] * x["Tfap4"])
        dX[:, I["Taf1c"]] = (kp["Taf1c_basal"] * (g_str + g_met) + kij["Taf1c_Myc"] * hf(h_myc, KH["Taf1c_Myc"])
                             - gam[I["Taf1c"]] * x["Taf1c"])
        dX[:, I["Irf6"]] = (kij["Irf6_Tfap4"] * hf(h_tfap4, KH["Irf6_Tfap4"])
                            + kij["Irf6_Ovol1"] * hf(h_ovol1, KH["Irf6_Ovol1"]) - gam[I["Irf6"]] * x["Irf6"])
        dX[:, I["Gli2"]] = (kij["Gli2_Cbfa2t3"] * hf(h_cbfa, KH["Gli2_Cbfa2t3"])
                            + kij["Gli2_Tfap4"] * hf(h_tfap4, KH["Gli2_Tfap4"]) - gam[I["Gli2"]] * x["Gli2"])
        dX[:, I["Rcan1"]] = kp["Rcan1"] * g_str - gam[I["Rcan1"]] * x["Rcan1"]
        dX[:, I["Tead4"]] = kij["Tead4_RcanTfap4"] * hf(h_rcantfap4, KH["Tead4_RcanTfap4"]) - gam[I["Tead4"]] * x["Tead4"]

        # MET switch
        dX[:, I["Snai1"]] = (kp["Snai1_basal"] * (g_str + g_met + g_epi)
                             / ((1 + hp(x["Sox2"] + x["Pou5f1"]) / KH["Snai1_by_SoxPou"]) * (1 + h_snai1 / KH["Snai1_auto"]))
                             - gam[I["Snai1"]] * x["Snai1"])
        for g in ("Zeb1", "Zeb2"):
            dX[:, I[g]] = ((kp[g] * g_str + kij[f"{g}_Snai1"] * hf(h_snai1, KH[f"{g}_Snai1"]))
                           / (1 + h_met_proxy / KH[f"{g}_by_MET"]) - gam[I[g]] * x[g])
        for g in ("Snai2", "Twist1"):
            dX[:, I[g]] = kp[g] * g_str - gam[I[g]] * x[g]
        dX[:, I["Cdh1"]] = ((kij["Cdh1_Klf4"] * hf(h_klf4, KH["Cdh1_Klf4"]) + kp["Cdh1_basal"] * (g_met + g_epi))
                            / (1 + hp(x["Snai1"] + x["Snai2"] + x["Zeb2"]) / KH["Cdh1_by_EMT"]) - gam[I["Cdh1"]] * x["Cdh1"])
        dX[:, I["Epcam"]] = kp["Epcam"] * (g_met + g_epi) - gam[I["Epcam"]] * x["Epcam"]

        # late pluripotency
        dX[:, I["Esrrb"]] = (kij["Esrrb_Tfcp2l1"] * hf(h_tfcp, KH["Esrrb_Tfcp2l1"]) + kp["Esrrb_basal"] * g_ips
                             - gam[I["Esrrb"]] * x["Esrrb"])
        for g in ("Sall4", "Tfcp2l1", "Stat3"):
            dX[:, I[g]] = kp[g] * g_ips - gam[I[g]] * x[g]

        # trophoblast branch (Nanog and Cdx2 repress each other)
        dX[:, I["Cdx2"]] = ((kij["Cdx2_Elf5"] * hf(h_elf5, KH["Cdx2_Elf5"]) + kp["Cdx2_basal"] * (g_str + g_tro + g_epi))
                            / (1 + h_nanog / KH["Cdx2_by_Nanog"]) - gam[I["Cdx2"]] * x["Cdx2"])
        dX[:, I["Elf5"]] = (kij["Elf5_Cdx2"] * hf(h_cdx2, KH["Elf5_Cdx2"]) + kp["Elf5_basal"] * (g_tro + g_epi)
                            - gam[I["Elf5"]] * x["Elf5"])
        dX[:, I["Gata3"]] = kp["Gata3"] * (g_tro + g_epi) - gam[I["Gata3"]] * x["Gata3"]

        # state markers without gene-gene regulation
        for g in ("Pax6", "Sox1", "Nes"):
            dX[:, I[g]] = kp[g] * g_neu - gam[I[g]] * x[g]
        for g in ("Col1a1", "Col1a2", "Thy1", "Pdgfra"):
            dX[:, I[g]] = kp[g] * g_str - gam[I[g]] * x[g]
        for g in ("Dmrtc2", "Zic3", "Pou3f1"):
            dX[:, I[g]] = kp[g] * (g_met + g_ips) - gam[I[g]] * x[g]
        for g in ("Id3", "Nfix", "Nfic", "Prrx1"):
            dX[:, I[g]] = kp[g] * g_str - gam[I[g]] * x[g]
        return dX

    def edge_shape(self, ei, t, X, trigger_k):
        """Gate in [0, 1): doxycycline pulse for edge 0, else Hill function of the summed marker genes."""
        gi = self.edge_genes[ei]
        if gi is None:
            u = self.u_dox(t)
            return np.full(X.shape[0], u / (u + trigger_k))
        hh = self.edge_h[ei]
        score_h = X[:, gi].sum(axis=1) ** hh
        return score_h / (trigger_k ** hh + score_h)

    def growth_rate(self, t, r_max, t0):
        """Per-state net growth rate: two sigmoid phases."""
        tau = self.tau_growth
        rate = r_max / (1.0 + np.exp(-(t - t0) / tau))
        return rate + self.r_max2 / (1.0 + np.exp(-(t - self.t02) / tau))

    def step_cell_cycle(self, in_g1, Z, dt, rng):
        p_cyc = self.cyc_frac[Z]
        rate = np.where(in_g1, 2 * self.kappa_cc * p_cyc, 2 * self.kappa_cc * (1 - p_cyc))
        flip = rng.random(len(Z)) < (1 - np.exp(-rate * dt))
        return np.where(flip, ~in_g1, in_g1)

    def sample_x0(self, N, seed):
        """Day-0 cells bootstrapped from the day-0 population, all Stromal; culture arm
        (1 = 2i, 0 = serum) is 2i with probability frac_2i."""
        x, cyc = self.x0_pool
        rng = np.random.default_rng(seed)
        boot = rng.choice(len(x), size=N, replace=True)
        x0 = np.clip(x[boot].astype(float), 0, None)
        z0 = np.full(N, self.sidx["Stromal"], dtype=int)
        cond = (rng.random(N) < self.frac_2i).astype(int)
        return x0, ~cyc[boot], z0, cond

    def simulate(self, theta, N, seed, record_days=None):
        """Returns ({day: (X (N, 41) normalized expression, Z (N,) state index, w (N,) weight)}, cond (N,))."""
        qmax, leak, het_sigma, trigger_k, k2i, kser, kser_epi, beta, r_max, t0 = self.unpack(theta)
        record_days = self.record_days if record_days is None else record_days
        X, in_g1, Z, cond = self.sample_x0(N, seed)
        rng = np.random.default_rng(seed)
        dt = self.dt
        nsteps = int(round(self.T / dt))
        is_2i = (cond == 1).astype(float)
        is_serum = 1.0 - is_2i
        competence = np.eye(self.ns)
        G = competence[Z].copy()
        het = np.ones((self.ne, N))   # per-cell lognormal rate heterogeneity on the gene-gated edges
        for ei in range(1, self.ne):
            het[ei] = rng.lognormal(mean=0.0, sigma=het_sigma, size=N)
        w = np.ones(N)
        gamma_row = self.gamma[None, :]
        record_steps = {int(round(d / dt)): d for d in record_days}
        snapshots = {}
        t = 0.0
        for step in range(nsteps + 1):
            if step in record_steps:
                snapshots[record_steps[step]] = (X.copy(), Z.copy(), w.copy())
            if step == nsteps:
                break
            G = G + (competence[Z] - G) * (dt / self.tau_g)
            Xc = np.clip(X, 0, None)
            production = self.drift(X, G, t) + gamma_row * Xc
            production = production * np.where(in_g1, 1.0, self.dosage_cycling)[:, None]
            gamma_cell = gamma_row * (G @ self.decay_mult)
            # Gaussian increment of the diffusion approximation: unused, because every gene follows the
            # exact burst process below, but part of the model's random stream
            rng.normal(size=X.shape)
            # bursts: Poisson arrivals at rate production * b, Exp(b) sizes; values below snap_eps snap to 0
            b = self.burst[None, :]
            n_bursts = rng.poisson(np.clip(production, 0, None) * b * dt)
            jump = rng.gamma(n_bursts, 1.0 / b)
            X = X * np.exp(-gamma_cell * dt) + jump
            X[X < self.snap_eps] = 0.0
            in_g1 = self.step_cell_cycle(in_g1, Z, dt, rng)

            # edge rate: qmax * gate * het + beta * t; edge 0 adds a leak, and the culture-arm terms
            # (2i: MET->IPS; serum: Epithelial->Neural and MET->Epithelial) ramp up linearly after the split
            ramp = max(t - self.t_split, 0.0)
            for s_idx, e_idxs in self.out_edges.items():
                mask = Z == s_idx
                if not mask.any():
                    continue
                rows = []
                for ei in e_idxs:
                    r = qmax[ei] * self.edge_shape(ei, t, X, trigger_k[ei]) * het[ei] + beta[ei] * t
                    if ei == 0:
                        r = r + leak
                    if ei == self.e_2i:
                        r = r + k2i * is_2i * ramp
                    if ei == self.e_serum:
                        r = r + kser * is_serum * ramp
                    if ei == self.e_serum_epi:
                        r = r + kser_epi * is_serum * ramp
                    rows.append(r)
                rates = np.clip(np.array(rows), 0, None)[:, mask]
                qtot = rates.sum(axis=0)
                do_trans = rng.random(mask.sum()) < 1 - np.exp(-qtot * dt)
                if do_trans.any():
                    if len(e_idxs) == 1:
                        choice = np.zeros(do_trans.sum(), dtype=int)
                    else:
                        cum = np.cumsum(rates[:, do_trans] / np.clip(qtot[do_trans], 1e-12, None), axis=0)
                        choice = np.argmax(rng.random(do_trans.sum())[None, :] < cum, axis=0)
                    Z[np.where(mask)[0][do_trans]] = [self.sidx[self.edges[e_idxs[c]][1]] for c in choice]

            # growth/death as particle weights, dw/dt = r_Z(t) w (renormalized to mean 1)
            w *= np.exp(self.growth_rate(t, r_max, t0)[Z] * dt)
            w /= w.mean()
            t += dt
        return snapshots, cond

    def state_fractions(self, snapshots, cond, days):
        """Growth-weighted percent of cells per state, one row per day: all cells before the media
        split, the 2i arm after it."""
        rows = []
        for d in days:
            _, z, w = snapshots[d]
            if d >= self.t_split:
                m = cond == 1
                z, w = z[m], w[m]
            rows.append(np.bincount(z, weights=w, minlength=self.ns) / max(w.sum(), 1e-300) * 100)
        return np.array(rows)
