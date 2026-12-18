"""iPSC-CM mechanism: Hill gene-regulatory network with transcriptional bursting, coupled to a
gene-gated continuous-time Markov chain over cell states.

Parameter vector theta (18): log qmax (5 edges), log leak, log het_sigma, log kappa_wntc59,
log trigger_k (5 edges), beta (5 edges).
"""
import json
import os

import numpy as np

PARAMS = os.path.join(os.path.dirname(__file__), "params.json")


class IPSCMechanism:
    def __init__(self, data, params=PARAMS):
        p = json.load(open(params)) if isinstance(params, str) else params
        f = p["fixed"]
        self.init = p["init"]
        self.genes = data.genes
        self.states = f["states"]
        assert self.states == data.states
        self.idx = {g: i for i, g in enumerate(self.genes)}
        self.sidx = {s: i for i, s in enumerate(self.states)}
        self.ng = len(self.genes)
        self.record_days = f["record_days"]
        self.T, self.dt = f["T"], f["dt"]
        self.h = f["hill_h"]
        self.gamma = np.array([f["gamma"][g] for g in self.genes])
        self.kprod, self.kij = f["kprod"], f["kij"]
        self.burst = np.array([f["burst_size"][g] for g in self.genes])
        self.jump_idx = [self.idx[g] for g in f["jump_genes"]]
        self.snap_eps = f["snap_eps"]
        self.kprod_tbxt_ipsc = f["kprod_tbxt_ipsc"]
        self.tnnt2_flat, self.tpm1_flat, self.tpm1_kij_scale = f["tnnt2_flat"], f["tpm1_flat"], f["tpm1_kij_scale"]
        self.vim_cmes_flat, self.vim_scale_g2, self.vim_scale_g3 = f["vim_cmes_flat"], f["vim_scale_g2"], f["vim_scale_g3"]
        self.tau_g, self.dosage_cycling, self.kappa_cc = f["tau_g"], f["dosage_cycling"], f["kappa_cc"]
        self.cyc_frac = np.array([f["cycling_fraction"][s] for s in self.states])
        self.chir, self.wntc59 = f["chir"], f["wntc59"]
        self.competence = np.array(f["competence"], dtype=float)
        self.edges = [tuple(e) for e in f["edges"]]
        self.out_edges = {}
        for ei, (src, _, _) in enumerate(self.edges):
            self.out_edges.setdefault(self.sidx[src], []).append(ei)
        self.x0_pool = data.initial_cells()

    def theta0(self):
        i = self.init
        return np.concatenate([np.log(i["qmax"]), [np.log(i["leak"])], [np.log(i["het_sigma"])],
                               [np.log(i["kappa_wntc59"])], np.log(i["trigger_k"]), i["beta"]])

    def hillp(self, x):
        return np.clip(x, 0, None) ** self.h

    def drift(self, X, G):
        I, kij, kp, gam, hp = self.idx, self.kij, self.kprod, self.gamma, self.hillp
        dX = np.zeros_like(X)
        g0, g1, g2, g3, g4 = G[:, 0], G[:, 1], G[:, 2], G[:, 3], G[:, 4]
        x = {g: X[:, i] for g, i in I.items()}
        dX[:, I["OCT4"]] = g0*(kij["OCT4_SOX2"]*hp(x["SOX2"])+kij["OCT4_NANOG"]*hp(x["NANOG"]))/(1+hp(x["SOX2"])+hp(x["NANOG"])) - gam[I["OCT4"]]*x["OCT4"]
        dX[:, I["SOX2"]] = g0*(kij["SOX2_OCT4"]*hp(x["OCT4"])+kij["SOX2_NANOG"]*hp(x["NANOG"]))/(1+hp(x["OCT4"])+hp(x["NANOG"])) - gam[I["SOX2"]]*x["SOX2"]
        dX[:, I["NANOG"]] = g0*(kij["NANOG_OCT4"]*hp(x["OCT4"])+kij["NANOG_SOX2"]*hp(x["SOX2"]))/(1+hp(x["OCT4"])+hp(x["SOX2"])) - gam[I["NANOG"]]*x["NANOG"]

        dX[:, I["WNT8A"]] = kp["WNT8A"]*g1 - gam[I["WNT8A"]]*x["WNT8A"]
        dX[:, I["CER1"]] = kp["CER1"]*g1 - gam[I["CER1"]]*x["CER1"]
        dX[:, I["BMP4"]] = kp["BMP4"]*g1 - gam[I["BMP4"]]*x["BMP4"]
        dX[:, I["NODAL"]] = g1/(1+hp(x["CER1"])) - gam[I["NODAL"]]*x["NODAL"]
        dX[:, I["CTNNB1"]] = g1*kij["CTNNB1_WNT8A"]*hp(x["WNT8A"])/(1+hp(x["WNT8A"])+hp(x["DKK1"])) - gam[I["CTNNB1"]]*x["CTNNB1"]
        dX[:, I["DKK1"]] = g1*kij["DKK1_CTNNB1"]*hp(x["CTNNB1"])/(1+hp(x["CTNNB1"])) - gam[I["DKK1"]]*x["DKK1"]
        dX[:, I["TBXT"]] = g1*(kij["TBXT_CTNNB1"]*hp(x["CTNNB1"])+kij["TBXT_NODAL"]*hp(x["NODAL"]))/(1+hp(x["CTNNB1"])+hp(x["NODAL"])) - gam[I["TBXT"]]*x["TBXT"]
        dX[:, I["EOMES"]] = g1*(kij["EOMES_CTNNB1"]*hp(x["CTNNB1"])+kij["EOMES_NODAL"]*hp(x["NODAL"]))/(1+hp(x["CTNNB1"])+hp(x["NODAL"])) - gam[I["EOMES"]]*x["EOMES"]
        dX[:, I["MIXL1"]] = g1*(kij["MIXL1_CTNNB1"]*hp(x["CTNNB1"])+kij["MIXL1_NODAL"]*hp(x["NODAL"]))/(1+hp(x["CTNNB1"])+hp(x["NODAL"])) - gam[I["MIXL1"]]*x["MIXL1"]
        dX[:, I["SMAD1"]] = g1*kij["SMAD1_BMP4"]*hp(x["BMP4"])/(1+hp(x["BMP4"])+hp(x["CER1"])) - gam[I["SMAD1"]]*x["SMAD1"]

        dX[:, I["MESP1"]] = g2*(kij["MESP1_TBXT"]*hp(x["TBXT"])+kij["MESP1_EOMES"]*hp(x["EOMES"]))/(1+hp(x["TBXT"])+hp(x["EOMES"])) - gam[I["MESP1"]]*x["MESP1"]
        dX[:, I["KDR"]] = g2*kij["KDR_MESP1"]*hp(x["MESP1"])/(1+hp(x["MESP1"])) - gam[I["KDR"]]*x["KDR"]
        dX[:, I["PDGFRA"]] = g2*kij["PDGFRA_MESP1"]*hp(x["MESP1"])/(1+hp(x["MESP1"])) - gam[I["PDGFRA"]]*x["PDGFRA"]
        dX[:, I["HAND1"]] = g2*kij["HAND1_MESP1"]*hp(x["MESP1"])/(1+hp(x["MESP1"])) - gam[I["HAND1"]]*x["HAND1"]

        dX[:, I["HAND2"]] = g3*kij["HAND2_MESP1"]*hp(x["MESP1"])/(1+hp(x["MESP1"])) - gam[I["HAND2"]]*x["HAND2"]
        dX[:, I["ISL1"]] = g3*kij["ISL1_MESP1"]*hp(x["MESP1"])/(1+hp(x["MESP1"])+hp(x["NKX2-5"])) - gam[I["ISL1"]]*x["ISL1"]
        dX[:, I["NKX2-5"]] = g3*(kij["NKX2_5_MESP1"]*hp(x["MESP1"])+kij["NKX2_5_SMAD1"]*hp(x["SMAD1"]))/(1+hp(x["MESP1"])+hp(x["SMAD1"])) - gam[I["NKX2-5"]]*x["NKX2-5"]
        dX[:, I["GATA4"]] = g3*(kij["GATA4_MESP1"]*hp(x["MESP1"])+kij["GATA4_NKX2_5"]*hp(x["NKX2-5"])+kij["GATA4_SMAD1"]*hp(x["SMAD1"]))/(1+hp(x["MESP1"])+hp(x["NKX2-5"])+hp(x["SMAD1"])) - gam[I["GATA4"]]*x["GATA4"]
        dX[:, I["TBX5"]] = g3*kij["TBX5_MESP1"]*hp(x["MESP1"])/(1+hp(x["MESP1"])) - gam[I["TBX5"]]*x["TBX5"]
        dX[:, I["MEF2C"]] = (g3 * (kij["MEF2C_ISL1"] * hp(x["ISL1"]) + kij["MEF2C_GATA4"] * hp(x["GATA4"]))
                             / (1 + hp(x["ISL1"]) + hp(x["GATA4"])) - gam[I["MEF2C"]] * x["MEF2C"])
        dX[:, I["MYOCD"]] = g3*(kij["MYOCD_MESP1"]*hp(x["MESP1"])+kij["MYOCD_NKX2_5"]*hp(x["NKX2-5"]))/(1+hp(x["MESP1"])+hp(x["NKX2-5"])) - gam[I["MYOCD"]]*x["MYOCD"]

        dX[:, I["TNNT2"]] = (self.tnnt2_flat * g4 + g4 * kij["TNNT2_MEF2C"] * hp(x["MEF2C"]) / (1 + hp(x["MEF2C"]))
                             - gam[I["TNNT2"]] * x["TNNT2"])
        dX[:, I["ACTC1"]] = g4*(kij["ACTC1_MEF2C"]*hp(x["MEF2C"])+kij["ACTC1_MYOCD"]*hp(x["MYOCD"]))/(1+hp(x["MEF2C"])+hp(x["MYOCD"])) - gam[I["ACTC1"]]*x["ACTC1"]
        dX[:, I["MYH6"]] = g4*(kij["MYH6_MEF2C"]*hp(x["MEF2C"])+kij["MYH6_MYOCD"]*hp(x["MYOCD"]))/(1+hp(x["MEF2C"])+hp(x["MYOCD"])) - gam[I["MYH6"]]*x["MYH6"]
        dX[:, I["MYH7"]] = g4*(kij["MYH7_MEF2C"]*hp(x["MEF2C"])+kij["MYH7_MYOCD"]*hp(x["MYOCD"]))/(1+hp(x["MEF2C"])+hp(x["MYOCD"])) - gam[I["MYH7"]]*x["MYH7"]
        dX[:, I["MYL7"]] = g4*kij["MYL7_MEF2C"]*hp(x["MEF2C"])/(1+hp(x["MEF2C"])) - gam[I["MYL7"]]*x["MYL7"]
        # TPM1 uses the progenitor competence g3 (as fitted)
        dX[:, I["TPM1"]] = (self.tpm1_flat * g3 + g3 * self.tpm1_kij_scale * kij["TPM1_MEF2C"] * hp(x["MEF2C"]) / (1 + hp(x["MEF2C"]))
                            - gam[I["TPM1"]] * x["TPM1"])

        dX[:, I["PBX1"]] = kp["PBX1"]*g3 - gam[I["PBX1"]]*x["PBX1"]
        dX[:, I["PITX2"]] = kp["PITX2"]*g3 - gam[I["PITX2"]]*x["PITX2"]
        dX[:, I["VIM"]] = (kp["VIM"] * self.vim_scale_g3 * g3 + self.vim_cmes_flat * self.vim_scale_g2 * g2
                           - gam[I["VIM"]] * x["VIM"])
        return dX

    def noise(self, X, production):
        return np.sqrt(2 * np.clip(production, 0, None) / self.burst[None, :]
                       + self.gamma[None, :] * np.clip(X, 0, None) + 1e-8)

    def u_chir(self, t):
        amp, t0, t1 = self.chir
        return amp * ((t >= t0) & (t < t1))

    def u_wntc59_shape(self, t):
        amp, t0, t1 = self.wntc59
        u = amp * ((t >= t0) & (t < t1))
        return u / (u + 1.0)

    def edge_shape(self, genes, t, X, trigger_k):
        if genes is None:
            u = self.u_chir(t)
            return np.full(X.shape[0], u / (u + trigger_k))
        score = sum(X[:, self.idx[g]] for g in genes)
        score_h = score ** self.h
        return score_h / (trigger_k ** self.h + score_h)

    def step_cell_cycle(self, in_g1, Z, dt, rng):
        p_cyc = self.cyc_frac[Z]
        rate = np.where(in_g1, 2 * self.kappa_cc * p_cyc, 2 * self.kappa_cc * (1 - p_cyc))
        flip = rng.random(len(Z)) < (1 - np.exp(-rate * dt))
        return np.where(flip, ~in_g1, in_g1)

    def sample_x0(self, N, seed):
        x, cyc, z = self.x0_pool
        boot = np.random.RandomState(seed).choice(len(z), size=N, replace=True)
        return np.clip(x[boot], 0, None), ~cyc[boot], z[boot]

    def simulate(self, theta, N, seed, qmax_correction=None, record_days=None):
        """Returns {day: (X (N, 33) normalized expression, Z (N,) state index)}."""
        qmax = np.exp(theta[:5])
        if qmax_correction is not None:
            qmax = qmax * qmax_correction
        leak, het_sigma, kappa_wntc59 = np.exp(theta[5]), np.exp(theta[6]), np.exp(theta[7])
        trigger_k, beta = np.exp(theta[8:13]), theta[13:18]
        record_days = self.record_days if record_days is None else record_days
        X, in_g1, Z = self.sample_x0(N, seed)
        X, in_g1, Z = X.copy(), in_g1.copy(), Z.copy()
        rng = np.random.default_rng(seed)
        dt, gam, tbxt, ipsc = self.dt, self.gamma, self.idx["TBXT"], self.sidx["IPSC"]
        nsteps = int(round(self.T / dt))
        G = self.competence[Z].copy()
        het = np.ones((len(self.edges), N))
        for ei in range(1, len(self.edges)):
            het[ei] = rng.lognormal(mean=0.0, sigma=het_sigma, size=N)
        record_steps = {int(round(d / dt)): d for d in record_days}
        snapshots = {}
        t = 0.0
        for step in range(nsteps + 1):
            if step in record_steps:
                snapshots[record_steps[step]] = (X.copy(), Z.copy())
            if step == nsteps:
                break
            G = G + (self.competence[Z] - G) * (dt / self.tau_g)
            dX_base = self.drift(X, G)
            if self.kprod_tbxt_ipsc > 0:
                dX_base[:, tbxt] = dX_base[:, tbxt] + self.kprod_tbxt_ipsc * (Z == ipsc)
            production = dX_base + gam[None, :] * np.clip(X, 0, None)
            production = production * np.where(in_g1, 1.0, self.dosage_cycling)[:, None]
            noise = self.noise(X, production)
            dX = production - gam[None, :] * np.clip(X, 0, None)
            dW = rng.normal(size=X.shape) * np.sqrt(dt)
            X_new = X + dX * dt + noise * dW
            np.clip(X_new, 0, None, out=X_new)
            for gi in self.jump_idx:
                lam = np.clip(production[:, gi], 0, None) / self.burst[gi] * dt
                n_bursts = rng.poisson(lam)
                jump = rng.gamma(n_bursts.astype(float), self.burst[gi])
                newval = X[:, gi] * np.exp(-gam[gi] * dt) + jump
                newval[newval < self.snap_eps] = 0.0
                X_new[:, gi] = newval
            X = X_new
            in_g1 = self.step_cell_cycle(in_g1, Z, dt, rng)
            for s_idx, e_idxs in self.out_edges.items():
                mask = (Z == s_idx) & in_g1
                if not mask.any():
                    continue
                rates = np.array([
                    qmax[ei] * self.edge_shape(self.edges[ei][2], t, X, trigger_k[ei]) * het[ei]
                    + beta[ei] * t
                    + (leak if ei == 0 else 0.0)
                    + (kappa_wntc59 * self.u_wntc59_shape(t) if ei == 2 else 0.0)
                    for ei in e_idxs])
                rates = np.clip(rates, 0, None)[:, mask]
                qtot = rates.sum(axis=0)
                do_trans = rng.random(mask.sum()) < 1 - np.exp(-qtot * dt)
                if do_trans.any():
                    if len(e_idxs) == 1:
                        choice = np.zeros(do_trans.sum(), dtype=int)
                    else:
                        cum = np.cumsum(rates[:, do_trans] / np.clip(qtot[do_trans], 1e-12, None), axis=0)
                        choice = np.argmax(rng.random(do_trans.sum())[None, :] < cum, axis=0)
                    dest = [self.sidx[self.edges[e_idxs[c]][1]] for c in choice]
                    Z[np.where(mask)[0][do_trans]] = dest
            t += dt
        return snapshots

    def state_fractions(self, snapshots, days):
        n = len(next(iter(snapshots.values()))[1])
        return np.array([np.bincount(snapshots[d][1], minlength=len(self.states)) / n * 100 for d in days])
