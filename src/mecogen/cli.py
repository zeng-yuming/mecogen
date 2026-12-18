"""mecogen command line.

  mecogen fit-stage1  <dataset> --train-days 0,1,3,5,7 --out stage1.json
  mecogen predict     <dataset> --stage1 stage1.json --day 11 --n 3000 --out core_day11.npz
  mecogen generate    <dataset> --stage1 stage1.json --checkpoint gen.pt --day 11 --gen-seed 9000 --out cells_day11.npz
--stage1 paper (with --split main / A-D for MEF) uses the fitted Stage-1 parameters of the paper.

Prior-knowledge GRNs (mecogen.grn):
  mecogen grn-kg        --genes SOX9,HES1,NEUROG3 --species human --out prior.csv
  mecogen grn-construct --species human --cell-types "..." --context "..." --out edges.csv
  mecogen grn-verify    edges.csv --species human --out verified.csv
grn-construct and grn-verify call the Claude API (pip install "mecogen[grn]"; `ant auth login` or ANTHROPIC_API_KEY).
"""
import argparse
import importlib
import inspect
import json

import numpy as np


def _stage1(name):
    return importlib.import_module(f"mecogen.stage1.{name}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="mecogen")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit-stage1")
    f.add_argument("dataset", choices=["ipsc", "mef", "scislet"])
    f.add_argument("--train-days", required=True)
    f.add_argument("--seed", type=int, default=1)
    f.add_argument("--out", required=True)
    for name in ("predict", "generate"):
        p = sub.add_parser(name)
        p.add_argument("dataset", choices=["ipsc", "mef", "scislet"])
        p.add_argument("--stage1", required=True, help="Stage-1 parameter file, or 'paper'")
        p.add_argument("--split", default="main", help="with --stage1 paper: main, or A-D for mef")
        p.add_argument("--day", type=float, required=True)
        p.add_argument("--n", type=int, default=3000)
        p.add_argument("--seed", type=int, default=None)
        p.add_argument("--out", required=True)
        if name == "generate":
            p.add_argument("--checkpoint", required=True)
            p.add_argument("--gen-seed", type=int, default=9000)
            p.add_argument("--flow-seed", type=int, default=None, help="magnitude-model seed (default gen-seed + 1)")
    _grn_parsers(sub)
    a = ap.parse_args(argv)
    if a.cmd.startswith("grn-"):
        return _grn(a)
    S = _stage1(a.dataset)
    if a.cmd == "fit-stage1":
        days = [float(x) if "." in x else int(x) for x in a.train_days.split(",")]
        s1 = S.fit(days, **({"seed": a.seed} if "seed" in inspect.signature(S.fit).parameters else {}))
        json.dump(s1.params(), open(a.out, "w"), indent=1)
        return
    if a.stage1 == "paper":
        from .paper import fitted_stage1
        s1 = S.load(fitted_stage1(a.dataset, a.split))
    else:
        s1 = S.load(json.load(open(a.stage1)))
    day = int(a.day) if float(a.day).is_integer() else a.day
    core, state = s1.predict(day, n=a.n, **({} if a.seed is None else {"seed": a.seed}))
    if a.cmd == "predict":
        np.savez_compressed(a.out, core=core.astype(np.float32), state=state.astype(np.int64))
        return
    from .stage2 import Generator
    Y = Generator.load(a.checkpoint).sample(state, core, a.gen_seed, flow_seed=a.flow_seed)
    np.savez_compressed(a.out, core=core.astype(np.float32), state=state.astype(np.int64), Y=Y)


def _grn_parsers(sub):
    k = sub.add_parser("grn-kg", help="STRING regulatory edges among genes (candidates)")
    k.add_argument("--genes", required=True, help="comma-separated gene symbols, or a file with one per line")
    k.add_argument("--species", default="human")
    k.add_argument("--min-score", type=float, default=0.4)
    k.add_argument("--out", required=True)
    c = sub.add_parser("grn-construct", help="construction agent")
    c.add_argument("--species", required=True)
    c.add_argument("--cell-types", required=True)
    c.add_argument("--context", required=True)
    c.add_argument("--genes", default=None, help="optional seed genes, comma-separated")
    c.add_argument("--inputs", default=None, help="optional external inputs of the protocol")
    c.add_argument("--max-genes", type=int, default=30)
    c.add_argument("--model", default=None)
    c.add_argument("--out", required=True)
    v = sub.add_parser("grn-verify", help="verification agent")
    v.add_argument("table")
    v.add_argument("--species", default="human")
    v.add_argument("--batch-size", type=int, default=8)
    v.add_argument("--model", default=None)
    v.add_argument("--out", required=True)


def _grn(a):
    import os
    from . import grn
    if a.cmd == "grn-kg":
        genes = open(a.genes).read().split() if os.path.isfile(a.genes) else a.genes
        grn.write_edges(grn.kg.prior_network(genes, a.species, min_score=a.min_score), a.out)
    else:
        model = {"model": a.model} if a.model else {}
        if a.cmd == "grn-construct":
            r = grn.construct(a.species, a.cell_types, a.context, genes=a.genes, inputs=a.inputs,
                              max_genes=a.max_genes, **model)
            if r.core_genes is not None:
                grn.write_edges(r.core_genes, os.path.splitext(a.out)[0] + "_core_genes.csv")
        else:
            r = grn.verify(grn.read_edges(a.table), species=a.species, batch_size=a.batch_size, **model)
        grn.write_edges(r.table, a.out)
        print(r.summary)
        print(f"stop reasons: {r.stop_reasons}; tokens: {r.usage}")


if __name__ == "__main__":
    main()
