"""Reproduce rejected mapping prefixes and independently verify LP infeasibility."""
import argparse
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from run_hmm_cvar_stock_mapping import (
    REPO, BEGIN, END, CORRECTED, JointMarket, MappedHMM, _inputs,
    read, save_json, digest, decisions,
)
from cvar_portfolio.multiasset_ppo import allocation
from cvar_portfolio.multiasset_ppo.report_baselines import HMMJointEnvironment


class RejectedMapping(Exception):
    pass


def run(source, output):
    output.mkdir(parents=True, exist_ok=False)
    protocol = read(source/"protocol.json")
    base, bonds, gold, inputs = _inputs(CORRECTED, REPO.parent/"数据/02_国债资产.zip",
                                       REPO.parent/"数据/03_黄金资产.zip", "q5", load_etf=False)
    assert inputs == read(source/"inputs.json")
    market = JointMarket(base, bonds, gold, direct_bonds=True, spot_gold=True, risk_reference="treasury_q5")
    original_lp = allocation._lp
    findings = {}
    for name, anchors in protocol["candidate_matrix"].items():
        if not (source/name/"failed.json").exists():
            continue
        folder = output/name
        folder.mkdir()
        lp_checks = []
        def checked_lp(c, A, b, E, f):
            result = original_lp(c, A, b, E, f)
            if result.status == 2:
                alternatives = []
                for method in ("highs-ds", "highs-ipm"):
                    alternate = linprog(c, A_ub=A, b_ub=b, A_eq=E, b_eq=f,
                        bounds=[(None, None)]*len(c), method=method,
                        options={"presolve": False, "primal_feasibility_tolerance": 1e-9,
                                 "dual_feasibility_tolerance": 1e-9})
                    alternatives.append(dict(method=method, status=int(alternate.status), message=alternate.message))
                    assert alternate.status == 2, "infeasibility not independently reproduced"
                sparse.save_npz(folder/"inequalities.npz", A)
                sparse.save_npz(folder/"equalities.npz", E)
                np.savez_compressed(folder/"vectors.npz", objective=c, upper=b, equalities=f)
                lp_checks.extend(alternatives)
            return result
        class Diagnostic(MappedHMM):
            def _target(self, latent):
                result = HMMJointEnvironment._target(self, latent)
                cert = result[1]["certificate"]
                if cert["turnover_relaxed"]:
                    _, weights = self._weights_at(self.day-1)
                    stock, held, gold_weight, cash = self._held_categories(weights)
                    selected = set(result[3])
                    findings[name] = dict(signal=int(self.market.dates[self.day]),
                        cutoff=int(self.market.dates[self.day-1]), completed_decisions=len(self.decisions),
                        minimum_turnover=cert["minimum_turnover"], limit=.5,
                        prior_categories=[float(stock.sum()), sum(held.values()), gold_weight, cash],
                        old_bonds_outside_selection_weight=sum(v for c,v in held.items() if c not in selected),
                        fixed_turnover_from_exclusions=cert["fixed_turnover_from_exclusions"],
                        certificate=cert, independent_lp_checks=lp_checks)
                    raise RejectedMapping(name)
                return result
        allocation._lp = checked_lp
        env = Diagnostic(market, BEGIN, END, True, anchors=anchors, red_cap=.75)
        env.reset()
        try:
            for _ in env.signals:
                env.step(np.zeros(3))
            raise AssertionError("failed prefix did not reproduce")
        except RejectedMapping:
            prior = decisions(source/name/"mapped")
            assert [d["signal_date"] for d in prior] == [d["signal_date"] for d in env.decisions]
            np.testing.assert_allclose([d["nav"] for d in prior], [d["nav"] for d in env.decisions], atol=1e-6, rtol=0)
            save_json(folder/"finding.json", findings[name])
            print(name, findings[name]["signal"], findings[name]["minimum_turnover"], flush=True)
        finally:
            allocation._lp = original_lp
    save_json(output/"findings.json", findings)
    save_json(output/"manifest.json", dict(script_sha256=digest(Path(__file__)),
        files={p.relative_to(output).as_posix(): digest(p) for p in output.rglob("*") if p.is_file()}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.source, args.output)
