"""Run the Python reference and replay its innovations in the installed R port.

From the repository root, after R CMD INSTALL r/scspillR:
    python r/parity.py
The CSV files exist only for the duration of this test.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scspill import SCSPILL  # noqa: E402
from scspill.data import load_california, load_california_cd, load_sudan  # noqa: E402
from scspill.utils.scm_baseline import classical_scm_weights  # noqa: E402
from scspill.utils.scspill_helpers.sar.effects import posterior_effects  # noqa: E402
from scspill.utils.scspill_helpers.sar.sampler_alpha import hs_alpha_gibbs  # noqa: E402
from scspill.utils.scspill_helpers.sar.sampler_sar import sar_step2_sampler  # noqa: E402
from scspill.utils.scspill_helpers.setup import prepare_scspill_inputs  # noqa: E402


class Innovations:
    """Record standard normals, uniforms and unit-scale gammas, never states."""

    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        self.z, self.u, self.g, self.shape = [], [], [], []

    def standard_normal(self, size=None):
        x = self.rng.standard_normal(size)
        self.z.extend(np.ravel(x))
        return x

    def normal(self, loc, scale):
        return loc + scale * self.standard_normal()

    def random(self):
        x = self.rng.random()
        self.u.append(x)
        return x

    def gamma(self, shape, scale):
        x = self.rng.gamma(shape)
        self.shape.append(shape)
        self.g.append(x)
        return scale * x


def sar_case(folder, p, k, prior, propagate):
    import pandas as pd

    rng = np.random.default_rng(34)
    n, t, t0 = 5, 14, 10
    panel = pd.DataFrame(
        dict(
            unit=np.tile(list("Tabcde"), t),
            time=np.repeat(np.arange(t), n + 1),
            y=rng.normal(size=t * (n + 1)),
        )
    )
    panel["treated"] = ((panel.unit == "T") & (panel.time >= t0)).astype(int)
    covariates = [f"x{i}" for i in range(k)]
    for col in covariates:
        panel[col] = rng.normal(size=len(panel))
    W = rng.uniform(size=(n, n))
    w = rng.uniform(size=n)
    inputs = prepare_scspill_inputs(panel, "y", "treated", "unit", "time", W, w, covariates)
    panel.to_csv(folder / "panel.csv", index=False)
    replay(folder, inputs, p, prior, propagate, "synthetic")


def replay(folder, inputs, p, prior, propagate, name):
    k, t0 = inputs.K, inputs.T0
    trace = Innovations(123)
    pre = inputs.Yc[:t0]
    a = hs_alpha_gibbs(trace, inputs.Y0[:t0], pre, 80, 30)
    s = sar_step2_sampler(
        trace, pre, a.alpha_hat, inputs.wn, inputs.Wn, 80, 30,
        X=inputs.X[:t0] if k else None, p=p, beta_prior=prior, adapt_rho=propagate,
    )
    e = posterior_effects(
        inputs, a.draws, s.rho, a.alpha_hat, s.rho_hat,
        ci=0.9, propagate_alpha=propagate, max_draws=23,
    )
    arrays = dict(
        network=inputs.W_raw, exposure=inputs.w_raw, z=trace.z, u=trace.u, g=trace.g,
        shape=trace.shape, scm=classical_scm_weights(inputs.Y0[:t0], pre),
        alpha=a.draws, s1=a.sigma2, rho=s.rho, s2=s.sigma2, att=e.att_draws,
        cf=e.cf_mean, lower=e.cf_lower, upper=e.cf_upper,
        spill=e.spill_mean, lo=e.spill_lower, hi=e.spill_upper,
        summary=[s.acc_rho, s.step_rho_final, *e.att_ci, e.att_plugin, e.att_scm],
    )
    if k:
        arrays["beta"] = s.beta
    for key, value in arrays.items():
        np.savetxt(folder / f"{key}.csv", value, delimiter=",")
    subprocess.run(
        ["Rscript", "--vanilla", str(ROOT / "r/parity.R"), str(folder),
         str(p), str(k), prior, str(propagate), name], check=True,
    )


def cd_case(folder, n):
    fit = SCSPILL({**load_california_cd(n).config_kwargs(), "display_graphs": False}).fit()
    for key in ("effects_panel", "pointwise_p_values", "placebo_effects", "scm_matrix"):
        getattr(fit, key).to_csv(folder / f"{key}.csv")
    np.savetxt(folder / "att.csv", [fit.att])
    np.savetxt(folder / "kappa.csv", [test.p_value for test in fit.kappa_test.values()])
    np.savetxt(folder / "joint.csv", [
        fit.test_hypothesis(np.eye(n)[1:], period=t).p_value for t in fit.effects_panel.index
    ])
    subprocess.run(["Rscript", "--vanilla", str(ROOT / "r/parity.R"), str(folder), str(n)], check=True)


def author_cases(folder):
    """Convert the authors' NumPy-only files for R without recomputing targets."""
    source = ROOT / "benchmarks/reference/cao_dowd"
    with np.load(source / "inference_replication_1.npz") as data:
        for i, y in enumerate(data["panels"]):
            np.savetxt(folder / f"example{i}.csv", y, delimiter=",")
        np.savetxt(folder / "estimates.csv", data["sp_estimates"])
    stats = json.loads((source / "kappa_rep1.json").read_text())
    for kind in ("range", "homogeneous"):
        case = stats[kind]
        np.savetxt(folder / f"{kind}.csv", [case["statistic"], *case["reference"]])
    values = np.load(source / "loo_reference_stationary_r05_rep1.npy")
    np.savetxt(folder / "loo.csv", values)
    subprocess.run(
        ["Rscript", "--vanilla", str(ROOT / "r/parity.R"), str(folder), "authors"], check=True
    )


if __name__ == "__main__":
    data_dir = ROOT / "scspill/data/files"
    for csv in data_dir.rglob("*.csv"):
        copy = ROOT / "r/scspillR/inst/extdata" / csv.relative_to(data_dir)
        if csv.read_bytes() != copy.read_bytes():
            raise ValueError(f"Bundled R data differ from {csv}")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        for case in [(0, 0, "ridge", False), (1, 1, "ridge", True), (2, 3, "horseshoe", True)]:
            sar_case(path, *case)
        for panel in (load_california(), load_sudan()):
            replay(path, prepare_scspill_inputs(**panel.config_kwargs()), 1, "horseshoe", True,
                   panel.treated_unit)
        for size in (51, 41):
            cd_case(path, size)
        author_cases(path)
