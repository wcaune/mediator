"""
Date: Dec 12, 2026

Plot m_V versus E_f for three fixed dark matter masses:
    m_chi = 0.1 GeV, 1.0 GeV, and 10.0 GeV

Uses the translated SimDM physics from sim_dm.py and visualizes
both the mediator-mass dependence of final electron energy E_f and the
underlying differential spectrum d(sigma)/dE_f with Matplotlib.
"""

from __future__ import annotations

import argparse
import numpy as np
import matplotlib.pyplot as plt
#plt.style.use('/Users/sz/nuxsec/e.mplstyle')
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Minion 3 Display"] + plt.rcParams["font.serif"]
plt.rcParams["figure.figsize"] = (9, 6)
plt.rcParams["font.size"] = 13.5

from sim_dm import SimDM, M_E


M_CHI_VALUES = [0.1, 1.0, 10.0]  # GeV
COLORS = {
    0.1: "#2563EB",   # Blue
    1.0: "#0D9488",   # Green
    10.0: "#D97706",  # Peach
}


def compute_ef_statistics(
    m_chi: float,
    m_V_grid: np.ndarray,
    E_chi: float,
    n_mc: int = 6000,
    seed: int = 62,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    For each m_V in m_V_grid, evaluate:
      - analytical mean <E_f> via quadrature
      - MC median and 16th-84th percentile band (1 sigma band)
    """
    mean_analytical = np.zeros_like(m_V_grid)
    med_mc = np.zeros_like(m_V_grid)
    q16_mc = np.zeros_like(m_V_grid)
    q84_mc = np.zeros_like(m_V_grid)

    for idx, m_V in enumerate(m_V_grid):
        sim = SimDM(m_chi=m_chi, m_V=float(m_V), seed=seed + idx)
        _, E_f_min, E_f_max = sim.kinematic_bounds(E_chi)

        # Analytical expectation <E_f>
        ef_quad = np.geomspace(E_f_min, E_f_max, 6000)
        weights = sim.dsigma_dEf(ef_quad, E_chi)
        norm = np.trapezoid(weights, ef_quad)
        mean_analytical[idx] = np.trapezoid(ef_quad * weights, ef_quad) / norm

        # Monte Carlo rejection sampling 
        ef_samples, _ = sim.throw_interaction_batch(E_chi, n_events=n_mc)
        q16, q50, q84 = np.percentile(ef_samples, [16.0, 50.0, 84.0])
        q16_mc[idx] = q16
        med_mc[idx] = q50
        q84_mc[idx] = q84

    return mean_analytical, med_mc, q16_mc, q84_mc


def plot_mv_vs_ef(E_chi: float = 50.0, n_mc: int = 6000, output: str = "mV_vs_Ef_plot.pdf") -> None:
    """
    Generate a 2-panel Matplotlib figure:
      Left:  m_V vs E_f (mean <E_f> and 1 simga MC spread) for m_chi = 0.1, 1, 10 GeV
      Right: Normalized differential cross section (1/sigma) dsigma/dE_f at representative m_V
    """
    m_V_grid = np.geomspace(1e-3, 10.0, 60)  # Mediator mass m_V in GeV

    plt.rcParams.update({
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.6), dpi=150)

    for m_chi in M_CHI_VALUES:
        mean_ef, med_ef, q16, q84 = compute_ef_statistics(m_chi, m_V_grid, E_chi, n_mc=n_mc)
        color = COLORS[m_chi]
        label = rf"$m_\chi = {m_chi:g}\ \mathrm{{GeV}}$"

        ax1.plot(mean_ef, m_V_grid, color=color, linewidth=2.2, label=rf"{label} ($\langle E_f \rangle$)")
        ax1.plot(med_ef, m_V_grid, color=color, linewidth=1.2, linestyle=":", alpha=0.85)
        ax1.fill_betweenx(m_V_grid, q16, q84, color=color, alpha=0.13)

    ax1.axvline(M_E, color="#64748B", linestyle="-.", linewidth=1.0, label=r"Electron rest mass $m_e$")
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel(r"Final Electron Energy $E_f$ [GeV]", fontsize=11)
    ax1.set_ylabel(r"Mediator Mass $m_V$ [GeV]", fontsize=11)
    ax1.set_title(
        rf"$m_V$ vs $E_f$ ($E_\chi = {E_chi:g}\ \mathrm{{GeV}}$, solid: $\langle E_f \rangle$, band: 68% interval around the median)",
        fontsize=11.5,
        pad=10,
    )
    ax1.legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=9)

    m_V_samples = [(0.02, "-"), (1.0, "--")]
    for m_chi in M_CHI_VALUES:
        color = COLORS[m_chi]
        for m_V_val, ls in m_V_samples:
            sim = SimDM(m_chi=m_chi, m_V=m_V_val)
            _, ef_min, ef_max = sim.kinematic_bounds(E_chi)
            ef_grid = np.geomspace(ef_min, ef_max, 800)
            ds = sim.dsigma_dEf(ef_grid, E_chi)
            norm = np.trapezoid(ds, ef_grid)
            pdf = ds / norm
            ax2.plot(
                ef_grid,
                pdf,
                color=color,
                linestyle=ls,
                linewidth=1.8,
                label=rf"$m_\chi={m_chi:g}$, $m_V={m_V_val:g}$ GeV",
            )

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel(r"Final Electron Energy $E_f$ [GeV]", fontsize=11)
    ax2.set_ylabel(r"Normalized Spectrum $(1/\sigma)\,d\sigma/dE_f$ [$\mathrm{{GeV}}^{{-1}}$]", fontsize=11)
    ax2.set_title(
        rf"Recoil Spectrum Shape by $m_V$ and $m_\chi$ ($E_\chi = {E_chi:g}\ \mathrm{{GeV}}$)",
        fontsize=11.5,
        pad=10,
    )
    ax2.legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=8.2, ncol=2)

    fig.tight_layout()
    fig.savefig(output, dpi=680, bbox_inches="tight")
    print(f"Saved Matplotlib visualization to {output}")
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot m_V vs E_f from translated SimDM kinematics.")
    parser.add_argument("--E-chi", type=float, default=50.0, help="Incoming DM energy E_chi in GeV (> 10 GeV).")
    parser.add_argument("--n-mc", type=int, default=6000, help="Monte Carlo events per (m_chi, m_V) point.")
    parser.add_argument("--output", type=str, default="mV_vs_Ef_plot.pdf", help="Output path.")
    args = parser.parse_args()

    plot_mv_vs_ef(E_chi=args.E_chi, n_mc=args.n_mc, output=args.output)
