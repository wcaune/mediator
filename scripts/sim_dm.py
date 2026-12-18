"""
Date: Dec 12, 2026

Simulates fixed-target proton-proton production of a vector mediator V_chi -> chi + antichi
(optional Pythia8 integration with built-in kinematic fallback) and the 
DM-electron elastic scattering (chi + e- -> chi + e-).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import numpy as np

# Physical constants (GeV)
M_E: float = 510.999e-6        # Electron mass (GeV)
M_PROTON: float = 0.938272     # Proton mass (GeV)

# PDG codes 
VCHI_PDG: int = 9900003        # Vector mediator Vchi
CHI_PDG: int = 9920001         # Dark matter particle chi


@dataclass
class ScatteringEvent:
    """Equivalent to the ROOT TTree branches."""
    E_chi: float
    theta_chi_deg: float
    E_f: float                 # Final electron energy E_e (GeV)
    theta_e_deg: float         # Recoil electron angle (degrees)
    cos_theta_e: float
    p_e: float
    phi_e: float


@dataclass
class SimDM:
    """
    Python3 

    Parameters
    ----------
    m_chi : float
        Dark matter particle mass in GeV (Dark Matter Mass).
    m_V : float
        Vector mediator mass in GeV (Mediator Mass).
    beam_pz_a : float
        Incoming proton beam momentum along z (in GeV), default 120 GeV on the fixed NuMI target.
    seed : int | None
        RNG seed (to replaces ROOT gRandom or Pythia Random:seed).
    use_physical_e_min : bool
        If True, enforces E_f >= m_e (physical recoil threshold so p_e is real).
        If False, reproduces the formula E_e_min = E_chi*m_e/(m_e+E_chi+p_chi).
    """
    m_chi: float
    m_V: float
    beam_pz_a: float = 120.0
    seed: Optional[int] = 62
    use_physical_e_min: bool = True

    rng: np.random.Generator = field(init=False, repr=False)
    tree: List[ScatteringEvent] = field(default_factory=list, init=False, repr=False)
    _pythia: Optional[object] = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.seed)

    def begin_job(self, try_pythia: bool = False) -> None:
        """
        Configures fixed-target p-p collisions and custom particles chi / Vchi.
        """
        self.tree.clear()
        if not try_pythia:
            return

        try:
            import pythia8  # type: ignore
        except ImportError:
            self._pythia = None
            return

        pythia = pythia8.Pythia()
        pythia.readString("Init:showOneParticleData = 0")
        pythia.readString("Init:showAllSettings = off")
        pythia.readString("Random:setSeed = on")
        pythia.readString("Random:seed = 0")

        pythia.readString("Beams:frameType = 3")   # Fixed target
        pythia.readString("Beams:idA = 2212")      # Proton
        pythia.readString("Beams:idB = 2212")      # Proton
        pythia.readString(f"Beams:pzA = {self.beam_pz_a:.6g}")
        pythia.readString("Beams:pzB = 0")
        pythia.readString("PhaseSpace:mHatMin = 0.5")

        pythia.readString(f"{CHI_PDG}:new = chi void 1 0 0 {self.m_chi:.3f} 0 0 0")
        pythia.readString(f"{VCHI_PDG}:new = Vchi void 3 0 0 {self.m_V:.3f} 0.00001 0.99 1.01")
        pythia.readString(f"{VCHI_PDG}:addChannel = 1 0.3333 0 {CHI_PDG} {CHI_PDG}")
        pythia.init()
        self._pythia = pythia

    def kinematic_bounds(self, E_chi: float) -> Tuple[float, float, float]:
        """
        Compute (p_chi, E_f_min, E_f_max) for incoming DM energy E_chi (GeV).
        """
        if E_chi <= self.m_chi:
            raise ValueError(f"E_chi ({E_chi} GeV) must exceed m_chi ({self.m_chi} GeV).")

        p_chi = math.sqrt(E_chi * E_chi - self.m_chi * self.m_chi)
        # Forward-scattered electron energy (C++ line 190)
        E_f_max = (E_chi * M_E) / (M_E + E_chi - p_chi)
        # Backward kinematic expression (C++ line 192)
        E_f_min_cpp = (E_chi * M_E) / (M_E + E_chi + p_chi)
        E_f_min = max(M_E, E_f_min_cpp) if self.use_physical_e_min else E_f_min_cpp
        return p_chi, E_f_min, E_f_max

    def dsigma_dEf(self, E_f: float | np.ndarray, E_chi: float) -> float | np.ndarray:
        """
        Differential cross section d(sigma)/dE_f.
        """
        p_chi = math.sqrt(E_chi * E_chi - self.m_chi * self.m_chi)
        num = (
            2.0 * M_E * E_chi * E_chi
            - (2.0 * M_E * E_chi - M_E * E_f + self.m_chi * self.m_chi + 2.0 * M_E * M_E)
            * (E_f - M_E)
        )
        denom = (p_chi * p_chi) * np.square(self.m_V * self.m_V + 2.0 * M_E * E_f - 2.0 * M_E * M_E)
        return np.maximum(0.0, num / denom)

    def cos_theta_e(self, E_f: float | np.ndarray, E_chi: float) -> float | np.ndarray:
        """
        Recoil electron angle as cosine(), more to do here.
        """
        p_chi = math.sqrt(E_chi * E_chi - self.m_chi * self.m_chi)
        return (E_chi + M_E - (E_chi * M_E) / E_f) / p_chi

    def throw_interaction(self, E_chi: float) -> Tuple[float, float]:
        """
        Uses dynamic sigma_max so rejection sampling stays unbiased across small and large m_V.
        """
        p_chi, E_f_min, E_f_max = self.kinematic_bounds(E_chi)

        grid = np.linspace(E_f_min, E_f_max, 512)
        sigma_max = float(np.max(self.dsigma_dEf(grid, E_chi))) * 1.05
        if sigma_max <= 0.0:
            raise RuntimeError("Non-positive differential cross section encountered.")

        while True:
            E_f = float(self.rng.uniform(E_f_min, E_f_max))
            dsigma = float(self.dsigma_dEf(E_f, E_chi))
            if float(self.rng.uniform(0.0, sigma_max)) < dsigma:
                cos_th = float(self.cos_theta_e(E_f, E_chi))
                cos_th = max(-1.0, min(1.0, cos_th))
                return E_f, cos_th

    def throw_interaction_batch(self, E_chi: float, n_events: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Vectorized rejection sampler.
        """
        _, E_f_min, E_f_max = self.kinematic_bounds(E_chi)
        grid = np.linspace(E_f_min, E_f_max, 1024)
        sigma_max = float(np.max(self.dsigma_dEf(grid, E_chi))) * 1.05

        accepted_ef = []
        collected = 0
        batch_size = max(1024, n_events * 4)

        while collected < n_events:
            cand = self.rng.uniform(E_f_min, E_f_max, size=batch_size)
            vals = self.dsigma_dEf(cand, E_chi)
            u = self.rng.uniform(0.0, sigma_max, size=batch_size)
            keep = cand[u < vals]
            if keep.size > 0:
                accepted_ef.append(keep)
                collected += keep.size

        ef_arr = np.concatenate(accepted_ef)[:n_events]
        cos_arr = np.clip(self.cos_theta_e(ef_arr, E_chi), -1.0, 1.0)
        return ef_arr, cos_arr

    def produce_from_energy(self, E_chi: float, theta_chi_deg: float = 0.7) -> Optional[ScatteringEvent]:
        """
        To add the angular cut (0.6 <= |theta_chi| <= 0.8 deg)
        and electron four-momentum construction.
        """
        if abs(theta_chi_deg) < 0.6 or abs(theta_chi_deg) > 0.8:
            return None

        E_f, cos_th = self.throw_interaction(E_chi)
        p_e = math.sqrt(max(0.0, E_f * E_f - M_E * M_E))
        phi_e = float(self.rng.uniform(0.0, 2.0 * math.pi))
        theta_e_deg = math.degrees(math.acos(cos_th))

        event = ScatteringEvent(
            E_chi=E_chi,
            theta_chi_deg=theta_chi_deg,
            E_f=E_f,
            theta_e_deg=theta_e_deg,
            cos_theta_e=cos_th,
            p_e=p_e,
            phi_e=phi_e,
        )
        self.tree.append(event)
        return event

    def end_job(self) -> None:
        if self._pythia is not None and hasattr(self._pythia, "stat"):
            self._pythia.stat()
