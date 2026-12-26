"""Bulk EOS, BMCSL SPT cavitation, WCA dispersion, and SAFT-TPT1 thermodynamics (single source of truth)."""

from __future__ import annotations

import math
import re
from typing import Any, Callable, Literal, Sequence

import numpy as np

K_BOLTZMANN_J = 1.380649e-23
AVOGADRO = 6.02214076e23
K_TO_KCAL = 1.987204e-3  # R in kcal/(mol*K): 1 k_B T = K_TO_KCAL * T kcal/mol
K_PER_A3_TO_BAR = K_BOLTZMANN_J * 1e25  # k_B * (1e30 Å³/m³) * (1e-5 bar/Pa)
A3_INV_TO_MOLAR = 1660.53878
REF_DISPERSION_EPS_K = 120.0
REF_LORENTZ_LORENZ = 0.205

Phase = Literal["liquid", "vapor"]


def _bisect(fn: Callable[[float], float], target: float, low: float, high: float, max_iter: int = 120) -> float:
    for _ in range(max_iter):
        mid = 0.5 * (low + high)
        val = fn(mid)
        if abs(val - target) < 1e-9 or (high - low) < 1e-10:
            return mid
        if val < target:
            low = mid
        else:
            high = mid
    return 0.5 * (low + high)


def compute_wca_dispersion_integral(sigma: float, epsilon_k: float, r_cut_sigma: float = 5.0) -> float:
    r"""Exact 3D volume integral of the WCA attractive potential: \int v_att(r) d^3r [K * Å³]."""
    pref = 16.0 * math.pi * epsilon_k * (sigma**3)
    return pref * (-(2.0 * math.sqrt(2.0)) / 9.0 - 1.0 / (9.0 * (r_cut_sigma**9)) + 1.0 / (3.0 * (r_cut_sigma**3)))


def compute_lorentz_lorenz_epsilon_k(
    refractive_index: float | None, fallback_epsilon_k: float = REF_DISPERSION_EPS_K
) -> float:
    """Solvent dispersion well depth [K] from refractive index via Lorentz-Lorenz (falls back when n_D <= 1)."""
    if refractive_index is None:
        return float(fallback_epsilon_k)
    n_d = max(1.0, float(refractive_index))
    f_n = (n_d * n_d - 1.0) / (n_d * n_d + 2.0)
    return float(REF_DISPERSION_EPS_K * (f_n / REF_LORENTZ_LORENZ)) if f_n > 1e-6 else float(fallback_epsilon_k)


def compute_effective_lj_parameters(
    sigmas: Sequence[float],
    epsilons_k: Sequence[float],
    coords: Sequence[Sequence[float]] | np.ndarray | None = None,
) -> tuple[float, float]:
    """Overlap-subtracted 3D union-of-spheres (sigma_eff [Å], surface-intensive epsilon_eff [K]).

    Eliminates both the non-overlapping sphere volume inflation (sum sigma_i^3) and the
    O(N^2)/O(N) -> O(N) dispersion depth explosion.
    """
    if not sigmas:
        raise ValueError("Cannot derive effective LJ parameters from an empty site list.")
    if len(sigmas) == 1:
        return float(sigmas[0]), float(epsilons_k[0])
    sig_arr = np.asarray(sigmas, dtype=np.float64)
    eps_arr = np.asarray(epsilons_k, dtype=np.float64)
    n_sites = len(sig_arr)

    if coords is not None:
        pos = np.asarray(coords, dtype=np.float64)
        radii = 0.5 * np.maximum(0.1, sig_arr)
        # Fibonacci sphere quadrature (P=18) for Gauss-divergence union volume & exposed area
        n_pts = 18
        idx = np.arange(n_pts, dtype=np.float64) + 0.5
        phi = np.arccos(1.0 - 2.0 * idx / n_pts)
        theta = math.pi * (1.0 + math.sqrt(5.0)) * idx
        u_pts = np.stack([np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)], axis=-1)

        pts = pos[:, None, :] + radii[:, None, None] * u_pts[None, :, :]
        area_wt = (4.0 * math.pi * (radii**2)) / float(n_pts)
        diff = pts[:, :, None, :] - pos[None, None, :, :]
        dist = np.sqrt(np.sum(diff * diff, axis=-1) + 1e-12)
        occ = 0.5 * (1.0 + np.tanh((dist - radii[None, None, :]) / 0.08))
        occ = np.where(np.eye(n_sites, dtype=bool)[:, None, :], 1.0, occ)
        exp_pts = np.prod(occ, axis=-1)

        atom_areas = area_wt * np.sum(exp_pts, axis=1)
        total_area = float(np.sum(atom_areas))
        x_cm = np.mean(pos, axis=0)
        radial_dot = np.sum((pts - x_cm[None, None, :]) * u_pts[None, :, :], axis=-1)
        vol = max(
            float((1.0 / 3.0) * np.sum(area_wt[:, None] * exp_pts * radial_dot)),
            float((4.0 / 3.0) * math.pi * (float(np.max(radii)) ** 3)),
        )
        eff_sigma = float((6.0 * vol / math.pi) ** (1.0 / 3.0))
        if total_area > 1e-6 and eff_sigma > 0.0:
            weights = atom_areas / total_area
            sphericity_factor = math.sqrt(min(4.0, max(1.0, total_area / (math.pi * eff_sigma * eff_sigma))))
            eff_eps = float(np.sum(weights * np.maximum(0.0, eps_arr)) * sphericity_factor)
            return eff_sigma, eff_eps

    # Fallback when 3D coordinates are absent: intensive weighted mean (no O(N) explosion!)
    valid = sig_arr > 0.0
    sig_pos = sig_arr[valid]
    vol_sum = float(np.sum((sig_pos**3))) if sig_pos.size else float(sig_arr[0] ** 3)
    # Empirical covalent overlap compaction factor ~0.55 for bonded heavy-atom graphs
    eff_sigma = float((0.55 * vol_sum) ** (1.0 / 3.0)) if sig_pos.size else float(sig_arr[0])
    w_s = (sig_arr**2) / max(1e-12, float(np.sum(sig_arr**2)))
    eff_eps = float(np.sum(w_s * np.maximum(0.0, eps_arr)))
    return eff_sigma, eff_eps


def compute_py_excess_mu(
    rho_bulk: float,
    sigma: float,
    temp_k: float,
    *,
    att_integral_k: float | None = None,
    epsilon_k: float | None = None,
    clamp_eta: bool = False,
) -> float:
    """Rosenfeld FMT / Percus-Yevick compressibility + mean-field WCA excess chemical potential [k_B T]."""
    if temp_k <= 0.0:
        raise ValueError(f"Thermodynamic temperature temp_k must be positive, got {temp_k}")
    if att_integral_k is None:
        if epsilon_k is None:
            raise ValueError("Either att_integral_k or epsilon_k must be provided.")
        att_integral_k = compute_wca_dispersion_integral(sigma, epsilon_k)
    eta = (math.pi / 6.0) * rho_bulk * (sigma**3)
    if clamp_eta:
        eta = max(1e-12, min(0.65, eta))
    one_minus_eta = max(1e-12, 1.0 - eta)
    mu_hs = -math.log(one_minus_eta) + (eta * (14.0 - 13.0 * eta + 5.0 * (eta**2))) / (2.0 * (one_minus_eta**3))
    return mu_hs + (rho_bulk * att_integral_k) / temp_k


def _py_pressure_kbt(rho: float, temp_k: float, b_vol: float, v_att_int: float) -> float:
    eta = b_vol * rho
    if eta <= 0.0:
        return 0.0
    if eta >= 1.0:
        return float("inf")
    one_minus_eta = max(1e-12, 1.0 - eta)
    return rho * (1.0 + eta + eta * eta) / (one_minus_eta**3) + 0.5 * (rho * rho) * (v_att_int / temp_k)


def compute_bulk_pressure(rho: float, temp_k: float, sigma: float, epsilon_k: float) -> float:
    """Bulk thermodynamic pressure P_bulk [bar] via Percus-Yevick compressibility + WCA EOS."""
    if temp_k <= 0.0:
        raise ValueError(f"Thermodynamic temperature temp_k must be positive, got {temp_k}")
    b_vol = (math.pi / 6.0) * (sigma**3)
    if b_vol * rho <= 0.0:
        return 0.0
    if b_vol * rho >= 1.0:
        return float("inf")
    return _py_pressure_kbt(rho, temp_k, b_vol, compute_wca_dispersion_integral(sigma, epsilon_k)) * (
        K_PER_A3_TO_BAR * temp_k
    )


def solve_bulk_density_from_pressure(
    p_bar: float, temp_k: float, sigma: float, epsilon_k: float, phase: Phase = "liquid"
) -> float:
    """Self-consistent bulk number density rho_bulk [molecules / Å³] at pressure p_bar [bar]."""
    if phase not in ("liquid", "vapor"):
        raise ValueError(f"phase must be 'liquid' or 'vapor', got {phase!r}")
    p_target = p_bar / (K_PER_A3_TO_BAR * temp_k)
    v_att, b_vol = compute_wca_dispersion_integral(sigma, epsilon_k), (math.pi / 6.0) * (sigma**3)

    def eos_p(rho: float) -> float:
        return -float("inf") if b_vol * rho <= 0.0 else _py_pressure_kbt(rho, temp_k, b_vol, v_att)

    rho_max, eta_c = 0.65 / b_vol, 0.1213
    low, high = (
        (max(0.08, eta_c * 0.8) / b_vol, rho_max * 0.95)
        if phase == "liquid"
        else (1e-9, min(0.12, eta_c * 0.9) / b_vol)
    )
    if (eos_p(low) - p_target) * (eos_p(high) - p_target) > 0:
        low, high = (1e-9 if phase == "vapor" else 0.01 / b_vol), rho_max * 0.98
    return _bisect(eos_p, p_target, low, high, max_iter=120)


def solve_bulk_density_from_chemical_potential(mu_kbt: float, temp_k: float, sigma: float, epsilon_k: float) -> float:
    """Self-consistent bulk number density rho_bulk [molecules / Å³] at chemical potential mu_kbt [k_B T]."""
    v_att, b_vol, sig3 = compute_wca_dispersion_integral(sigma, epsilon_k), (math.pi / 6.0) * (sigma**3), sigma**3

    def eos_mu(rho: float) -> float:
        return math.log(max(1e-15, rho * sig3)) + compute_py_excess_mu(
            rho, sigma, temp_k, att_integral_k=v_att, clamp_eta=True
        )

    return _bisect(eos_mu, mu_kbt, 1e-9, 0.65 / b_vol, max_iter=100)


def compute_bmcsl_cavity_kbt(sigma_solute: float, solvent_sigma: float, solvent_rho: float) -> float:
    """Reversible BMCSL / Scaled Particle Theory hard-sphere cavitation free energy [k_B T]."""
    if solvent_sigma <= 0.0 or solvent_rho <= 0.0:
        raise ValueError(
            f"solvent_sigma and solvent_rho must be positive, got sigma={solvent_sigma}, rho={solvent_rho}"
        )
    eta = max(0.01, min(0.65, (math.pi / 6.0) * solvent_rho * (solvent_sigma**3)))
    one_minus_eta = max(1e-12, 1.0 - eta)
    y, r = max(0.01, sigma_solute / max(0.5, solvent_sigma)), eta / one_minus_eta
    return -math.log(one_minus_eta) + (3.0 * r) * y + (3.0 * r + 4.5 * r * r) * (y * y)


def compute_bmcsl_cavity_free_energy(
    sigma_solute: float, solvent_sigma: float, solvent_rho: float, temp_k: float
) -> float:
    """Reversible BMCSL / Scaled Particle Theory cavitation free energy [kcal/mol]."""
    if solvent_sigma <= 0.0 or solvent_rho <= 0.0 or temp_k <= 0.0:
        raise ValueError(
            f"solvent_sigma, solvent_rho, and temp_k must be positive, got sigma={solvent_sigma}, rho={solvent_rho}, temp={temp_k}"
        )
    return float(compute_bmcsl_cavity_kbt(sigma_solute, solvent_sigma, solvent_rho) * (K_TO_KCAL * temp_k))


def compute_cross_solvation_mu_kbt(
    sigma_solute: float,
    epsilon_solute_k: float,
    solvent_sigma: float,
    solvent_rho: float,
    temp_k: float,
    solvent_epsilon_k: float,
) -> float:
    """Excess nonpolar solvation chemical potential [k_B T] (BMCSL SPT cavity + Lorentz-Berthelot WCA)."""
    if temp_k <= 0.0:
        raise ValueError(f"Thermodynamic temperature temp_k must be positive, got {temp_k}")
    mu_cav = compute_bmcsl_cavity_kbt(sigma_solute, solvent_sigma, solvent_rho)
    v_att = compute_wca_dispersion_integral(
        0.5 * (sigma_solute + solvent_sigma), math.sqrt(max(1e-6, epsilon_solute_k * solvent_epsilon_k))
    )
    return mu_cav + solvent_rho * (v_att / temp_k)


def compute_nonpolar_solvation_kcal(
    sigma_solute: float,
    epsilon_solute_k: float,
    solvent_sigma: float,
    solvent_rho: float,
    temp_k: float,
    *,
    solvent_epsilon_k: float | None = None,
    refractive_index: float | None = None,
) -> float:
    """Coupled BMCSL SPT cavitation + Lorentz-Lorenz WCA cross-dispersion solvation free energy [kcal/mol]."""
    eps_s = (
        float(solvent_epsilon_k)
        if solvent_epsilon_k is not None
        else compute_lorentz_lorenz_epsilon_k(refractive_index)
    )
    return float(
        compute_cross_solvation_mu_kbt(sigma_solute, epsilon_solute_k, solvent_sigma, solvent_rho, temp_k, eps_s)
        * (K_TO_KCAL * temp_k)
    )


def compute_neat_liquid_self_association_correction(
    solute_name: str,
    solvent_name: str,
    alpha_s: float,
    beta_s: float,
    packing_fraction: float,
    temp_k: float = 298.15,
    solute: Any | None = None,
    solute_smiles: str | None = None,
    solvent_smiles: str | None = None,
) -> float:
    """Wertheim SAFT-TPT1 self-association free energy correction [kcal/mol] for neat protic liquids."""
    if not solute_name or not solvent_name:
        return 0.0
    is_neat = re.sub(r"[^\w]", "", solute_name.upper()) == re.sub(r"[^\w]", "", solvent_name.upper())
    if not is_neat and (smi_sol := solute_smiles or getattr(solute, "smiles", None)) and solvent_smiles:
        try:
            from rdkit import Chem

            m1, m2 = Chem.MolFromSmiles(smi_sol), Chem.MolFromSmiles(solvent_smiles)
            if m1 and m2:
                is_neat = Chem.MolToSmiles(m1, isomericSmiles=False) == Chem.MolToSmiles(m2, isomericSmiles=False)
        except Exception:
            pass
    hbond_assoc = float(alpha_s) * float(beta_s)
    if not is_neat or hbond_assoc <= 0.01:
        return 0.0

    n_pairs = 1
    if sites := (getattr(solute, "sites", None) if solute is not None else None):
        if bonds := (getattr(solute, "bonds", None) or []):
            n_don = sum(
                1
                for a1, a2, _ in bonds
                if a1 < len(sites)
                and a2 < len(sites)
                and {getattr(sites[a1], "atomic_number", 0), getattr(sites[a2], "atomic_number", 0)} in ({1, 7}, {1, 8})
            )
        else:
            n_don = sum(1 for s in sites if getattr(s, "atomic_number", 0) == 1 and getattr(s, "charge", 0.0) > 0.1)
        n_acc = sum(1 for s in sites if getattr(s, "atomic_number", 0) in (7, 8) and getattr(s, "charge", 0.0) < -0.1)
        if n_don > 0 and n_acc > 0:
            n_pairs = min(n_don, n_acc)

    eta = max(0.01, min(0.65, float(packing_fraction)))
    kbt_kcal = K_TO_KCAL * max(10.0, float(temp_k))
    eps = (5.6 * math.sqrt(hbond_assoc)) / max(0.1, kbt_kcal)
    delta_ab = max(0.0, ((1.0 - 0.5 * eta) / max(1e-6, (1.0 - eta) ** 3)) * 0.03 * (math.exp(min(12.0, eps)) - 1.0))
    x_unb = 2.0 / (1.0 + math.sqrt(1.0 + 4.0 * eta * delta_ab))
    return float(2.0 * n_pairs * (math.log(max(1e-12, x_unb)) - 0.5 * x_unb + 0.5) * kbt_kcal)
