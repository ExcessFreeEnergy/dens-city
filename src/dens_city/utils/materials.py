"""Molecular data model (`AtomSite`, `Material`, `MolecularBatch`) and elemental periodic tables."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal, Sequence

import numpy as np

from dens_city.utils.thermo import (
    A3_INV_TO_MOLAR,
    K_TO_KCAL,
    REF_DISPERSION_EPS_K,
    compute_bulk_pressure,
    compute_cross_solvation_mu_kbt,
    compute_nonpolar_solvation_kcal,
    compute_py_excess_mu,
)

ATOMIC_NUMBER_TO_SYMBOL: dict[int, str] = {
    1: "H",
    2: "He",
    3: "Li",
    4: "Be",
    5: "B",
    6: "C",
    7: "N",
    8: "O",
    9: "F",
    10: "Ne",
    11: "Na",
    12: "Mg",
    13: "Al",
    14: "Si",
    15: "P",
    16: "S",
    17: "Cl",
    18: "Ar",
    19: "K",
    20: "Ca",
    22: "Ti",
    23: "V",
    24: "Cr",
    25: "Mn",
    26: "Fe",
    27: "Co",
    28: "Ni",
    29: "Cu",
    30: "Zn",
    33: "As",
    34: "Se",
    35: "Br",
    36: "Kr",
    37: "Rb",
    38: "Sr",
    53: "I",
    54: "Xe",
    55: "Cs",
    56: "Ba",
    86: "Rn",
}
ELEMENT_TO_ATOMIC_NUMBER: dict[str, int] = {sym.upper(): z for z, sym in ATOMIC_NUMBER_TO_SYMBOL.items()}
_CARBON_TYPES = frozenset(("CA", "CP", "CQ", "CC", "CD", "CE", "CZ", "C1", "C2", "C3", "C"))
_UNKNOWN_ATOM_TOKENS = frozenset(("DU", "LP", "X", "UNK"))
_TWO_LETTER_SYMBOLS = (
    "HE",
    "LI",
    "BE",
    "NE",
    "NA",
    "MG",
    "AL",
    "SI",
    "CL",
    "AR",
    "CA",
    "TI",
    "CR",
    "MN",
    "FE",
    "CO",
    "NI",
    "CU",
    "ZN",
    "AS",
    "SE",
    "BR",
    "KR",
    "RB",
    "SR",
    "XE",
    "CS",
    "BA",
    "RN",
)
_MASS_THRESHOLDS = (
    (2.0, 1),
    (13.0, 6),
    (15.0, 7),
    (17.0, 8),
    (21.0, 9),
    (33.0, 16),
    (38.0, 17),
    (42.0, 18),
    (82.0, 35),
    (130.0, 53),
    (225.0, 86),
)


def _resolve_element_token(raw_tok: str, mass: float | None, *, is_atom_type: bool) -> int | None:
    """Resolve an atom_type or site_name token without letting site_name override valid types."""
    base_raw = raw_tok.strip().split(".", 1)[0].strip()
    u = base_raw.upper()
    if not u or u in _UNKNOWN_ATOM_TOKENS:
        return None
    if (
        len(base_raw) >= 2
        and base_raw[0].isupper()
        and base_raw[1].islower()
        and base_raw[:2].upper() in ELEMENT_TO_ATOMIC_NUMBER
        and (len(base_raw) == 2 or not base_raw[2].isalpha())
    ):
        return ELEMENT_TO_ATOMIC_NUMBER[base_raw[:2].upper()]
    if is_atom_type and base_raw in ("na", "ne"):
        return 7
    if u in _CARBON_TYPES:
        return 20 if (u == "CA" and mass is not None and mass > 38.0) else 6
    for sym in _TWO_LETTER_SYMBOLS:
        if u == sym or (len(u) > 2 and u.startswith(sym) and not u[2].isalpha()):
            return ELEMENT_TO_ATOMIC_NUMBER[sym]
    if u[0] in ELEMENT_TO_ATOMIC_NUMBER:
        return ELEMENT_TO_ATOMIC_NUMBER[u[0]]
    return None


def parse_atomic_number(atom_type: str, site_name: str = "", mass: float | None = 12.0) -> int:
    """Infer atomic number Z from Tripos/GAFF atom type, site name, or optional mass."""
    base_raw_t = atom_type.strip().split(".", 1)[0].strip()
    if base_raw_t.upper() in ("DU", "LP"):
        return 0
    resolved = _resolve_element_token(atom_type, mass, is_atom_type=True)
    if resolved is not None:
        return resolved
    resolved_site = _resolve_element_token(site_name, mass, is_atom_type=False)
    if resolved_site is not None:
        return resolved_site
    if mass is None:
        return 0
    return next((z for upper, z in _MASS_THRESHOLDS if mass < upper), 6)


DimensionMode = Literal["1D_SPHERICAL", "1D_ANGULAR", "3D_MOLECULAR"]

# Single unified periodic properties table: Z -> (sigma_Å, epsilon_K, mass_amu, pauling_chi)
_ELEMENT_TABLE: dict[int, tuple[float, float, float, float]] = {
    1: (2.65, 15.0, 1.008, 2.20),
    2: (2.55, 10.2, 4.003, 0.00),
    3: (2.10, 5.0, 6.941, 0.98),
    4: (2.00, 10.0, 9.012, 1.57),
    5: (3.60, 45.0, 10.81, 2.04),
    6: (3.40, 120.0, 12.011, 2.55),
    7: (3.25, 85.0, 14.007, 3.04),
    8: (3.00, 100.0, 15.999, 3.44),
    9: (2.95, 55.0, 18.998, 3.98),
    10: (2.82, 32.8, 20.180, 0.00),
    11: (3.33, 5.0, 22.990, 0.93),
    12: (2.80, 20.0, 24.305, 1.31),
    13: (4.00, 50.0, 26.982, 1.61),
    14: (3.80, 120.0, 28.085, 1.90),
    15: (3.74, 100.0, 30.974, 2.19),
    16: (3.56, 125.0, 32.060, 2.58),
    17: (3.50, 150.0, 35.453, 3.16),
    18: (3.405, 120.0, 39.948, 0.00),
    19: (3.80, 5.0, 39.098, 0.82),
    20: (3.05, 50.0, 40.078, 1.00),
    22: (3.18, 50.0, 47.867, 1.54),
    23: (3.14, 50.0, 50.942, 1.63),
    24: (3.02, 50.0, 51.996, 1.66),
    25: (2.96, 50.0, 54.938, 1.55),
    26: (2.90, 50.0, 55.845, 1.83),
    27: (2.87, 50.0, 58.933, 1.88),
    28: (2.83, 50.0, 58.693, 1.91),
    29: (3.11, 50.0, 63.546, 1.90),
    30: (2.70, 50.0, 65.380, 1.65),
    33: (3.77, 150.0, 74.922, 2.18),
    34: (3.80, 160.0, 78.971, 2.55),
    35: (3.70, 200.0, 79.904, 2.96),
    36: (3.65, 171.0, 83.798, 0.00),
    37: (4.11, 20.0, 85.468, 0.82),
    38: (3.64, 50.0, 87.620, 0.95),
    53: (4.00, 250.0, 126.904, 2.66),
    54: (4.10, 221.0, 131.293, 0.00),
    55: (4.52, 20.0, 132.905, 0.79),
    56: (3.70, 50.0, 137.327, 0.89),
    86: (4.35, 300.0, 222.000, 0.00),
}
ELEMENT_DEFAULTS: dict[int, tuple[float, float, float]] = {z: (s, e, m) for z, (s, e, m, _) in _ELEMENT_TABLE.items()}
PAULING_ELECTRONEGATIVITIES: dict[int, float] = {z: chi for z, (*_, chi) in _ELEMENT_TABLE.items()}
UNKNOWN_ELEMENT_DEFAULTS: tuple[float, float, float] = (3.40, 120.0, 12.011)
UNKNOWN_PAULING_CHI: float = 2.50

_BOND_ORDERS = {
    "1": 1.0,
    "single": 1.0,
    "s": 1.0,
    "2": 2.0,
    "double": 2.0,
    "d": 2.0,
    "3": 3.0,
    "triple": 3.0,
    "t": 3.0,
    "ar": 1.5,
    "aromatic": 1.5,
    "am": 1.5,
    "amide": 1.5,
}


def parse_bond_order(b_type: str) -> float:
    return _BOND_ORDERS.get(str(b_type).lower().strip(), 1.0)


def _build_adjacency(
    n: int, bonds: Sequence[tuple[int, int, Any]]
) -> tuple[dict[int, list[int]], list[tuple[int, int, Any]]]:
    adj: dict[int, list[int]] = {i: [] for i in range(n)}
    valid = [(a1, a2, bt) for a1, a2, bt in bonds if 0 <= a1 < n and 0 <= a2 < n]
    for a1, a2, _ in valid:
        adj[a1].append(a2)
        adj[a2].append(a1)
    return adj, valid


@dataclass
class AtomSite:
    site_name: str
    atom_type: str
    x: float
    y: float
    z: float
    charge: float
    sigma: float
    epsilon_kcal: float
    epsilon_k: float
    mass: float
    atomic_number: int = 6


@dataclass
class Material:
    name: str
    identifier: str
    dimension_mode: DimensionMode
    sites: list[AtomSite] = field(default_factory=list)
    bonds: list[tuple[int, int, str]] = field(default_factory=list)
    dihedral_quadruplets: list[tuple[int, int, int, int]] = field(default_factory=list)
    base_charges: list[float] | None = None
    effective_sigma: float = 3.4
    effective_epsilon_k: float = 120.0
    temperature_k: float = 300.0
    bulk_density_a3: float = 0.02
    bulk_mu: float = 0.0
    bulk_mu_ex: float = 0.0
    solvation_free_energy_kcal_mol: float = 0.0
    bulk_pressure_bar: float = 0.0
    precomputed_cdft_data: dict[str, Any] | None = None

    @property
    def num_sites(self) -> int:
        return len(self.sites)

    @property
    def total_charge(self) -> float:
        return sum(s.charge for s in self.sites)

    @property
    def num_rotatable_bonds(self) -> int:
        """Counts acyclic single bonds between two non-terminal heavy atoms (degree >= 2, Z > 1)."""
        n = len(self.sites)
        if n == 0 or not self.bonds:
            return 0
        is_heavy = [getattr(s, "atomic_number", 6) > 1 for s in self.sites]
        adj, valid = _build_adjacency(n, self.bonds)
        heavy_deg = [sum(1 for nbr in adj[i] if is_heavy[nbr]) for i in range(n)]

        def in_ring(u: int, v: int) -> bool:
            visited, queue = {u}, [nbr for nbr in adj[u] if nbr != v]
            while queue:
                curr = queue.pop(0)
                if curr == v:
                    return True
                visited.add(curr)
                for nbr in adj[curr]:
                    if nbr not in visited:
                        visited.add(nbr)
                        queue.append(nbr)
            return False

        return sum(
            1
            for a1, a2, bt in valid
            if is_heavy[a1]
            and is_heavy[a2]
            and heavy_deg[a1] >= 2
            and heavy_deg[a2] >= 2
            and str(bt).lower() not in ("2", "3", "ar", "double", "triple")
            and not in_ring(a1, a2)
        )

    def compute_topological_base_charges(self, kappa: float = 0.10, q_max: float = 0.50) -> list[float]:
        """2D topological baseline partial charges via tanh-squashed Pauling bond-dipole transfer."""
        n = len(self.sites)
        if n == 0:
            self.base_charges = []
            return []
        delta_q = [0.0] * n
        for a1, a2, bt in self.bonds:
            if 0 <= a1 < n and 0 <= a2 < n:
                chi1 = PAULING_ELECTRONEGATIVITIES.get(getattr(self.sites[a1], "atomic_number", 6), UNKNOWN_PAULING_CHI)
                chi2 = PAULING_ELECTRONEGATIVITIES.get(getattr(self.sites[a2], "atomic_number", 6), UNKNOWN_PAULING_CHI)
                dq = parse_bond_order(bt) * (chi2 - chi1)
                delta_q[a1] += dq
                delta_q[a2] -= dq
        base_q = [
            q_max * math.tanh((kappa / q_max) * delta_q[i])
            + (round(s.charge) if abs(s.charge - round(s.charge)) < 0.01 and abs(s.charge) >= 0.99 else 0.0)
            for i, s in enumerate(self.sites)
        ]
        target = (
            round(self.total_charge) if abs(self.total_charge - round(self.total_charge)) < 0.01 else self.total_charge
        )
        corr = (sum(base_q) - target) / float(n)
        self.base_charges = [q - corr for q in base_q]
        return self.base_charges

    @property
    def molarity_mol_l(self) -> float:
        return self.bulk_density_a3 * A3_INV_TO_MOLAR

    @property
    def molecular_span_a(self) -> float:
        if not self.sites:
            return self.effective_sigma
        coords = np.array([[s.x, s.y, s.z] for s in self.sites])
        diff = coords[:, None, :] - coords[None, :, :]
        return float(np.max(np.sqrt(np.sum(diff * diff, axis=-1))))

    @property
    def radius_of_gyration_a(self) -> float:
        if not self.sites:
            return 0.5 * self.effective_sigma
        masses = np.array([s.mass for s in self.sites], dtype=np.float64)
        total_m = float(np.sum(masses))
        if total_m <= 0.0:
            return 0.0
        coords = np.array([[s.x, s.y, s.z] for s in self.sites], dtype=np.float64)
        com = (masses[:, None] * coords).sum(axis=0) / total_m
        return math.sqrt(max(0.0, float(np.sum(masses * np.sum((coords - com) ** 2, axis=1)) / total_m)))

    def compute_bulk_mu(
        self,
        T: float | None = None,
        rho: float | None = None,
        solvent_sigma: float | None = None,
        solvent_rho: float | None = None,
        solvent_epsilon_k: float | None = None,
    ) -> float:
        """Bulk chemical potential mu_bulk [k_B T]; mutates state fields only for default pure-state evaluation."""
        temp = self.temperature_k if T is None else float(T)
        if temp <= 0.0:
            raise ValueError(f"Thermodynamic temperature T must be positive, got {temp}")
        if (solvent_sigma is None) != (solvent_rho is None):
            raise ValueError("solvent_sigma and solvent_rho must either both be provided or both omitted.")

        sig, eps_k = self.effective_sigma, self.effective_epsilon_k
        if solvent_sigma is not None and solvent_rho is not None:
            s_sig, s_rho = float(solvent_sigma), float(solvent_rho)
            s_eps = REF_DISPERSION_EPS_K if solvent_epsilon_k is None else float(solvent_epsilon_k)
            mu_ex = compute_cross_solvation_mu_kbt(sig, eps_k, s_sig, s_rho, temp, s_eps)
            return math.log(max(1e-15, s_rho * (s_sig**3))) + mu_ex

        rho_b = self.bulk_density_a3 if rho is None else float(rho)
        mu_ex = compute_py_excess_mu(rho_b, sig, temp, epsilon_k=eps_k)
        mu_tot = math.log(max(1e-15, rho_b * (sig**3))) + mu_ex
        if T is None and rho is None:
            self.bulk_mu_ex, self.bulk_mu = mu_ex, mu_tot
            self.solvation_free_energy_kcal_mol = mu_ex * (K_TO_KCAL * temp)
        return mu_tot

    def compute_solvation_in_solvent(
        self,
        solvent_sigma: float | None = None,
        solvent_rho: float | None = None,
        solvent_epsilon_k: float | None = None,
        refractive_index: float | None = None,
        temp_k: float | None = None,
        solvent: str | Any | None = None,
    ) -> float:
        """Nonpolar solvation free energy (BMCSL cavitation + Lorentz-Lorenz WCA dispersion) [kcal/mol]."""
        if solvent is not None:
            if isinstance(solvent, str):
                from dens_city.utils.solvents import get_solvent_properties

                solv_props = get_solvent_properties(solvent)
            else:
                solv_props = solvent
            solvent_sigma = float(solv_props.kinetic_diameter_a) if solvent_sigma is None else solvent_sigma
            solvent_rho = float(solv_props.number_density_a3) if solvent_rho is None else solvent_rho
            refractive_index = float(solv_props.refractive_index) if refractive_index is None else refractive_index
        if solvent_sigma is None or solvent_rho is None:
            raise ValueError(
                "Explicit solvent parameters (solvent_sigma, solvent_rho) or a solvent object must be provided."
            )
        temp = self.temperature_k if temp_k is None else temp_k
        if temp is None or temp <= 0.0:
            raise ValueError(f"Thermodynamic temperature temp_k must be positive, got {temp}")
        return compute_nonpolar_solvation_kcal(
            self.effective_sigma,
            self.effective_epsilon_k,
            solvent_sigma,
            solvent_rho,
            temp,
            solvent_epsilon_k=solvent_epsilon_k,
            refractive_index=refractive_index,
        )

    def compute_bulk_pressure(self, T: float | None = None, rho: float | None = None) -> float:
        p_bar = compute_bulk_pressure(
            self.bulk_density_a3 if rho is None else float(rho),
            self.temperature_k if T is None else float(T),
            self.effective_sigma,
            self.effective_epsilon_k,
        )
        if T is None and rho is None:
            self.bulk_pressure_bar = p_bar
        return p_bar


@dataclass
class MolecularBatch:
    """Static padded (B, N) / (B, D) device batch guaranteeing zero Tinygrad JIT recompilation."""

    materials: list[Material | None]
    batch_size: int
    n_particles: int
    sigmas: Any
    epsilons: Any
    charges: Any
    base_charges: Any = None
    atomic_numbers: Any = None
    atom_mask: Any = None
    molecule_mask: Any = None
    temperature_k: Any = None
    beta: Any = None
    bulk_density_a3: Any = None
    bulk_mu: Any = None
    slit_width_a: Any = None
    conditioning: Any = None
    exclusions: Any = None

    @property
    def num_active_materials(self) -> int:
        return sum(1 for m in self.materials if m is not None)

    @classmethod
    def from_contiguous_arrays(
        cls,
        sigmas: np.ndarray,
        epsilons: np.ndarray,
        charges: np.ndarray,
        atomic_numbers: np.ndarray,
        atom_mask: np.ndarray,
        molecule_mask: np.ndarray,
        temperature_k: np.ndarray,
        bulk_density_a3: np.ndarray,
        bulk_mu: np.ndarray,
        slit_width_a: np.ndarray,
        conditioning: np.ndarray,
        base_charges: np.ndarray | None = None,
        exclusions: np.ndarray | None = None,
        materials: list[Material | None] | None = None,
    ) -> MolecularBatch:
        from tinygrad import Tensor, dtypes

        b_size, n_particles = sigmas.shape[0], sigmas.shape[1]
        temp_np = temperature_k.astype(np.float32)
        arrays = {
            "sigmas": sigmas,
            "epsilons": epsilons,
            "charges": charges,
            "atomic_numbers": atomic_numbers,
            "base_charges": np.zeros((b_size, n_particles), np.float32) if base_charges is None else base_charges,
            "atom_mask": atom_mask,
            "molecule_mask": molecule_mask,
            "temperature_k": temp_np,
            "beta": 1.0 / np.maximum(1e-6, temp_np),
            "bulk_density_a3": bulk_density_a3,
            "bulk_mu": bulk_mu,
            "slit_width_a": slit_width_a,
            "conditioning": conditioning,
            "exclusions": np.zeros((b_size, n_particles, n_particles), np.float32)
            if exclusions is None
            else exclusions,
        }
        tensors = {k: Tensor(v.astype(np.float32, copy=False), dtype=dtypes.float32) for k, v in arrays.items()}
        Tensor.realize(*tensors.values())
        return cls(
            materials=[None] * b_size if materials is None else materials,
            batch_size=b_size,
            n_particles=n_particles,
            **tensors,
        )

    @classmethod
    def create_batch(
        cls,
        materials: list[Material],
        batch_size: int = 512,
        target_n_particles: int = 128,
        default_temp_k: float = 300.0,
    ) -> MolecularBatch:
        shape_bn = (batch_size, target_n_particles)
        sigmas, epsilons, charges, base_q, z_nums, a_mask = (np.zeros(shape_bn, np.float32) for _ in range(6))
        m_mask, rho, mu = (np.zeros(batch_size, np.float32) for _ in range(3))
        temp, slit = np.full(batch_size, default_temp_k, np.float32), np.full(batch_size, 40.0, np.float32)
        cond = np.zeros((batch_size, 8), np.float32)
        cond[:, 2] = default_temp_k

        n_active = min(batch_size, len(materials))
        mats_padded: list[Material | None] = list(materials[:n_active]) + [None] * (batch_size - n_active)
        for b, mat in enumerate(materials[:n_active]):
            m_mask[b] = 1.0
            s_b = [s.sigma for s in mat.sites] if mat.sites else [mat.effective_sigma]
            e_b = [s.epsilon_k for s in mat.sites] if mat.sites else [mat.effective_epsilon_k]
            q_b = [s.charge for s in mat.sites] if mat.sites else [mat.total_charge]
            bq_b = (mat.base_charges or mat.compute_topological_base_charges()) if mat.sites else [mat.total_charge]
            z_b = [getattr(s, "atomic_number", 6) for s in mat.sites] if mat.sites else [6]
            n_s = min(len(s_b), target_n_particles)
            sigmas[b, :n_s], epsilons[b, :n_s], charges[b, :n_s] = s_b[:n_s], e_b[:n_s], q_b[:n_s]
            base_q[b, :n_s], z_nums[b, :n_s], a_mask[b, :n_s] = bq_b[:n_s], z_b[:n_s], 1.0
            temp[b], rho[b], mu[b], slit[b] = (
                mat.temperature_k,
                mat.bulk_density_a3,
                mat.bulk_mu,
                max(40.0, 12.0 * mat.effective_sigma),
            )
            cond[b, :5] = [
                mat.effective_sigma,
                mat.effective_epsilon_k,
                mat.temperature_k,
                mat.bulk_density_a3,
                mat.bulk_mu,
            ]

        return cls.from_contiguous_arrays(
            sigmas,
            epsilons,
            charges,
            z_nums,
            a_mask,
            m_mask,
            temp,
            rho,
            mu,
            slit,
            cond,
            base_charges=base_q,
            materials=mats_padded,
        )
