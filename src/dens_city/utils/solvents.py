"""Generic physical solvent repository with atomic asset validation and Onsager-Kirkwood-Fröhlich QSPR."""

from __future__ import annotations

import functools
import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from dens_city.utils.thermo import AVOGADRO, K_BOLTZMANN_J

_EPSILON_0 = 8.8541878128e-12
_DEBYE_TO_CM = 3.33564e-30
_VACUUM_LITERALS = frozenset(("vacuum", "gas", "vapor", "none", ""))
_REQUIRED_SOLVENT_FIELDS = (
    "dielectric_constant",
    "refractive_index",
    "density_g_cm3",
    "surface_tension_mn_m",
    "solvent_class",
    "molecular_weight",
)
# (keywords, solvent_class, density_g_cm3, surface_tension_mn_m, dipole_debye)
_KEYWORD_SOLVENT_RULES: tuple[tuple[tuple[str, ...], str, float, float, float], ...] = (
    (("ether", "ox", "furan", "thf", "glyme", "dioxane"), "ether", 0.75, 24.0, 1.2),
    (("chloro", "bromo", "fluoro", "iodo", "halo"), "chlorinated", 1.30, 27.0, 1.5),
    (("benzene", "tolu", "xyl", "aromat"), "aromatic", 0.88, 28.5, 0.3),
    (("ol", "water", "acid", "amine"), "polar_protic", 1.00, 30.0, 1.7),
    (("nitrile", "sulfoxide", "formamide", "ketone", "one", "ester", "acetate"), "polar_aprotic", 0.95, 26.0, 2.8),
)
_DEFAULT_KEYWORD_RULE = ("alkane_nonpolar", 0.75, 22.0, 0.0)


@dataclass(frozen=True)
class SolventProperties:
    """Thermodynamic, electrostatic, and structural parameters for a liquid solvent matrix."""

    name: str
    aliases: tuple[str, ...]
    dielectric_constant: float
    refractive_index: float
    density_g_cm3: float
    surface_tension_mn_m: float
    solvent_class: str
    molecular_weight: float = 100.0
    abraham_alpha: float = 0.0
    abraham_beta: float = 0.0
    abraham_pi2: float = 0.0
    dipole_moment_debye: float = 0.0
    smiles: str | None = None

    @property
    def optical_dielectric(self) -> float:
        return self.refractive_index**2

    @property
    def molar_volume_cm3_mol(self) -> float:
        return self.molecular_weight / max(1e-4, self.density_g_cm3)

    @property
    def number_density_a3(self) -> float:
        return float((self.density_g_cm3 * AVOGADRO) / (max(1.0, self.molecular_weight) * 1e24))

    @property
    def kinetic_diameter_a(self) -> float:
        return float((6.0 * ((self.molar_volume_cm3_mol * 1e24) / AVOGADRO) / math.pi) ** (1.0 / 3.0))

    @property
    def hbond_capacity(self) -> float:
        return self.abraham_alpha + self.abraham_beta


def normalize_solvent_name(name: str) -> str:
    s = str(name).strip().upper().replace("(\\XB1)", "").replace("(±)", "").replace("(+/-)", "")
    return re.sub(r"\s+", " ", s).strip().strip(" -_")


def estimate_dielectric_from_polarizability_and_dipole(
    dipole_debye: float,
    polarizability_angstrom3: float,
    molecular_weight: float,
    density_g_cm3: float,
    temp_k: float = 298.15,
    kirkwood_g: float = 1.0,
) -> float:
    """First-principles static dielectric constant epsilon_r via Onsager-Kirkwood-Fröhlich + Lorentz-Lorenz."""
    if molecular_weight <= 0.0 or density_g_cm3 <= 0.0:
        return 2.0
    rho_num = (density_g_cm3 * 1e6 / molecular_weight) * AVOGADRO
    p_elec = min(0.85, max(0.01, (4.0 * math.pi / 3.0) * rho_num * max(0.1, polarizability_angstrom3) * 1e-30))
    n2 = (1.0 + 2.0 * p_elec) / max(1e-4, 1.0 - p_elec)
    y_orient = (rho_num * max(1.0, float(kirkwood_g)) * ((abs(dipole_debye) * _DEBYE_TO_CM) ** 2)) / (
        9.0 * _EPSILON_0 * K_BOLTZMANN_J * max(1.0, temp_k)
    )
    b_prime = n2 + y_orient * ((n2 + 2.0) ** 2)
    return max(1.8, min(250.0, float((b_prime + math.sqrt(max(0.0, b_prime * b_prime + 8.0 * (n2 * n2)))) / 4.0)))


class SolventDatabase:
    """Extensible physical solvent repository backed by external JSON assets (zero hardcoded tables)."""

    _default_instance: SolventDatabase | None = None

    def __init__(self, data_path: Path | str | None = None):
        self._solvents: dict[str, SolventProperties] = {}
        self._alias_map: dict[str, str] = {}
        self._sep_map: dict[str, str] = {}
        self._loaded_paths: list[Path] = []
        if data_path is not None:
            p = Path(data_path)
            if p.exists() and p.is_file():
                self.load_from_file(p)
        else:
            for p in self._find_candidate_paths():
                if p.exists() and p.is_file():
                    self.load_from_file(p)
                    break

    @staticmethod
    def _find_candidate_paths(explicit_path: Path | str | None = None) -> list[Path]:
        candidates = [Path(explicit_path)] if explicit_path else []
        if env_path := os.environ.get("SOLVENT_DATABASE_PATH"):
            candidates.append(Path(env_path))
        resolved = Path(__file__).resolve()
        repo_root = next((p for p in resolved.parents if (p / "pyproject.toml").exists()), resolved.parents[-1])
        return candidates + [
            resolved.parent.parent / "data" / "solvent_database.json",
            Path.cwd() / "data" / "solvent_database.json",
            repo_root / "data" / "solvent_database.json",
            Path.cwd() / "data" / "test_data" / "solvent_database.json",
            repo_root / "data" / "test_data" / "solvent_database.json",
        ]

    @staticmethod
    def _parse_entry(name: str, item: Any, source: Path) -> SolventProperties:
        if not isinstance(item, dict):
            raise ValueError(f"Solvent entry '{name}' in {source} must be a JSON object.")
        if missing := [k for k in _REQUIRED_SOLVENT_FIELDS if item.get(k) is None]:
            raise ValueError(f"Solvent entry '{name}' in {source} is missing required physical fields: {missing}")
        eps, n_d = float(item["dielectric_constant"]), float(item["refractive_index"])
        rho, mw, gamma = (
            float(item["density_g_cm3"]),
            float(item["molecular_weight"]),
            float(item["surface_tension_mn_m"]),
        )
        if (
            not all(math.isfinite(v) for v in (eps, n_d, rho, mw, gamma))
            or eps < 1.0
            or n_d < 1.0
            or rho <= 0.0
            or mw <= 0.0
            or gamma < 0.0
        ):
            raise ValueError(
                f"Solvent entry '{name}' in {source} has non-physical bounds: "
                f"eps={eps}, n_D={n_d}, rho={rho}, mw={mw}, gamma={gamma}"
            )
        return SolventProperties(
            name=str(item.get("name") or name).upper(),
            aliases=tuple(item.get("aliases") or ()),
            dielectric_constant=eps,
            refractive_index=n_d,
            density_g_cm3=rho,
            surface_tension_mn_m=gamma,
            solvent_class=str(item["solvent_class"]),
            molecular_weight=mw,
            abraham_alpha=float(item.get("abraham_alpha", 0.0)),
            abraham_beta=float(item.get("abraham_beta", 0.0)),
            abraham_pi2=float(item.get("abraham_pi2", 0.0)),
            dipole_moment_debye=float(item.get("dipole_moment_debye", 0.0)),
        )

    def load_from_file(self, path: Path | str) -> int:
        p = Path(path)
        if not p.exists():
            return 0
        data: dict[str, Any] = json.loads(p.read_text(encoding="utf-8"))
        staged = [self._parse_entry(name, item, p) for name, item in data.items()]
        for props in staged:
            self.register_solvent(props)
        self._loaded_paths.append(p)
        return len(staged)

    @staticmethod
    def _separator_key(canon_name: str) -> str:
        return re.sub(r"[\s_-]+", "-", canon_name)

    def register_solvent(self, props: SolventProperties) -> None:
        canon = normalize_solvent_name(props.name)
        self._solvents[canon] = props
        for key in (canon, *(normalize_solvent_name(a) for a in props.aliases)):
            self._alias_map[key] = canon
            self._sep_map[self._separator_key(key)] = canon
        if self is SolventDatabase._default_instance:
            get_solvent_properties.cache_clear()
            get_solvent_dielectric.cache_clear()

    def get(self, name: str) -> SolventProperties | None:
        clean = normalize_solvent_name(name)
        canon = self._alias_map.get(clean) or self._sep_map.get(self._separator_key(clean))
        return self._solvents.get(canon) if canon else None

    def list_solvents(self) -> tuple[str, ...]:
        return tuple(sorted(self._solvents.keys()))

    @classmethod
    def get_default(cls) -> SolventDatabase:
        if cls._default_instance is None:
            cls._default_instance = cls()
        return cls._default_instance


def _estimate_rdkit_dipole(mol_h: Any, tpsa: float) -> float:
    from rdkit.Chem import AllChem

    try:
        if AllChem.EmbedMolecule(mol_h, randomSeed=42, maxAttempts=10) != 0:
            return float(max(0.0, 0.05 * tpsa))
        conf, mp = mol_h.GetConformer(), AllChem.MMFFGetMoleculeProperties(mol_h)
        if mp is not None:
            charges = [mp.GetMMFFPartialCharge(i) for i in range(mol_h.GetNumAtoms())]
        else:
            AllChem.ComputeGasteigerCharges(mol_h)
            charges = [
                float(q)
                if a.HasProp("_GasteigerCharge")
                and (q := a.GetProp("_GasteigerCharge")) not in ("nan", "-nan", "inf", "-inf")
                else 0.0
                for a in mol_h.GetAtoms()
            ]
        dip = sum((charges[i] * np.array(conf.GetAtomPosition(i)) for i in range(mol_h.GetNumAtoms())), np.zeros(3))
        return float(np.linalg.norm(dip) * 4.8032)
    except Exception:
        return float(max(0.0, 0.05 * tpsa))


def _derive_from_rdkit_mol(
    mol: Any,
    clean: str,
    raw_name: str,
    molecular_weight: float | None,
    density_g_cm3: float | None,
    dipole_moment_debye: float | None,
    polarizability_a3: float | None,
) -> SolventProperties:
    from rdkit import Chem
    from rdkit.Chem import Crippen, Descriptors, Lipinski

    mw = float(Descriptors.ExactMolWt(mol) if molecular_weight is None else molecular_weight)
    mr, tpsa, mol_h = float(Crippen.MolMR(mol)), float(Descriptors.TPSA(mol)), Chem.AddHs(mol)
    hbd_atoms = sum(
        sum(1 for n in a.GetNeighbors() if n.GetSymbol() == "H")
        for a in mol_h.GetAtoms()
        if a.GetSymbol() in ("O", "N", "S")
    )
    hba_atoms = sum(1 for a in mol_h.GetAtoms() if a.GetSymbol() in ("O", "N") and a.GetFormalCharge() <= 0)
    hbd_val, hba_val = max(int(Lipinski.NumHDonors(mol)), hbd_atoms), max(int(Lipinski.NumHAcceptors(mol)), hba_atoms)

    is_hal = any(a.GetAtomicNum() in (9, 17, 35, 53) for a in mol.GetAtoms())
    is_aromatic = any(a.GetIsAromatic() for a in mol.GetAtoms())
    has_ether = hbd_val == 0 and any(
        a.GetAtomicNum() == 8 and a.GetDegree() == 2 and not any(b.GetIsAromatic() for b in a.GetNeighbors())
        for a in mol.GetAtoms()
    )
    s_class, default_rho = next(
        (
            (cls, r)
            for cond, cls, r in (
                (hbd_val > 0, "polar_protic", 1.00),
                (is_hal, "chlorinated", 1.30),
                (is_aromatic, "aromatic", 0.88),
                (tpsa > 15.0, "polar_aprotic", 0.95),
                (has_ether, "ether", 0.75),
            )
            if cond
        ),
        ("alkane_nonpolar", 0.75),
    )

    rho = float(default_rho if density_g_cm3 is None else density_g_cm3)
    alpha_pol = float(0.39643 * mr if polarizability_a3 is None else polarizability_a3)
    fn = min(0.45, max(0.05, (mr * rho) / max(1.0, mw)))
    n_d = math.sqrt((1.0 + 2.0 * fn) / max(1e-4, 1.0 - fn))
    mu = float(dipole_moment_debye) if dipole_moment_debye is not None else _estimate_rdkit_dipole(mol_h, tpsa)

    alpha_h, beta_h, pi2 = (
        min(1.5, 0.35 * hbd_val),
        min(1.5, 0.25 * hba_val + 0.005 * tpsa),
        min(1.5, 0.20 * mu + 0.005 * tpsa),
    )
    hbond_factor = alpha_h * beta_h
    gk = 1.0 + 2.2 * hbond_factor + 0.4 * alpha_h if hbond_factor > 0.05 else (1.0 + 0.3 * alpha_h)
    eps_r = estimate_dielectric_from_polarizability_and_dipole(mu, alpha_pol, mw, rho, kirkwood_g=gk)
    gamma = float(18.0 + 10.0 * pi2 + 950.0 * hbond_factor / max(1.0, (mw / max(0.1, rho)) ** (2.0 / 3.0)))
    return SolventProperties(
        name=clean,
        aliases=(),
        dielectric_constant=float(round(eps_r, 2)),
        refractive_index=float(round(n_d, 4)),
        density_g_cm3=rho,
        surface_tension_mn_m=gamma,
        solvent_class=s_class,
        molecular_weight=mw,
        abraham_alpha=float(alpha_h),
        abraham_beta=float(beta_h),
        abraham_pi2=float(pi2),
        dipole_moment_debye=mu,
        smiles=raw_name.strip(),
    )


@functools.lru_cache(maxsize=1024)
def derive_solvent_properties_from_structure(
    name: str,
    molecular_weight: float | None = None,
    density_g_cm3: float | None = None,
    dipole_moment_debye: float | None = None,
    polarizability_a3: float | None = None,
) -> SolventProperties:
    """First-principles / QSPR derivation of solvent parameters from SMILES/InChI or chemical name."""
    clean, mol = normalize_solvent_name(name), None
    try:
        from rdkit import Chem

        mol = Chem.MolFromSmiles(name) or Chem.MolFromInchi(name)
    except Exception:
        mol = None
    if mol is not None:
        return _derive_from_rdkit_mol(
            mol, clean, name, molecular_weight, density_g_cm3, dipole_moment_debye, polarizability_a3
        )

    clean_lower = clean.lower()
    s_class, default_rho, default_gamma, default_mu = next(
        (
            (cls, rho, gam, mu)
            for kws, cls, rho, gam, mu in _KEYWORD_SOLVENT_RULES
            if any(k in clean_lower for k in kws)
        ),
        _DEFAULT_KEYWORD_RULE,
    )
    mw = float(100.0 if molecular_weight is None else molecular_weight)
    rho = float(default_rho if density_g_cm3 is None else density_g_cm3)
    mu = float(default_mu if dipole_moment_debye is None else dipole_moment_debye)
    eps_r = estimate_dielectric_from_polarizability_and_dipole(
        mu, float(mw / 10.0 if polarizability_a3 is None else polarizability_a3), mw, rho
    )
    return SolventProperties(
        name=clean,
        aliases=(),
        dielectric_constant=float(round(eps_r, 2)),
        refractive_index=1.40,
        density_g_cm3=rho,
        surface_tension_mn_m=float(default_gamma),
        solvent_class=s_class,
        molecular_weight=mw,
        dipole_moment_debye=mu,
    )


VACUUM_PROPERTIES = SolventProperties(
    name="vacuum",
    aliases=("vacuum", "gas", "vapor", "none", ""),
    dielectric_constant=1.0,
    refractive_index=1.0,
    density_g_cm3=0.0,
    surface_tension_mn_m=0.0,
    solvent_class="vacuum",
    molecular_weight=0.0,
)


def _is_vacuum_name(name: str) -> bool:
    return not name or str(name).strip().lower() in _VACUUM_LITERALS


@functools.lru_cache(maxsize=1024)
def get_solvent_properties(name: str) -> SolventProperties:
    if _is_vacuum_name(name):
        return VACUUM_PROPERTIES
    props = SolventDatabase.get_default().get(name)
    return props if props is not None else derive_solvent_properties_from_structure(name)


def adjust_dielectric_for_temperature(props: SolventProperties, temp_k: float | None = None) -> float:
    eps_298 = float(props.dielectric_constant)
    if eps_298 <= 1.0 or props.solvent_class == "vacuum":
        return 1.0
    if temp_k is not None and temp_k > 0:
        b_coef = 0.0046 if props.solvent_class == "polar_protic" else 0.0020
        return float(
            max(max(1.0, min(eps_298, props.optical_dielectric)), eps_298 * math.exp(-b_coef * (temp_k - 298.15)))
        )
    return eps_298


@functools.lru_cache(maxsize=1024)
def get_solvent_dielectric(name: str, default: float | None = None, temp_k: float | None = None) -> float:
    props = VACUUM_PROPERTIES if _is_vacuum_name(name) else SolventDatabase.get_default().get(name)
    if props is None:
        if default is not None:
            return float(default)
        raise KeyError(f"Solvent '{name}' not found in SolventDatabase and no default dielectric provided.")
    return adjust_dielectric_for_temperature(props, temp_k=temp_k)


def get_solvent_descriptors_vector(name: str) -> np.ndarray:
    """7D physical solvent descriptor vector [f_eps, f_n, gamma_scale, ln(1+V_m/50), alpha, beta, tanh(mu/3)]."""
    props = get_solvent_properties(name)
    eps, n = max(1.0, props.dielectric_constant), max(1.0, props.refractive_index)
    return np.array(
        [
            (eps - 1.0) / (2.0 * eps + 1.0),
            (n * n - 1.0) / (n * n + 2.0),
            props.surface_tension_mn_m / max(1.0, props.surface_tension_mn_m + 25.0),
            math.log1p(max(0.0, props.molar_volume_cm3_mol) / 50.0),
            props.abraham_alpha,
            props.abraham_beta,
            math.tanh(max(0.0, props.dipole_moment_debye) / 3.0),
        ],
        dtype=np.float32,
    )


def list_registered_solvents() -> tuple[str, ...]:
    return SolventDatabase.get_default().list_solvents()
