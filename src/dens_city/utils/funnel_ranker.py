"""
Multi-Objective Funnel Ranker for dens-city.
Filters and ranks molecular candidates against coupled cDFT thermodynamics,
Boltzmann Flow log-likelihood, EGNN microscopic energy/forces, and RDKit SA Score.
"""

from __future__ import annotations

import csv
import io
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from dens_city.runtime_helpers import atomic_write_text
from dens_city.utils.pipeline import MaterialPipelineResult

try:
    from rdkit import Chem
    from rdkit.Contrib.SA_Score import sascorer

    HAS_RDKIT_SA = True
except ImportError:
    HAS_RDKIT_SA = False


def compute_sa_score(smiles: str = "", mol2_content: str = "") -> Optional[float]:
    """Computes RDKit Synthetic Accessibility (SA) Score (1.0 easy .. 10.0 difficult), or None if unavailable."""
    if not HAS_RDKIT_SA:
        return None
    try:
        mol = (Chem.MolFromSmiles(smiles) if smiles else None) or (
            Chem.MolFromMol2Block(mol2_content) if mol2_content else None
        )
        if mol is not None:
            return float(sascorer.calculateScore(mol))
    except Exception:
        pass
    return None


@dataclass
class RankedCandidate:
    """Evaluated and scored molecular candidate across all funnel stages."""

    rank: int
    name: str
    funnel_score: float
    rl_reward: float
    wall_pressure_bar: float
    target_wall_pressure_bar: float
    contact_ratio: float = 1.0
    solvation_free_energy_kcal_mol: float = 0.0
    target_solvation_kcal: float = 0.0
    bg_log_likelihood: float = 0.0
    bg_energy_mean: float = 0.0
    bg_energy_var: float = 0.0
    egnn_energy: float = 0.0
    egnn_force_rms: float = 0.0
    molecular_weight: float = 0.0
    num_sites: int = 0
    pmi_linearity: float = 0.0
    aromatic_density: float = 0.0
    rotatable_fraction: float = 0.0
    youngs_modulus_gpa: float = 0.0
    shear_modulus_gpa: float = 0.0
    tensile_strength_gpa: float = 0.0
    fracture_toughness_mj_m3: float = 0.0
    intrinsic_density_g_cm3: float = 0.0
    egnn_axial_modulus_gpa: float = 0.0
    mol2_content: str = ""
    sa_score: Optional[float] = None
    smiles: str = ""
    wl_hash: int = 0
    is_pareto_optimal: bool = False

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d.pop("mol2_content", None)
        return d


def _deduplicate_candidates(evaluated: List[RankedCandidate]) -> List[RankedCandidate]:
    """Keeps the highest-scoring conformer per canonical SMILES or WL graph hash."""
    unique: Dict[str, RankedCandidate] = {}
    for cand in evaluated:
        key = cand.smiles.strip() or (f"wl_{cand.wl_hash}" if cand.wl_hash != 0 else cand.name)
        if key not in unique or cand.funnel_score > unique[key].funnel_score:
            unique[key] = cand
    return list(unique.values())


def _mark_pareto_frontier(candidates: List[RankedCandidate]) -> None:
    """Assigns 1-based rank and marks non-dominated candidates across thermodynamics + physical AQS mechanics."""
    objs = [
        (
            c.wall_pressure_bar,
            c.bg_log_likelihood,
            -(c.egnn_energy if c.egnn_energy != 0.0 else c.bg_energy_mean),
            -c.egnn_force_rms,
            c.tensile_strength_gpa,
            c.fracture_toughness_mj_m3,
            c.rl_reward,
        )
        for c in candidates
    ]
    for i, (c, o1) in enumerate(zip(candidates, objs)):
        c.rank = i + 1
        c.is_pareto_optimal = not any(
            i != j and all(b >= a for a, b in zip(o1, o2)) and any(b > a for a, b in zip(o1, o2))
            for j, o2 in enumerate(objs)
        )


class FunnelRanker:
    """Ranks candidate molecules using coupled cDFT + Boltzmann Flow + EGNN MLFF observables with an SA gate."""

    def __init__(
        self,
        target_spec: Dict[str, Any],
        w_rl: float = 0.30,
        w_cdft: float = 0.30,
        w_boltzmann: float = 0.20,
        w_egnn: float = 0.20,
        alpha_energy: float = 0.001,
        beta_logp: float = 0.05,
        gamma_var: float = 0.0001,
        alpha_egnn_energy: float = 0.001,
        beta_egnn_force: float = 0.01,
        max_sa_score: Optional[float] = None,
        enable_sa_filter: bool = True,
    ):
        self.target_spec = target_spec
        self.w_rl, self.w_cdft, self.w_boltzmann, self.w_egnn = w_rl, w_cdft, w_boltzmann, w_egnn
        self.alpha_energy, self.beta_logp, self.gamma_var = alpha_energy, beta_logp, gamma_var
        self.alpha_egnn_energy, self.beta_egnn_force = alpha_egnn_energy, beta_egnn_force
        self.min_p_wall = float(target_spec.get("min_wall_pressure_bar", 15.0))
        self.min_contact_ratio = float(target_spec.get("min_contact_ratio", self.min_p_wall))
        self.max_solv = float(target_spec.get("max_solvation_kcal", -3.0))
        self.max_mw = float(target_spec.get("max_molecular_weight", 850.0))
        self.max_sa_score = float(max_sa_score if max_sa_score is not None else target_spec.get("max_sa_score", 6.0))
        self.enable_sa_filter = bool(enable_sa_filter)
        self.last_num_dropped_sa: int = 0

    def _score_candidate(
        self, meta: Dict[str, Any], res: Optional[MaterialPipelineResult]
    ) -> Optional[RankedCandidate]:
        smiles_str, mol2_str = meta.get("smiles", ""), meta.get("mol2", "")
        raw_sa = meta.get("sa_score")
        sa_score = float(raw_sa) if raw_sa is not None else compute_sa_score(smiles=smiles_str, mol2_content=mol2_str)
        num_heavy = max(1, int(meta.get("num_sites", meta.get("num_atoms", 20))))
        if (
            self.enable_sa_filter
            and sa_score is not None
            and sa_score > max(self.max_sa_score, 0.18 * float(num_heavy) + 1.5)
        ):
            return None

        def _val(attr: str, meta_key: str = "", default: float = 0.0) -> float:
            v = getattr(res, attr, None) if res is not None else None
            return float(v) if v is not None else float(meta.get(meta_key, default) if meta_key else default)

        rl_reward = float(meta.get("rl_reward", 0.0))
        p_w = float(res.wall_pressure_bar) if res else float(meta.get("p_wall", 0.0))
        contact_ratio = _val("contact_ratio", "contact_ratio", 1.0)
        solv_e = _val("solvation_free_energy_kcal_mol", "omega_solv", 0.0)
        bg_logp, bg_u_mean, bg_u_var = _val("bg_log_likelihood"), _val("bg_energy_mean"), _val("bg_energy_var")
        egnn_u, egnn_f_rms = _val("egnn_energy"), _val("egnn_force_rms")

        has_cr = (res is not None and getattr(res, "contact_ratio", None) is not None) or meta.get(
            "contact_ratio"
        ) is not None
        p_ratio = (
            (contact_ratio / max(1.0, self.min_contact_ratio))
            if (has_cr and contact_ratio > 0.0)
            else (p_w / max(1.0, self.min_p_wall) if p_w > 0.0 else max(0.0, contact_ratio))
        )
        s_cdft_solv = (
            (1.0 + 0.1 * min(10.0, self.max_solv - solv_e))
            if solv_e <= self.max_solv
            else max(-2.0, 1.0 - float(math.log1p(math.exp(min(20.0, solv_e - self.max_solv)))))
        )
        s_cdft = 0.7 * min(3.0, p_ratio) + 0.3 * s_cdft_solv
        s_bg = (
            self.beta_logp * bg_logp
            - self.alpha_energy * max(-10000.0, min(10000.0, bg_u_mean))
            - self.gamma_var * min(50000.0, bg_u_var)
        )
        u_per_atom = egnn_u / float(max(1, int(meta.get("num_atoms", meta.get("num_sites", 20)))))
        s_egnn = -self.alpha_egnn_energy * max(-1000.0, min(5000.0, u_per_atom)) - self.beta_egnn_force * min(
            100.0, egnn_f_rms
        )
        total_score = (
            self.w_rl * max(0.0, rl_reward) + self.w_cdft * s_cdft + self.w_boltzmann * s_bg + self.w_egnn * s_egnn
        )

        return RankedCandidate(
            rank=0,
            name=meta["name"],
            funnel_score=float(total_score),
            rl_reward=rl_reward,
            wall_pressure_bar=p_w,
            target_wall_pressure_bar=self.min_p_wall,
            contact_ratio=contact_ratio,
            solvation_free_energy_kcal_mol=solv_e,
            target_solvation_kcal=self.max_solv,
            bg_log_likelihood=bg_logp,
            bg_energy_mean=bg_u_mean,
            bg_energy_var=bg_u_var,
            egnn_energy=egnn_u,
            egnn_force_rms=egnn_f_rms,
            molecular_weight=float(meta.get("mw", 0.0)),
            num_sites=int(meta.get("num_atoms", 0)),
            pmi_linearity=float(meta.get("pmi_linearity", 0.0)),
            aromatic_density=float(meta.get("aromatic_density", 0.0)),
            rotatable_fraction=float(meta.get("rotatable_fraction", 0.0)),
            youngs_modulus_gpa=float(meta.get("youngs_modulus_gpa", 0.0)),
            shear_modulus_gpa=float(meta.get("shear_modulus_gpa", 0.0)),
            tensile_strength_gpa=float(meta.get("tensile_strength_gpa", 0.0)),
            fracture_toughness_mj_m3=float(meta.get("fracture_toughness_mj_m3", 0.0)),
            intrinsic_density_g_cm3=float(meta.get("intrinsic_density_g_cm3", 0.0)),
            egnn_axial_modulus_gpa=float(meta.get("egnn_axial_modulus_gpa", 0.0)),
            mol2_content=mol2_str,
            sa_score=sa_score,
            smiles=smiles_str,
            wl_hash=int(meta.get("wl_hash", 0)),
        )

    def rank_candidates(
        self,
        candidate_metadata: List[Dict[str, Any]],
        pipeline_results: List[MaterialPipelineResult],
    ) -> List[RankedCandidate]:
        """Scores, SA-gates, deduplicates, sorts, and marks Pareto-optimal candidates."""
        results_by_name = {r.material_name: r for r in pipeline_results}
        scored = [self._score_candidate(m, results_by_name.get(m["name"])) for m in candidate_metadata]
        evaluated = [c for c in scored if c is not None]
        self.last_num_dropped_sa = len(scored) - len(evaluated)
        deduped = sorted(_deduplicate_candidates(evaluated), key=lambda c: c.funnel_score, reverse=True)
        _mark_pareto_frontier(deduped)
        return deduped

    def export_results(
        self,
        ranked_candidates: List[RankedCandidate],
        out_dir: str | Path,
        top_k: int = 20,
    ) -> Dict[str, Any]:
        """Exports top-K candidates to .mol2 files, CSV summary, and Markdown report."""
        out_path = Path(out_dir)
        mol2_dir = out_path / "top_candidates_mol2"
        mol2_dir.mkdir(parents=True, exist_ok=True)
        top_list = ranked_candidates[:top_k]

        for c in top_list:
            if c.mol2_content:
                safe = re.sub(r"[^\w\-]", "_", c.name).strip("_") or f"cand_{c.rank}"
                atomic_write_text(mol2_dir / f"rank_{c.rank:02d}_{safe}.mol2", c.mol2_content)

        csv_file = out_path / "funnel_summary.csv"
        if top_list:
            buf = io.StringIO()
            writer = csv.DictWriter(buf, fieldnames=list(top_list[0].to_dict().keys()))
            writer.writeheader()
            writer.writerows(c.to_dict() for c in top_list)
            atomic_write_text(csv_file, buf.getvalue())

        md_file = out_path / "funnel_report.md"
        lines = [
            "# Generative Molecular Funnel Report (Quantum-Refined & SA-Gated)",
            "",
            f"**Total Candidates Screened**: {len(ranked_candidates)} | **Top Candidates Exported**: {len(top_list)}",
            "",
            "| Rank | Candidate | Score | SA Score | P_wall (bar) | ln p(x) | <U_3D> (K) | U_EGNN (kcal/mol) | F_RMS | MW (amu) | Sites | Pareto |",
            "|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|",
            *(
                f"| {c.rank} | `{c.name}` | **{c.funnel_score:+.3f}** | {f'{c.sa_score:.2f}' if c.sa_score is not None else 'N/A'} | "
                f"{c.wall_pressure_bar:.1f} / {c.target_wall_pressure_bar:.1f} | {c.bg_log_likelihood:+.2f} | {c.bg_energy_mean:.1f} | "
                f"{c.egnn_energy:.1f} | {c.egnn_force_rms:.2f} | {c.molecular_weight:.1f} | {c.num_sites} | {'Yes' if c.is_pareto_optimal else 'No'} |"
                for c in top_list
            ),
        ]
        atomic_write_text(md_file, "\n".join(lines) + "\n")
        return {
            "total_candidates": len(ranked_candidates),
            "top_k_exported": len(top_list),
            "csv_path": str(csv_file),
            "report_path": str(md_file),
            "mol2_dir": str(mol2_dir),
            "top_candidates": [c.to_dict() for c in top_list],
        }
