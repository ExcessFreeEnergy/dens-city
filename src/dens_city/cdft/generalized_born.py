"""
Universal Generalized Born (GB) Electrostatic Solvation Engine.
Evaluates context-dependent dielectric hydration free energy ΔG_GB on device
using Hawkins-Cramer-Truhlar / Grycuk effective Born radii and Still's equation.
"""

from __future__ import annotations

from typing import Optional

from tinygrad import Tensor, dtypes

_BONDI_OVERRIDES: dict[int, float] = {
    0: 0.00,
    1: 1.20,
    2: 1.40,
    3: 1.82,
    4: 1.53,
    5: 1.92,
    6: 1.70,
    7: 1.55,
    8: 1.52,
    9: 1.47,
    10: 1.54,
    11: 2.27,
    12: 1.73,
    13: 1.84,
    14: 2.10,
    15: 1.80,
    16: 1.80,
    17: 1.75,
    18: 1.88,
    19: 2.75,
    20: 2.31,
    35: 1.85,
    53: 1.98,
}
BONDI_VDW_RADII_TABLE: tuple[float, ...] = tuple(_BONDI_OVERRIDES.get(z, 2.00) for z in range(119))

_BONDI_RADII_TENSOR: Optional[Tensor] = None
_PAULING_CHI_TENSOR: Optional[Tensor] = None

# Coulomb electrostatic constant in kcal * Å / (e^2 * mol)
COULOMB_KCAL_A = 332.06371


def get_bondi_radii_tensor() -> Tensor:
    """Lazily allocates and realizes the static Bondi radii tensor on device."""
    global _BONDI_RADII_TENSOR
    if _BONDI_RADII_TENSOR is None:
        _BONDI_RADII_TENSOR = Tensor(list(BONDI_VDW_RADII_TABLE), dtype=dtypes.float32).realize()
    return _BONDI_RADII_TENSOR


def get_pauling_chi_tensor() -> Tensor:
    """Lazily allocates and realizes the static Pauling electronegativity tensor on device."""
    global _PAULING_CHI_TENSOR
    if _PAULING_CHI_TENSOR is None:
        from dens_city.utils.materials import PAULING_ELECTRONEGATIVITIES

        # Padding dummy atoms have Z=0 and must remain 0.0; unknown heavy elements also default neutral (0.0) in GB.
        chi_table = [float(PAULING_ELECTRONEGATIVITIES.get(z, 0.0)) for z in range(119)]
        _PAULING_CHI_TENSOR = Tensor(chi_table, dtype=dtypes.float32).realize()
    return _PAULING_CHI_TENSOR


class GeneralizedBornSolvation:
    """Tensor-native Universal Generalized Born (GB) Solvation Functional."""

    def __init__(
        self,
        dielectric_constant: Optional[float] = None,
        solute_dielectric: float = 1.0,
        radius_offset_a: float = 0.09,
    ):
        if dielectric_constant is not None and dielectric_constant <= 0.0:
            raise ValueError(f"dielectric_constant must be positive, got {dielectric_constant}")
        if solute_dielectric <= 0.0:
            raise ValueError(f"solute_dielectric must be positive, got {solute_dielectric}")
        self.dielectric_constant = float(dielectric_constant) if dielectric_constant is not None else None
        self.solute_dielectric = float(solute_dielectric)
        self.radius_offset_a = float(radius_offset_a)
        self.diag_zero_128 = (1.0 - Tensor.eye(128, dtype=dtypes.float32)).reshape(1, 128, 128, 1).realize()

    def _get_diag_zero(self, n: int) -> Tensor:
        if n <= 128:
            return self.diag_zero_128[:, :n, :n, :]
        return (1.0 - Tensor.eye(n, dtype=dtypes.float32)).reshape(1, n, n, 1)

    @staticmethod
    def _normalize_inputs(
        x: Tensor, atomic_numbers: Tensor, atom_mask: Optional[Tensor]
    ) -> tuple[Tensor, Tensor, Tensor, int, int]:
        if len(x.shape) == 2:
            x = x.reshape(1, -1, 3)
        b, n, _ = x.shape
        if len(atomic_numbers.shape) == 1:
            atomic_numbers = atomic_numbers.reshape(b, n)
        if atom_mask is None:
            atom_mask = (atomic_numbers > 0).cast(dtypes.float32).reshape(b, n, 1)
        elif len(atom_mask.shape) == 2:
            atom_mask = atom_mask.reshape(b, n, 1)
        return x, atomic_numbers, atom_mask, b, n

    def _intrinsic_radii(
        self, atomic_numbers: Tensor, atom_mask: Tensor, b: int, n: int
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Returns (z_clamped, sigma, rho_i) via O(1) device-resident Bondi gather."""
        z_clamped = atomic_numbers.cast(dtypes.int32).clip(0, 118)
        sigma = get_bondi_radii_tensor()[z_clamped].reshape(b, n, 1) * atom_mask
        rho_i = (sigma - self.radius_offset_a).maximum(0.8) * atom_mask
        return z_clamped, sigma, rho_i

    def _compute_born_radii_lazy(
        self,
        x: Tensor,
        sigma: Tensor,
        rho_i: Tensor,
        atom_mask: Tensor,
        d_sq: Optional[Tensor] = None,
        pair_mask: Optional[Tensor] = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Lazy Grycuk smooth volume descreening returning (alpha_out, d_sq, pair_mask)."""
        b, n, _ = x.shape
        if d_sq is None:
            diff = x.reshape(b, n, 1, 3) - x.reshape(b, 1, n, 3)
            d_sq = (diff * diff).sum(axis=-1, keepdim=True)
        d_dist = d_sq.maximum(1e-4).sqrt()
        if pair_mask is None:
            pair_mask = atom_mask.reshape(b, n, 1, 1) * atom_mask.reshape(b, 1, n, 1) * self._get_diag_zero(n)

        denom = (d_dist * d_sq) + (rho_i.reshape(b, n, 1, 1) ** 3)
        descreen = ((0.12 * (sigma.reshape(b, 1, n, 1) ** 3)) / denom.maximum(0.5)) * pair_mask
        alpha_i = rho_i * (1.0 + descreen.sum(axis=2) * atom_mask) * atom_mask
        return alpha_i.maximum(rho_i).minimum(30.0 * atom_mask), d_sq, pair_mask

    def compute_born_radii(self, x: Tensor, atomic_numbers: Tensor, atom_mask: Tensor) -> Tensor:
        """Computes effective Born radii alpha_i(x) in Ångströms with shape (B, N, 1)."""
        b, n, _ = x.shape
        _, sigma, rho_i = self._intrinsic_radii(atomic_numbers, atom_mask, b, n)
        return self._compute_born_radii_lazy(x, sigma, rho_i, atom_mask)[0]

    def compute_solvent_descriptors(
        self,
        x: Tensor,
        atomic_numbers: Tensor,
        atom_mask: Optional[Tensor] = None,
        base_charges: Optional[Tensor] = None,
    ) -> Tensor:
        """Computes 4-channel solvent descriptors (B, N, 4): [0.2*alpha_i, alpha_i/rho_i, q_base, 0.25*chi_i]."""
        x, atomic_numbers, atom_mask, b, n = self._normalize_inputs(x, atomic_numbers, atom_mask)
        if b > 1024:
            return Tensor.cat(
                *[
                    self.compute_solvent_descriptors(
                        x=x[s : min(s + 1024, b)],
                        atomic_numbers=atomic_numbers[s : min(s + 1024, b)],
                        atom_mask=atom_mask[s : min(s + 1024, b)],
                        base_charges=base_charges[s : min(s + 1024, b)] if base_charges is not None else None,
                    )
                    for s in range(0, b, 1024)
                ],
                dim=0,
            )

        z_clamped, sigma, rho_i = self._intrinsic_radii(atomic_numbers, atom_mask, b, n)
        alpha_i, _, _ = self._compute_born_radii_lazy(x, sigma, rho_i, atom_mask)
        beta_i = (alpha_i / rho_i.maximum(0.5)) * atom_mask
        bq = base_charges.reshape(b, n, 1) * atom_mask if base_charges is not None else atom_mask.zeros_like()
        chi_i = (get_pauling_chi_tensor()[z_clamped].reshape(b, n, 1) * 0.25) * atom_mask
        return Tensor.cat(alpha_i * 0.2, beta_i, bq, chi_i, dim=-1)

    def compute_solvation_free_energy(
        self,
        x: Tensor,
        charges: Tensor,
        atomic_numbers: Tensor,
        atom_mask: Optional[Tensor] = None,
        dielectric_constant: Optional[float | Tensor] = None,
    ) -> Tensor:
        """Computes Generalized Born electrostatic solvation free energy ΔG_GB (B,) in kcal/mol."""
        x, atomic_numbers, atom_mask, b, n = self._normalize_inputs(x, atomic_numbers, atom_mask)
        eps_solv = dielectric_constant if dielectric_constant is not None else self.dielectric_constant
        if eps_solv is None:
            raise ValueError(
                "Solvent dielectric constant must be explicitly provided (e.g. from SolventProperties or target environment)."
            )

        if isinstance(eps_solv, Tensor):
            eps_factor = 0.5 * ((1.0 / self.solute_dielectric) - (1.0 / eps_solv.maximum(1.0).reshape(b)))
        else:
            if float(eps_solv) <= 0.0:
                raise ValueError(f"dielectric_constant must be positive, got {eps_solv}")
            eps_val = 0.5 * ((1.0 / self.solute_dielectric) - (1.0 / max(1.0, float(eps_solv))))
            # Fresh 1-element BUFFER avoids Ops.CONST baking AND avoids in-place aliasing across lazy graphs
            eps_factor = Tensor([eps_val], dtype=dtypes.float32)

        _, sigma, rho_i = self._intrinsic_radii(atomic_numbers, atom_mask, b, n)
        alpha, d_sq, _ = self._compute_born_radii_lazy(x, sigma, rho_i, atom_mask)

        # Unified Still (B, N, N) matrix: i==j gives d_sq=0, exp_damp=1 => q_i^2 / max(alpha_i, 0.5) self-energy.
        q_real = charges.reshape(b, n, 1) * atom_mask
        mask_ij = atom_mask.reshape(b, n, 1, 1) * atom_mask.reshape(b, 1, n, 1)
        q_prod = q_real.reshape(b, n, 1, 1) * q_real.reshape(b, 1, n, 1)
        a_prod = alpha.reshape(b, n, 1, 1) * alpha.reshape(b, 1, n, 1)
        f_gb = (d_sq + a_prod * (-d_sq / (4.0 * a_prod.maximum(0.25))).exp()).maximum(0.25).sqrt()

        # Two-stage reduction over j then i enables parallel GROUP_REDUCE + float4 UPCAST in Tinygrad.
        e_per_atom = ((q_prod / f_gb) * mask_ij).sum(axis=(2, 3)).contiguous()
        return -eps_factor * COULOMB_KCAL_A * e_per_atom.sum(axis=1)
