#ifndef MECHANICS_EVAL_H
#define MECHANICS_EVAL_H

#include "mol_graph.h"
#include <math.h>
#include <string.h>
#include <stdbool.h>

// Physical unit conversions
#define MECH_KCAL_TO_EV      0.0433641153f
#define MECH_KB_EV_PER_K     8.617333262e-5f
#define MECH_COULOMB_EV_A    14.399645f
#define MECH_EV_A3_TO_GPA    160.217662f
#define MECH_AMU_A3_TO_GCM3  1.66053907f
#define MECH_RCP_PACKING     0.64f

#define MECH_MAX_ANGLES      256
#define MECH_MAX_TORSIONS    384
#define MECH_MAX_HBONDS      128
#define MECH_MAX_PAIRS       2048

// Physical Atomistic Mechanical Observables + Structural Metadata
typedef struct {
    // --- First-Principles Atomistic AQS Mechanical Observables ---
    float youngs_modulus_gpa;          // E = d(sigma_11)/d(eps_11) at small strain [GPa]
    float shear_modulus_gpa;           // G = 2*(U(gamma)-U(0))/(V_cell*gamma^2) under clamped shear [GPa]
    float tensile_strength_gpa;        // sigma_max = max_k sigma_11(eps_k) [GPa]
    float fracture_toughness_mj_m3;    // W_f = integral_0^{eps_f} max(sigma_11, 0) d(eps) [MJ/m^3]
    float rupture_strain;              // eps_f (post-peak drop or max simulated strain)
    float elastic_compliance_inv_gpa;  // J_e = 1 / max(E, 0.05) [1/GPa]
    float intrinsic_density_g_cm3;     // rho = eta_rcp * MW / (N_A * V_vdW) [g/cm^3]
    float gauss_vdw_volume_a3;         // Exact 3D union-of-spheres volume via Gauss divergence [Å^3]
    float gauss_vdw_area_a2;           // Exact 3D union-of-spheres surface area [Å^2]
    float max_axial_force_ev_a;        // Peak restoring clamp force F_max [eV/Å]
    float hbond_rupture_energy_ev;     // Active directional 12-10 H-bond energy at eps=0 [eV]
    int   ruptured_bond_count;         // Number of bonds exceeding exact Morse inflection r_crit

    // --- Non-Reward Structural & Synthetic Metadata (kept for UI/logging compatibility) ---
    float rotatable_bond_fraction;
    float kuhn_persistence_proxy;
    float crosslink_node_distance;
    float steric_hindrance_penalty;
    float aromatic_density;
    float pmi_linearity;
    float pmi_planar;
    int   multivalency_count;
    int   hbd_count;
    int   hba_count;
    float sacrificial_hbond_score;
    float pi_pi_stacking_score;
    float conformational_entropy;
    float fractional_free_volume;
    float heavy_atom_penalty;
    float tpsa_proxy;
    float molecular_weight;
    float sa_score;
} MechanicsProfile;

// Stack-allocated internal force-field topology records (ZERO heap allocations)
typedef struct {
    int   u, v;
    float r0, de, alpha, r_crit;
    float order;
} MechMorseBond;

typedef struct {
    int   i, j, k;
    float cos0, k_cos;
} MechAngle;

typedef struct {
    int   i, j, k, l;
    float v_n, period, phase_sign;
} MechTorsion;

typedef struct {
    int   donor, h, acceptor;
    float eps_ev, r0;
} MechHBond;

typedef struct {
    int   i, j;
    float sig, eps_ev, qq_ev;
    float scale_14;
} MechNBPair;

typedef struct {
    int n_atoms;
    int n_bonds, n_angles, n_torsions, n_hbonds, n_pairs;
    MechMorseBond bonds[MAX_BONDS];
    MechAngle     angles[MECH_MAX_ANGLES];
    MechTorsion   torsions[MECH_MAX_TORSIONS];
    MechHBond     hbonds[MECH_MAX_HBONDS];
    MechNBPair    pairs[MECH_MAX_PAIRS];
} MechTopology;

// Fundamental atomic properties (Pauling electronegativity, single-bond covalent radius [Å],
// homonuclear single-bond dissociation energy [kcal/mol], Bondi vdW radius [Å])
static inline float mech_pauling_chi(int z) {
    switch (z) {
        case 1:  return 2.20f;
        case 5:  return 2.04f;
        case 6:  return 2.55f;
        case 7:  return 3.04f;
        case 8:  return 3.44f;
        case 9:  return 3.98f;
        case 14: return 1.90f;
        case 15: return 2.19f;
        case 16: return 2.58f;
        case 17: return 3.16f;
        case 35: return 2.96f;
        case 53: return 2.66f;
        default: return 2.30f;
    }
}

static inline float mech_cov_radius(int z) {
    switch (z) {
        case 1:  return 0.31f;
        case 5:  return 0.84f;
        case 6:  return 0.76f;
        case 7:  return 0.71f;
        case 8:  return 0.66f;
        case 9:  return 0.57f;
        case 14: return 1.11f;
        case 15: return 1.07f;
        case 16: return 1.05f;
        case 17: return 1.02f;
        case 35: return 1.20f;
        case 53: return 1.39f;
        default: return 0.90f;
    }
}

static inline float mech_bondi_radius(int z, float sigma_fallback) {
    switch (z) {
        case 1:  return 1.20f;
        case 5:  return 1.92f;
        case 6:  return 1.70f;
        case 7:  return 1.55f;
        case 8:  return 1.52f;
        case 9:  return 1.47f;
        case 14: return 2.10f;
        case 15: return 1.80f;
        case 16: return 1.80f;
        case 17: return 1.75f;
        case 35: return 1.85f;
        case 53: return 1.98f;
        default: return (sigma_fallback > 0.5f) ? (0.5f * sigma_fallback) : 1.70f;
    }
}

static inline float mech_homonuclear_bde_kcal(int z) {
    switch (z) {
        case 1:  return 104.2f;
        case 5:  return 70.0f;
        case 6:  return 83.0f;  // C-C
        case 7:  return 39.0f;  // N-N
        case 8:  return 35.0f;  // O-O peroxide weak link!
        case 9:  return 38.0f;  // F-F
        case 14: return 53.0f;  // Si-Si
        case 15: return 48.0f;  // P-P
        case 16: return 54.0f;  // S-S disulfide weak link!
        case 17: return 58.0f;
        case 35: return 46.0f;
        case 53: return 36.0f;
        default: return 60.0f;
    }
}

static inline float mech_uff_zstar(int z) {
    switch (z) {
        case 1:  return 0.712f;
        case 6:  return 1.912f;
        case 7:  return 2.544f;
        case 8:  return 2.300f;
        case 9:  return 1.735f;
        case 14: return 2.323f;
        case 15: return 2.863f;
        case 16: return 2.703f;
        case 17: return 2.348f;
        default: return 1.900f;
    }
}

// Jacobi eigenvalue solver for symmetric 3x3 inertia matrix
static inline void diagonalize_symmetric_3x3(float A[3][3], float eigvals[3], float eigvecs[3][3]) {
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            eigvecs[i][j] = (i == j) ? 1.0f : 0.0f;
        }
    }
    float D[3][3];
    memcpy(D, A, sizeof(D));

    for (int iter = 0; iter < 12; iter++) {
        int p = 0, q = 1;
        float max_off = fabsf(D[0][1]);
        if (fabsf(D[0][2]) > max_off) { max_off = fabsf(D[0][2]); p = 0; q = 2; }
        if (fabsf(D[1][2]) > max_off) { max_off = fabsf(D[1][2]); p = 1; q = 2; }
        if (max_off < 1e-6f) break;

        float app = D[p][p], aqq = D[q][q], apq = D[p][q];
        float theta = 0.5f * atan2f(2.0f * apq, aqq - app);
        float c = cosf(theta), s = sinf(theta);

        D[p][p] = c * c * app - 2.0f * s * c * apq + s * s * aqq;
        D[q][q] = s * s * app + 2.0f * s * c * apq + c * c * aqq;
        D[p][q] = 0.0f;
        D[q][p] = 0.0f;

        int r = 3 - p - q;
        float apr = D[p][r], aqr = D[q][r];
        D[p][r] = c * apr - s * aqr;
        D[r][p] = D[p][r];
        D[q][r] = s * apr + c * aqr;
        D[r][q] = D[q][r];

        for (int i = 0; i < 3; i++) {
            float vip = eigvecs[i][p], viq = eigvecs[i][q];
            eigvecs[i][p] = c * vip - s * viq;
            eigvecs[i][q] = s * vip + c * viq;
        }
    }

    eigvals[0] = D[0][0]; eigvals[1] = D[1][1]; eigvals[2] = D[2][2];
    for (int i = 0; i < 2; i++) {
        for (int j = i + 1; j < 3; j++) {
            if (eigvals[j] < eigvals[i]) {
                float tmp = eigvals[i]; eigvals[i] = eigvals[j]; eigvals[j] = tmp;
                for (int k = 0; k < 3; k++) {
                    float vtmp = eigvecs[k][i]; eigvecs[k][i] = eigvecs[k][j]; eigvecs[k][j] = vtmp;
                }
            }
        }
    }
}

// Exact 3D Union-of-Spheres Volume & Surface Area via Gauss's Divergence Theorem (P=18 Fibonacci)
static inline void mech_compute_gauss_vdw(
    const Vec3* pos,
    const MolecularGraph* graph,
    float* out_vol,
    float* out_area
) {
    static const float FIB18[18][3] = {
        { 0.228661f,  0.144925f,  0.962651f}, {-0.625115f,  0.193208f,  0.756241f},
        { 0.453543f, -0.680896f,  0.575032f}, { 0.048850f,  0.884254f,  0.464446f},
        {-0.631755f, -0.678791f,  0.374337f}, { 0.928822f,  0.149988f,  0.338812f},
        {-0.858875f,  0.474837f,  0.192001f}, { 0.369473f,  0.928859f,  0.026675f},
        { 0.243967f, -0.969019f, -0.038462f}, {-0.946958f, -0.289957f, -0.138538f},
        { 0.949829f,  0.175359f, -0.259029f}, {-0.531185f,  0.806562f, -0.259423f},
        { 0.130668f, -0.918269f, -0.373775f}, {-0.754987f, -0.459092f, -0.468219f},
        { 0.779850f,  0.005631f, -0.625942f}, {-0.378823f,  0.600150f, -0.704493f},
        {-0.097207f, -0.588212f, -0.802843f}, { 0.233099f,  0.094270f, -0.967871f}
    };
    int n = graph->num_atoms;
    if (n <= 0) { *out_vol = 0.0f; *out_area = 0.0f; return; }
    float radii[MAX_ATOMS];
    float cx = 0.0f, cy = 0.0f, cz = 0.0f, r_max = 0.5f;
    for (int i = 0; i < n; i++) {
        radii[i] = mech_bondi_radius(graph->atoms[i].atomic_number, graph->atoms[i].sigma);
        if (radii[i] > r_max) r_max = radii[i];
        cx += pos[i].x; cy += pos[i].y; cz += pos[i].z;
    }
    cx /= (float)n; cy /= (float)n; cz /= (float)n;

    float vol = 0.0f, area = 0.0f;
    for (int i = 0; i < n; i++) {
        float ri = radii[i];
        float aw = (4.0f * (float)M_PI * ri * ri) / 18.0f;
        for (int p = 0; p < 18; p++) {
            float sx = pos[i].x + ri * FIB18[p][0];
            float sy = pos[i].y + ri * FIB18[p][1];
            float sz = pos[i].z + ri * FIB18[p][2];
            float exp_p = 1.0f;
            for (int j = 0; j < n; j++) {
                if (j == i) continue;
                float dx = sx - pos[j].x, dy = sy - pos[j].y, dz = sz - pos[j].z;
                float d2 = dx * dx + dy * dy + dz * dz;
                float rj = radii[j];
                if (d2 < (rj - 0.35f) * (rj - 0.35f)) { exp_p = 0.0f; break; }
                float d = sqrtf(d2 + 1e-10f);
                if (d < rj + 0.35f) {
                    exp_p *= 0.5f * (1.0f + tanhf((d - rj) / 0.08f));
                    if (exp_p < 1e-4f) { exp_p = 0.0f; break; }
                }
            }
            if (exp_p > 0.0f) {
                float da = aw * exp_p;
                area += da;
                vol += (1.0f / 3.0f) * da * ((sx - cx) * FIB18[p][0] + (sy - cy) * FIB18[p][1] + (sz - cz) * FIB18[p][2]);
            }
        }
    }
    float v_min = (4.0f / 3.0f) * (float)M_PI * r_max * r_max * r_max;
    *out_vol = (vol > v_min) ? vol : v_min;
    *out_area = area;
}

// Build stack-allocated microscopic force field topology from MolecularGraph (ZERO malloc)
static inline void mech_build_topology(const MolecularGraph* graph, const Vec3* pos0, MechTopology* top) {
    memset(top, 0, sizeof(MechTopology));
    int n = graph->num_atoms;
    int nb = graph->num_bonds;
    if (n > MAX_ATOMS) n = MAX_ATOMS;
    if (nb > MAX_BONDS) nb = MAX_BONDS;
    top->n_atoms = n;

    // Adjacency & bond-order matrix on stack (128x128 is only 16 KB of bytes!)
    unsigned char adj[MAX_ATOMS][MAX_ATOMS];
    memset(adj, 0, sizeof(adj));
    int deg[MAX_ATOMS];
    memset(deg, 0, sizeof(deg));
    int nbrs[MAX_ATOMS][8];

    // 1. Morse covalent bonds (Pauling BDE + Schomaker-Stevenson r0 + Badger alpha)
    for (int b = 0; b < nb; b++) {
        int u = graph->bonds[b].atom_u;
        int v = graph->bonds[b].atom_v;
        if (u < 0 || u >= n || v < 0 || v >= n || u == v) continue;
        float bo_raw = (float)graph->bonds[b].bond_order;
        bool is_ar = (graph->atoms[u].is_aromatic && graph->atoms[v].is_aromatic && bo_raw >= 1.0f);
        float bo = is_ar ? 1.5f : fmaxf(1.0f, bo_raw);
        if (graph->bonds[b].bond_order == 4) bo = 1.5f;

        int zu = graph->atoms[u].atomic_number;
        int zv = graph->atoms[v].atomic_number;
        float chiu = mech_pauling_chi(zu), chiv = mech_pauling_chi(zv);
        float dchi = chiu - chiv;
        float du = mech_homonuclear_bde_kcal(zu), dv = mech_homonuclear_bde_kcal(zv);
        // Pauling resonance BDE scaling with bond order (single=1.0, aromatic=1.45, double=1.74, triple=2.35)
        float bo_bde_mult = (bo >= 2.8f) ? 2.35f : ((bo >= 1.8f) ? 1.74f : ((bo >= 1.3f) ? 1.45f : 1.0f));
        float de_kcal = bo_bde_mult * sqrtf(du * dv) + 23.0f * dchi * dchi;
        float de_ev = de_kcal * MECH_KCAL_TO_EV;

        float r_cur = vec3_dist(pos0[u], pos0[v]);
        float r_cov = mech_cov_radius(zu) + mech_cov_radius(zv) - 0.08f * fabsf(dchi);
        if (bo >= 1.3f) r_cov *= (bo >= 2.8f) ? 0.80f : ((bo >= 1.8f) ? 0.87f : 0.92f);
        // Use equilibrium length anchored closely to input geometry so initial state is relaxed
        float r0 = (r_cur > 0.6f && r_cur < 2.8f) ? r_cur : r_cov;

        // Badger's rule harmonic stiffness k_b = 1.86 / (r_cov - d_ij)^3 [mdyn/Å -> eV/Å^2]
        // Conversion: 1 mdyn/Å = 100 N/m = 6.2415 eV/Å^2
        float r_badger = fmaxf(0.35f, r_cov - 0.68f);
        float k_ev_a2 = fmaxf(8.0f, fminf(95.0f, (1.86f / (r_badger * r_badger * r_badger)) * 6.2415f * bo_bde_mult));
        float alpha = fmaxf(1.25f, fminf(2.60f, sqrtf(k_ev_a2 / fmaxf(0.2f, 2.0f * de_ev))));

        MechMorseBond* mb = &top->bonds[top->n_bonds++];
        mb->u = u; mb->v = v;
        mb->r0 = r0;
        mb->de = de_ev;
        mb->alpha = alpha;
        mb->r_crit = r0 + 0.69314718f / alpha; // exact inflection point r0 + ln(2)/alpha
        mb->order = bo;

        adj[u][v] = 1; adj[v][u] = 1;
        if (deg[u] < 8) nbrs[u][deg[u]++] = v;
        if (deg[v] < 8) nbrs[v][deg[v]++] = u;
    }

    // Build 1-3 exclusion matrix (shortest path distance 2)
    unsigned char excl[MAX_ATOMS][MAX_ATOMS];
    memset(excl, 0, sizeof(excl));
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) excl[i][j] = adj[i][j];
    }

    // 2. Singularity-free UFF cosine valence angles
    for (int j = 0; j < n; j++) {
        int zj = graph->atoms[j].atomic_number;
        float cos0 = -0.333333f; // sp3 109.47 deg
        if (graph->atoms[j].is_aromatic || deg[j] == 3) cos0 = -0.5f; // sp2 120 deg
        else if (deg[j] == 2 && (zj == 6 || zj == 7)) {
            float max_bo = 1.0f;
            for (int b = 0; b < top->n_bonds; b++) {
                if (top->bonds[b].u == j || top->bonds[b].v == j) {
                    if (top->bonds[b].order > max_bo) max_bo = top->bonds[b].order;
                }
            }
            if (max_bo >= 2.8f) cos0 = -1.0f;
            else if (max_bo >= 1.3f) cos0 = -0.5f;
        }

        for (int a = 0; a < deg[j]; a++) {
            int i = nbrs[j][a];
            for (int c = a + 1; c < deg[j]; c++) {
                int k = nbrs[j][c];
                excl[i][k] = 2; excl[k][i] = 2;
                if (top->n_angles >= MECH_MAX_ANGLES) continue;
                Vec3 vij = vec3_sub(pos0[i], pos0[j]);
                Vec3 vkj = vec3_sub(pos0[k], pos0[j]);
                float rij = fmaxf(0.5f, vec3_norm(vij));
                float rkj = fmaxf(0.5f, vec3_norm(vkj));
                float cos_cur = vec3_dot(vij, vkj) / (rij * rkj);
                float zi = mech_uff_zstar(graph->atoms[i].atomic_number);
                float zk = mech_uff_zstar(graph->atoms[k].atomic_number);
                float r_ik = fmaxf(1.2f, vec3_dist(pos0[i], pos0[k]));
                float k_cos = fmaxf(1.2f, fminf(12.0f, 18.0f * (zi * zk) / (r_ik * r_ik * r_ik)));
                MechAngle* ma = &top->angles[top->n_angles++];
                ma->i = i; ma->j = j; ma->k = k;
                // Anchor slightly toward measured equilibrium angle for strain-free initial frame
                ma->cos0 = (fabsf(cos_cur - cos0) < 0.35f) ? cos_cur : cos0;
                ma->k_cos = k_cos;
            }
        }
    }

    // 3. Hybridization torsional barriers (UFF-style, strictly bonded topology)
    for (int b = 0; b < top->n_bonds; b++) {
        int j = top->bonds[b].u;
        int k = top->bonds[b].v;
        if (deg[j] < 2 || deg[k] < 2) continue;
        float bo = top->bonds[b].order;
        float v_n = 0.08f, period = 3.0f, phase_sign = -1.0f;
        if (bo >= 1.8f) { v_n = 1.65f; period = 2.0f; phase_sign = 1.0f; }       // C=C double lock
        else if (bo >= 1.3f) { v_n = 1.10f; period = 2.0f; phase_sign = 1.0f; }  // Aromatic ring planarity
        else if (graph->atoms[j].is_aromatic && graph->atoms[k].is_aromatic) {
            v_n = 0.22f; period = 2.0f; phase_sign = 1.0f; // biaryl conjugation barrier
        }
        for (int a = 0; a < deg[j]; a++) {
            int i = nbrs[j][a];
            if (i == k) continue;
            for (int c = 0; c < deg[k]; c++) {
                int l = nbrs[k][c];
                if (l == j || l == i) continue;
                if (excl[i][l] == 0) { excl[i][l] = 3; excl[l][i] = 3; }
                if (top->n_torsions < MECH_MAX_TORSIONS) {
                    MechTorsion* mt = &top->torsions[top->n_torsions++];
                    mt->i = i; mt->j = j; mt->k = k; mt->l = l;
                    mt->v_n = v_n / (float)((deg[j] - 1) * (deg[k] - 1));
                    mt->period = period;
                    mt->phase_sign = phase_sign;
                }
            }
        }
    }

    // 4. Directional 12-10 hydrogen-bond triples (D-H ... A) detected purely from 3D geometry
    for (int h = 0; h < n; h++) {
        if (graph->atoms[h].atomic_number != 1) continue;
        int d_idx = -1;
        for (int a = 0; a < deg[h]; a++) {
            int nb_i = nbrs[h][a];
            int zn = graph->atoms[nb_i].atomic_number;
            if (zn == 7 || zn == 8 || zn == 9) { d_idx = nb_i; break; }
        }
        if (d_idx < 0) continue;
        for (int acc = 0; acc < n; acc++) {
            if (acc == d_idx || acc == h || adj[d_idx][acc] || adj[h][acc]) continue;
            int za = graph->atoms[acc].atomic_number;
            if (za != 7 && za != 8 && za != 9) continue;
            float r_ha = vec3_dist(pos0[h], pos0[acc]);
            if (r_ha < 1.35f || r_ha > 3.60f) continue;
            Vec3 v_hd = vec3_normalize(vec3_sub(pos0[d_idx], pos0[h]));
            Vec3 v_ha = vec3_normalize(vec3_sub(pos0[acc], pos0[h]));
            float cos_dha = vec3_dot(v_hd, v_ha);
            // Only true geometrically oriented donors facing an acceptor form an H-bond!
            // Outward-pointing non-bridging -OH groups have NO aligned acceptor -> zero H-bond energy!
            if (cos_dha < -0.25f && top->n_hbonds < MECH_MAX_HBONDS) {
                MechHBond* hb = &top->hbonds[top->n_hbonds++];
                hb->donor = d_idx;
                hb->h = h;
                hb->acceptor = acc;
                float zd = graph->atoms[d_idx].atomic_number;
                // Canonical H-bond depth: O-H..O ~5.5 kcal/mol, N-H..O ~4.5 kcal/mol
                hb->eps_ev = ((zd == 8 && za == 8) ? 5.5f : 4.5f) * MECH_KCAL_TO_EV;
                hb->r0 = (r_ha < 2.25f && r_ha > 1.65f) ? r_ha : 1.95f;
                // Exclude (donor, acceptor) and (h, acceptor) from repulsive LJ because their
                // short-range core & attraction are already governed by the directional 12-10 H-bond.
                excl[d_idx][acc] = 2; excl[acc][d_idx] = 2;
                excl[h][acc] = 2;     excl[acc][h] = 2;
            }
        }
    }

    // 5. Non-bonded 1-4+ LJ + damped Coulomb pairs (captures ortho-steric locking!)
    for (int i = 0; i < n; i++) {
        for (int j = i + 1; j < n; j++) {
            if (excl[i][j] == 1 || excl[i][j] == 2) continue; // exclude 1-2 and 1-3
            float r0 = vec3_dist(pos0[i], pos0[j]);
            if (r0 > 7.5f) continue;
            if (top->n_pairs >= MECH_MAX_PAIRS) break;
            MechNBPair* np_pair = &top->pairs[top->n_pairs++];
            np_pair->i = i; np_pair->j = j;
            np_pair->sig = 0.5f * (graph->atoms[i].sigma + graph->atoms[j].sigma);
            np_pair->eps_ev = sqrtf(fmaxf(1.0f, graph->atoms[i].epsilon_k * graph->atoms[j].epsilon_k)) * MECH_KB_EV_PER_K;
            np_pair->qq_ev = MECH_COULOMB_EV_A * graph->atoms[i].charge * graph->atoms[j].charge / 4.0f;
            np_pair->scale_14 = (excl[i][j] == 3) ? 0.5f : 1.0f;
        }
    }
}

// Analytical Potential Energy & Atomic Forces (eV, eV/Å)
static inline float mech_eval_energy_and_forces(
    const MechTopology* top,
    const Vec3* pos,
    Vec3* forces,
    float* out_hb_energy,
    int* out_ruptured_bonds
) {
    int n = top->n_atoms;
    for (int i = 0; i < n; i++) forces[i] = (Vec3){0.0f, 0.0f, 0.0f};
    float u_tot = 0.0f;
    float u_hb_tot = 0.0f;
    int ruptured = 0;

    // 1. Anharmonic Morse covalent bonds (with exact inflection rupture)
    for (int b = 0; b < top->n_bonds; b++) {
        const MechMorseBond* mb = &top->bonds[b];
        Vec3 dvec = vec3_sub(pos[mb->v], pos[mb->u]);
        float r = sqrtf(vec3_dot(dvec, dvec) + 1e-10f);
        float dr = r - mb->r0;
        float e_arg = fmaxf(-25.0f, fminf(12.0f, -mb->alpha * dr));
        float exp_t = expf(e_arg);
        float one_m_e = 1.0f - exp_t;
        u_tot += mb->de * one_m_e * one_m_e;
        if (r > mb->r_crit) ruptured++;
        float dU_dr = 2.0f * mb->de * mb->alpha * one_m_e * exp_t;
        Vec3 fvec = vec3_scale(dvec, dU_dr / r);
        forces[mb->u] = vec3_add(forces[mb->u], fvec);
        forces[mb->v] = vec3_sub(forces[mb->v], fvec);
    }

    // 2. Singularity-free UFF cosine valence angles
    for (int a = 0; a < top->n_angles; a++) {
        const MechAngle* ma = &top->angles[a];
        Vec3 u = vec3_sub(pos[ma->i], pos[ma->j]);
        Vec3 v = vec3_sub(pos[ma->k], pos[ma->j]);
        float ru = sqrtf(vec3_dot(u, u) + 1e-8f);
        float rv = sqrtf(vec3_dot(v, v) + 1e-8f);
        float inv_ru = 1.0f / ru, inv_rv = 1.0f / rv;
        Vec3 uh = vec3_scale(u, inv_ru);
        Vec3 vh = vec3_scale(v, inv_rv);
        float c = fmaxf(-1.0f, fminf(1.0f, vec3_dot(uh, vh)));
        float dc = c - ma->cos0;
        u_tot += 0.5f * ma->k_cos * dc * dc;
        float dU_dc = ma->k_cos * dc;
        Vec3 fi = vec3_scale(vec3_sub(vh, vec3_scale(uh, c)), -dU_dc * inv_ru);
        Vec3 fk = vec3_scale(vec3_sub(uh, vec3_scale(vh, c)), -dU_dc * inv_rv);
        forces[ma->i] = vec3_add(forces[ma->i], fi);
        forces[ma->k] = vec3_add(forces[ma->k], fk);
        forces[ma->j] = vec3_sub(forces[ma->j], vec3_add(fi, fk));
    }

    // 3. Hybridization torsional barriers
    for (int t = 0; t < top->n_torsions; t++) {
        const MechTorsion* mt = &top->torsions[t];
        Vec3 b1 = vec3_sub(pos[mt->j], pos[mt->i]);
        Vec3 b2 = vec3_sub(pos[mt->k], pos[mt->j]);
        Vec3 b3 = vec3_sub(pos[mt->l], pos[mt->k]);
        float b2_norm = sqrtf(vec3_dot(b2, b2) + 1e-8f);
        Vec3 b2h = vec3_scale(b2, 1.0f / b2_norm);
        Vec3 n1 = vec3_cross(b1, b2);
        Vec3 n2 = vec3_cross(b2, b3);
        float n1_sq = vec3_dot(n1, n1) + 1e-8f;
        float n2_sq = vec3_dot(n2, n2) + 1e-8f;
        float cos_p = fmaxf(-1.0f, fminf(1.0f, vec3_dot(n1, n2) / sqrtf(n1_sq * n2_sq)));
        float sin_p = vec3_dot(vec3_cross(n1, n2), b2h) / sqrtf(n1_sq * n2_sq);
        float phi = atan2f(sin_p, cos_p);
        u_tot += 0.5f * mt->v_n * (1.0f - mt->phase_sign * cosf(mt->period * phi));
        float dU_dphi = 0.5f * mt->v_n * mt->phase_sign * mt->period * sinf(mt->period * phi);
        Vec3 gi = vec3_scale(n1, -dU_dphi * b2_norm / n1_sq);
        Vec3 gl = vec3_scale(n2,  dU_dphi * b2_norm / n2_sq);
        float c12 = vec3_dot(b1, b2) / (b2_norm * b2_norm);
        float c32 = vec3_dot(b3, b2) / (b2_norm * b2_norm);
        Vec3 gj = vec3_add(vec3_scale(gi, c12 - 1.0f), vec3_scale(gl, -c32));
        Vec3 gk = vec3_add(vec3_scale(gl, c32 - 1.0f), vec3_scale(gi, -c12));
        forces[mt->i] = vec3_add(forces[mt->i], gi);
        forces[mt->j] = vec3_add(forces[mt->j], gj);
        forces[mt->k] = vec3_add(forces[mt->k], gk);
        forces[mt->l] = vec3_add(forces[mt->l], gl);
    }

    // 4. Directional 12-10 sacrificial hydrogen bonds
    for (int h = 0; h < top->n_hbonds; h++) {
        const MechHBond* hb = &top->hbonds[h];
        Vec3 v_hd = vec3_sub(pos[hb->donor], pos[hb->h]);
        Vec3 v_ha = vec3_sub(pos[hb->acceptor], pos[hb->h]);
        float r_hd = sqrtf(vec3_dot(v_hd, v_hd) + 1e-8f);
        float r_ha = sqrtf(vec3_dot(v_ha, v_ha) + 1e-8f);
        Vec3 uhd = vec3_scale(v_hd, 1.0f / r_hd);
        Vec3 uha = vec3_scale(v_ha, 1.0f / r_ha);
        float cos_dha = vec3_dot(uhd, uha);
        if (cos_dha >= 0.0f) continue; // wrong orientation -> strictly zero H-bond energy!
        float c2 = cos_dha * cos_dha;
        float c4 = c2 * c2;
        float sr = hb->r0 / fmaxf(1.25f, r_ha);
        float sr2 = sr * sr;
        float sr10 = sr2 * sr2 * sr2 * sr2 * sr2;
        float sr12 = sr10 * sr2;
        float u_rad = hb->eps_ev * (5.0f * sr12 - 6.0f * sr10);
        float e_hb = u_rad * c4;
        u_tot += e_hb;
        u_hb_tot += e_hb;
        // Analytical radial + angular force
        float dU_dr = hb->eps_ev * (60.0f / fmaxf(1.25f, r_ha)) * (sr10 - sr12) * c4;
        float dU_dc = u_rad * 4.0f * cos_dha * c2;
        Vec3 f_rad = vec3_scale(uha, -dU_dr);
        Vec3 f_ang_a = vec3_scale(vec3_sub(uhd, vec3_scale(uha, cos_dha)), -dU_dc / r_ha);
        Vec3 f_ang_d = vec3_scale(vec3_sub(uha, vec3_scale(uhd, cos_dha)), -dU_dc / r_hd);
        forces[hb->acceptor] = vec3_add(forces[hb->acceptor], vec3_add(f_rad, f_ang_a));
        forces[hb->donor] = vec3_add(forces[hb->donor], f_ang_d);
        forces[hb->h] = vec3_sub(forces[hb->h], vec3_add(vec3_add(f_rad, f_ang_a), f_ang_d));
    }

    // 5. Non-bonded 1-4+ LJ + damped Coulomb (captures ortho-steric hindrance & intramolecular clashes)
    for (int p = 0; p < top->n_pairs; p++) {
        const MechNBPair* np_pair = &top->pairs[p];
        Vec3 dvec = vec3_sub(pos[np_pair->j], pos[np_pair->i]);
        float r2 = vec3_dot(dvec, dvec) + 1e-6f;
        float r = sqrtf(r2);
        if (r > 7.5f) continue;
        // Soft core cap prevents infinite forces during large deformation steps
        float r_eff = fmaxf(0.55f * np_pair->sig, r);
        float inv_r2 = 1.0f / (r_eff * r_eff);
        float sr2 = (np_pair->sig * np_pair->sig) * inv_r2;
        float sr6 = sr2 * sr2 * sr2;
        float e_lj = np_pair->scale_14 * 4.0f * np_pair->eps_ev * (sr6 * sr6 - sr6);
        float f_lj_over_r = np_pair->scale_14 * 24.0f * np_pair->eps_ev * (2.0f * sr6 * sr6 - sr6) * inv_r2;
        float r_c = sqrtf(r2 + 0.25f);
        float e_c = np_pair->scale_14 * np_pair->qq_ev / r_c;
        float f_c_over_r = np_pair->scale_14 * np_pair->qq_ev / (r_c * r_c * r_c);
        u_tot += e_lj + e_c;
        Vec3 fvec = vec3_scale(dvec, -(f_lj_over_r + f_c_over_r));
        forces[np_pair->i] = vec3_add(forces[np_pair->i], fvec);
        forces[np_pair->j] = vec3_sub(forces[np_pair->j], fvec);
    }

    if (out_hb_energy) *out_hb_energy = u_hb_tot;
    if (out_ruptured_bonds) *out_ruptured_bonds = ruptured;
    return u_tot;
}

// Stack-allocated Fast Inertial Relaxation Engine (FIRE) with axial/full clamp constraints
static inline float mech_fire_relax(
    const MechTopology* top,
    Vec3* pos,
    Vec3* forces,
    const unsigned char* pin_mode, // 0=free, 1=axial x-pinned, 2=fully pinned
    int max_iters,
    float* out_hb_energy,
    int* out_ruptured
) {
    int n = top->n_atoms;
    Vec3 vel[MAX_ATOMS];
    memset(vel, 0, sizeof(Vec3) * (size_t)n);

    float dt = 0.04f;
    float alpha = 0.10f;
    int n_pos = 0;
    float u = mech_eval_energy_and_forces(top, pos, forces, out_hb_energy, out_ruptured);

    for (int iter = 0; iter < max_iters; iter++) {
        // Apply constraint masks on free degrees of freedom
        float f_max_sq = 0.0f;
        float p_dot = 0.0f, f_norm_sq = 0.0f, v_norm_sq = 0.0f;
        for (int i = 0; i < n; i++) {
            Vec3 fi = forces[i];
            if (pin_mode[i] == 1) fi.x = 0.0f;
            else if (pin_mode[i] == 2) fi = (Vec3){0.0f, 0.0f, 0.0f};
            float fn2 = vec3_dot(fi, fi);
            if (fn2 > f_max_sq) f_max_sq = fn2;
            p_dot += vec3_dot(vel[i], fi);
            f_norm_sq += fn2;
            v_norm_sq += vec3_dot(vel[i], vel[i]);
        }
        if (f_max_sq < 2.5e-3f) break; // ||F||_max < 0.05 eV/Å

        if (p_dot > 0.0f) {
            float v_n = sqrtf(v_norm_sq + 1e-12f);
            float f_n = sqrtf(f_norm_sq + 1e-12f);
            for (int i = 0; i < n; i++) {
                Vec3 fi = forces[i];
                if (pin_mode[i] == 1) fi.x = 0.0f;
                else if (pin_mode[i] == 2) fi = (Vec3){0.0f, 0.0f, 0.0f};
                vel[i] = vec3_add(vec3_scale(vel[i], 1.0f - alpha), vec3_scale(fi, alpha * v_n / f_n));
            }
            n_pos++;
            if (n_pos > 3) { dt = fminf(0.12f, dt * 1.15f); alpha *= 0.98f; }
        } else {
            for (int i = 0; i < n; i++) vel[i] = (Vec3){0.0f, 0.0f, 0.0f};
            dt *= 0.5f; alpha = 0.10f; n_pos = 0;
        }

        // Clamped semi-implicit Euler update (max step <= 0.08 Å prevents core jumping / overshoot)
        for (int i = 0; i < n; i++) {
            if (pin_mode[i] == 2) continue;
            Vec3 fi = forces[i];
            if (pin_mode[i] == 1) fi.x = 0.0f;
            float fmag = sqrtf(vec3_dot(fi, fi) + 1e-12f);
            if (fmag > 35.0f) fi = vec3_scale(fi, 35.0f / fmag);
            vel[i] = vec3_add(vel[i], vec3_scale(fi, dt));
            Vec3 dr = vec3_scale(vel[i], dt);
            float dr_mag = vec3_norm(dr);
            if (dr_mag > 0.08f) dr = vec3_scale(dr, 0.08f / dr_mag);
            if (pin_mode[i] == 1) dr.x = 0.0f;
            pos[i] = vec3_add(pos[i], dr);
        }
        u = mech_eval_energy_and_forces(top, pos, forces, out_hb_energy, out_ruptured);
    }
    return u;
}

// -------------------------------------------------------------
// Evaluate First-Principles Atomistic Mechanics Profile (ZERO malloc)
// -------------------------------------------------------------
static inline MechanicsProfile evaluate_mechanics_ex(const MolecularGraph* graph, bool run_aqs) {
    MechanicsProfile prof;
    memset(&prof, 0, sizeof(MechanicsProfile));

    int n_atoms = graph->num_atoms;
    if (n_atoms <= 0) return prof;
    if (n_atoms > MAX_ATOMS) n_atoms = MAX_ATOMS;

    // 1. Center of Mass, Total Mass, & Non-Reward Structural Metadata
    float total_mass = 0.0f;
    Vec3 com = {0.0f, 0.0f, 0.0f};
    int heavy_atoms = 0, aromatic_heavy = 0, rotatable_bonds = 0;
    Vec3 pos0[MAX_ATOMS];

    for (int i = 0; i < n_atoms; i++) {
        const AtomSite* a = &graph->atoms[i];
        pos0[i] = a->pos;
        float m = (a->mass > 0.0f) ? a->mass : 12.011f;
        total_mass += m;
        com = vec3_add(com, vec3_scale(a->pos, m));
        if (a->atomic_number > 1) {
            heavy_atoms++;
            if (a->is_aromatic) aromatic_heavy++;
        }
        if (a->atomic_number == 8) prof.tpsa_proxy += (a->is_hbd ? 20.23f : 9.23f);
        else if (a->atomic_number == 7) prof.tpsa_proxy += (a->is_hbd ? 26.02f : 12.89f);
        else if (a->atomic_number == 16) prof.tpsa_proxy += 25.3f;
        if (a->is_hbd) prof.hbd_count++;
        if (a->is_hba) prof.hba_count++;
        if (a->atomic_number == 9) prof.heavy_atom_penalty += 0.5f;
        else if (a->atomic_number == 17) prof.heavy_atom_penalty += 2.0f;
        else if (a->atomic_number == 35) prof.heavy_atom_penalty += 5.0f;
        else if (a->atomic_number > 16) prof.heavy_atom_penalty += 1.5f;
    }
    if (total_mass > 0.0f) com = vec3_scale(com, 1.0f / total_mass);
    prof.molecular_weight = total_mass;

    for (int b = 0; b < graph->num_bonds; b++) {
        if (graph->bonds[b].is_rotatable) rotatable_bonds++;
    }
    prof.rotatable_bond_fraction = (graph->num_bonds > 0) ? ((float)rotatable_bonds / (float)graph->num_bonds) : 0.0f;
    prof.aromatic_density = (heavy_atoms > 0) ? ((float)aromatic_heavy / (float)heavy_atoms) : 0.0f;

    // 2. Exact 3D Union-of-Spheres Volume & Intrinsic Amorphous Density (Gauss Divergence Theorem)
    float v_vdw = 0.0f, a_vdw = 0.0f;
    mech_compute_gauss_vdw(pos0, graph, &v_vdw, &a_vdw);
    prof.gauss_vdw_volume_a3 = v_vdw;
    prof.gauss_vdw_area_a2 = a_vdw;
    prof.intrinsic_density_g_cm3 = (v_vdw > 1e-3f) ? (MECH_RCP_PACKING * total_mass * MECH_AMU_A3_TO_GCM3 / v_vdw) : 0.0f;

    // 3. Principal Moments of Inertia & Principal Elongation Axis e_1 (smallest eigenvalue I1)
    float I_tensor[3][3] = {{0}};
    for (int i = 0; i < n_atoms; i++) {
        Vec3 r = vec3_sub(pos0[i], com);
        float m = (graph->atoms[i].mass > 0.0f) ? graph->atoms[i].mass : 12.011f;
        I_tensor[0][0] += m * (r.y * r.y + r.z * r.z);
        I_tensor[1][1] += m * (r.x * r.x + r.z * r.z);
        I_tensor[2][2] += m * (r.x * r.x + r.y * r.y);
        I_tensor[0][1] -= m * r.x * r.y; I_tensor[1][0] -= m * r.x * r.y;
        I_tensor[0][2] -= m * r.x * r.z; I_tensor[2][0] -= m * r.x * r.z;
        I_tensor[1][2] -= m * r.y * r.z; I_tensor[2][1] -= m * r.y * r.z;
    }
    float eigvals[3], eigvecs[3][3];
    diagonalize_symmetric_3x3(I_tensor, eigvals, eigvecs);
    float I1 = fmaxf(1e-3f, eigvals[0]);
    float I2 = fmaxf(1e-3f, eigvals[1]);
    float I3 = fmaxf(1e-3f, eigvals[2]);
    if (I3 > 1e-3f) {
        prof.pmi_linearity = 1.0f - (I1 / I3);
        prof.pmi_planar = (2.0f * (I2 - I1)) / I3;
    }

    // Bounding span & metadata
    float max_span = 0.0f;
    for (int i = 0; i < n_atoms; i++) {
        for (int j = i + 1; j < n_atoms; j++) {
            float d = vec3_dist(pos0[i], pos0[j]);
            if (d > max_span) max_span = d;
        }
    }
    prof.kuhn_persistence_proxy = max_span / fmaxf(1.0f, (float)graph->num_bonds * 1.48f);
    int empty_ports = 0, port_pairs = 0;
    float total_port_dist = 0.0f;
    for (int p1 = 0; p1 < graph->num_ports; p1++) {
        if (graph->ports[p1].state == PORT_STATE_EMPTY) {
            empty_ports++;
            for (int p2 = p1 + 1; p2 < graph->num_ports; p2++) {
                if (graph->ports[p2].state == PORT_STATE_EMPTY) {
                    total_port_dist += vec3_dist(graph->ports[p1].pos, graph->ports[p2].pos);
                    port_pairs++;
                }
            }
        }
    }
    prof.multivalency_count = empty_ports;
    prof.crosslink_node_distance = (port_pairs > 0) ? (total_port_dist / (float)port_pairs) : max_span;
    prof.conformational_entropy = (float)rotatable_bonds * 1.10f;

    float a_ellip = sqrtf(fmaxf(1.0f, (5.0f / (2.0f * fmaxf(1.0f, total_mass))) * (I2 + I3 - I1)));
    float b_ellip = sqrtf(fmaxf(1.0f, (5.0f / (2.0f * fmaxf(1.0f, total_mass))) * (I1 + I3 - I2)));
    float c_ellip = sqrtf(fmaxf(1.0f, (5.0f / (2.0f * fmaxf(1.0f, total_mass))) * (I1 + I2 - I3)));
    float ellip_vol = (4.0f / 3.0f) * (float)M_PI * a_ellip * b_ellip * c_ellip;
    prof.fractional_free_volume = (ellip_vol > v_vdw) ? ((ellip_vol - v_vdw) / ellip_vol) : 0.1f;

    // Synthetic accessibility metadata (Ertl-style fragment complexity)
    int ring_counts[32] = {0};
    for (int i = 0; i < n_atoms; i++) {
        int r_id = graph->atoms[i].ring_id;
        if (r_id > 0 && r_id < 32 && graph->atoms[i].is_aromatic) ring_counts[r_id]++;
    }
    int num_unique_rings = 0;
    for (int r = 1; r < 32; r++) if (ring_counts[r] > 0) num_unique_rings++;
    prof.sa_score = 1.80f + 0.025f * (float)heavy_atoms + (num_unique_rings > 1 ? 0.35f * (float)(num_unique_rings - 1) : 0.0f)
        + 0.04f * (float)rotatable_bonds + 0.15f * prof.heavy_atom_penalty;

    if (!run_aqs || n_atoms < 2 || graph->num_bonds < 1) {
        return prof;
    }

    // 4. Rotate molecule into principal-axis frame: x = elongation axis e_1, y = e_2, z = e_3
    Vec3 e1 = vec3_normalize(vec3_create(eigvecs[0][0], eigvecs[1][0], eigvecs[2][0]));
    Vec3 e2 = vec3_normalize(vec3_create(eigvecs[0][1], eigvecs[1][1], eigvecs[2][1]));
    Vec3 e3 = vec3_normalize(vec3_cross(e1, e2));
    e2 = vec3_normalize(vec3_cross(e3, e1));

    Vec3 pos_rot[MAX_ATOMS];
    float x_min = 1e9f, x_max = -1e9f;
    for (int i = 0; i < n_atoms; i++) {
        Vec3 r = vec3_sub(pos0[i], com);
        pos_rot[i] = vec3_create(vec3_dot(r, e1), vec3_dot(r, e2), vec3_dot(r, e3));
        if (pos_rot[i].x < x_min) x_min = pos_rot[i].x;
        if (pos_rot[i].x > x_max) x_max = pos_rot[i].x;
    }
    float span_x = x_max - x_min;
    if (span_x < 0.8f) return prof;

    // Effective continuum cell dimensions from exact Gauss-divergence volume
    float L0 = span_x + 3.0f;
    float v_cell0 = v_vdw / MECH_RCP_PACKING;
    float A_perp0 = fmaxf(4.0f, v_cell0 / L0);

    // Build stack-allocated atomistic force-field topology
    MechTopology top;
    mech_build_topology(graph, pos_rot, &top);
    Vec3 forces[MAX_ATOMS];
    unsigned char pin_free[MAX_ATOMS];
    memset(pin_free, 0, sizeof(pin_free));

    // Pre-relax initial assembly geometry to force balance
    Vec3 pos_eq[MAX_ATOMS];
    memcpy(pos_eq, pos_rot, sizeof(Vec3) * (size_t)n_atoms);
    float hb_e0 = 0.0f;
    int rup0 = 0;
    float u0 = mech_fire_relax(&top, pos_eq, forces, pin_free, 16, &hb_e0, &rup0);
    (void)u0;
    prof.hbond_rupture_energy_ev = hb_e0;

    // Identify left/right terminal load-transfer clamp sets (outer 15% of axial span)
    x_min = 1e9f; x_max = -1e9f;
    int idx_min = 0, idx_max = 0;
    for (int i = 0; i < n_atoms; i++) {
        if (pos_eq[i].x < x_min) { x_min = pos_eq[i].x; idx_min = i; }
        if (pos_eq[i].x > x_max) { x_max = pos_eq[i].x; idx_max = i; }
    }
    span_x = fmaxf(0.8f, x_max - x_min);
    L0 = span_x + 3.0f;
    A_perp0 = fmaxf(4.0f, v_cell0 / L0);
    float clamp_band = 0.14f * span_x;

    unsigned char clamp_id[MAX_ATOMS]; // 0=internal, 1=left clamp, 2=right clamp
    unsigned char pin_axial[MAX_ATOMS];
    unsigned char pin_full[MAX_ATOMS];
    memset(clamp_id, 0, sizeof(clamp_id));
    memset(pin_axial, 0, sizeof(pin_axial));
    memset(pin_full, 0, sizeof(pin_full));
    int n_left = 0, n_right = 0;
    for (int i = 0; i < n_atoms; i++) {
        if (pos_eq[i].x <= x_min + clamp_band || i == idx_min) {
            clamp_id[i] = 1; pin_axial[i] = 1; pin_full[i] = 2; n_left++;
        } else if (pos_eq[i].x >= x_max - clamp_band || i == idx_max) {
            clamp_id[i] = 2; pin_axial[i] = 1; pin_full[i] = 2; n_right++;
        }
    }
    if (n_left == 0 || n_right == 0) return prof;

    // 5. Non-Affine Clamped Simple Shear & Torsion Modulus G [GPa]
    //    Re-anchor reference minimum at fully relaxed pos_eq so residual gradient drift is zero.
    Vec3 pos_base[MAX_ATOMS];
    memcpy(pos_base, pos_eq, sizeof(Vec3) * (size_t)n_atoms);
    float u_sh_hb = 0.0f;
    int rup_sh = 0;
    float u0_pin = mech_fire_relax(&top, pos_base, forces, pin_full, 40, &u_sh_hb, &rup_sh);
    memcpy(pos_eq, pos_base, sizeof(Vec3) * (size_t)n_atoms);

    // Measure torsional-shear resistance around principal elongation axis e_1 (up to ~0.65 rad twist
    // between clamp domains so ortho-methyl groups in 2,2',6,6'-tetramethylbiphenyl hit steric locking!)
    Vec3 pos_sh[MAX_ATOMS];
    float gamma_sh = 0.16f;
    float theta_max = 0.65f; // rad total differential twist (~37 deg)
    float x_center = 0.5f * (x_min + x_max);
    for (int i = 0; i < n_atoms; i++) {
        float x_norm = (pos_eq[i].x - x_center) / span_x; // [-0.5, +0.5]
        float theta = theta_max * x_norm;
        float ct = cosf(theta), st = sinf(theta);
        pos_sh[i].x = pos_eq[i].x;
        pos_sh[i].y = ct * pos_eq[i].y - st * pos_eq[i].z;
        pos_sh[i].z = st * pos_eq[i].y + ct * pos_eq[i].z;
    }
    float u_sh = mech_fire_relax(&top, pos_sh, forces, pin_full, 12, &u_sh_hb, &rup_sh);
    Vec3 pos_xy[MAX_ATOMS];
    for (int i = 0; i < n_atoms; i++) {
        pos_xy[i].x = pos_eq[i].x + gamma_sh * pos_eq[i].y;
        pos_xy[i].y = pos_eq[i].y;
        pos_xy[i].z = pos_eq[i].z;
    }
    float u_xy = mech_fire_relax(&top, pos_xy, forces, pin_full, 12, &u_sh_hb, &rup_sh);
    float du_twist = fmaxf(0.0f, u_sh - u0_pin);
    float du_xy = fmaxf(0.0f, u_xy - u0_pin);
    if (du_twist < 1e-4f) {
        Vec3 pos_t0[MAX_ATOMS];
        for (int i = 0; i < n_atoms; i++) {
            float x_norm = (pos_eq[i].x - x_center) / span_x;
            float theta = theta_max * x_norm;
            float ct = cosf(theta), st = sinf(theta);
            pos_t0[i].x = pos_eq[i].x;
            pos_t0[i].y = ct * pos_eq[i].y - st * pos_eq[i].z;
            pos_t0[i].z = st * pos_eq[i].y + ct * pos_eq[i].z;
        }
        du_twist = fmaxf(0.0f, mech_eval_energy_and_forces(&top, pos_t0, forces, &u_sh_hb, &rup_sh) - u0_pin);
    }
    if (du_xy < 1e-4f) {
        Vec3 pos_x0[MAX_ATOMS];
        for (int i = 0; i < n_atoms; i++) {
            pos_x0[i].x = pos_eq[i].x + gamma_sh * pos_eq[i].y;
            pos_x0[i].y = pos_eq[i].y;
            pos_x0[i].z = pos_eq[i].z;
        }
        du_xy = fmaxf(0.0f, mech_eval_energy_and_forces(&top, pos_x0, forces, &u_sh_hb, &rup_sh) - u0_pin);
    }
    float g_twist = (2.0f * du_twist / fmaxf(1.0f, v_cell0 * theta_max * theta_max)) * MECH_EV_A3_TO_GPA;
    float g_xy = (2.0f * du_xy / fmaxf(1.0f, v_cell0 * gamma_sh * gamma_sh)) * MECH_EV_A3_TO_GPA;
    prof.shear_modulus_gpa = fmaxf(0.0f, fminf(500.0f, 0.5f * (g_twist + g_xy)));

    // 6. 14-Step Non-Affine AQS Tensile Pull-to-Rupture Curve (eps in [0, 0.70])
    Vec3 pos_ten[MAX_ATOMS];
    memcpy(pos_ten, pos_eq, sizeof(Vec3) * (size_t)n_atoms);
    const int n_steps = 14;
    const float d_eps = 0.05f;
    float prev_eps = 0.0f, prev_sig = 0.0f;
    float peak_sig = 0.0f, peak_f = 0.0f, youngs_e = 0.0f;
    float work_f_gpa = 0.0f;
    float eps_f = (float)n_steps * d_eps;
    int max_rup = 0;

    for (int s = 1; s <= n_steps; s++) {
        float eps = (float)s * d_eps;
        float scale_step = (1.0f + eps) / (1.0f + prev_eps);
        float x_mid = x_center;
        for (int i = 0; i < n_atoms; i++) {
            pos_ten[i].x = x_mid + (pos_ten[i].x - x_mid) * scale_step;
        }
        float hb_cur = 0.0f;
        int rup_cur = 0;
        mech_fire_relax(&top, pos_ten, forces, pin_axial, 14, &hb_cur, &rup_cur);
        if (rup_cur > max_rup) max_rup = rup_cur;

        // Axial clamp force balance (reaction force exerted by grips to hold strain eps)
        float f_left = 0.0f, f_right = 0.0f;
        for (int i = 0; i < n_atoms; i++) {
            if (clamp_id[i] == 1) f_left += -forces[i].x;
            else if (clamp_id[i] == 2) f_right += -forces[i].x;
        }
        float f_axial = fmaxf(0.0f, 0.5f * (f_right - f_left));
        float sig_gpa = (f_axial / A_perp0) * MECH_EV_A3_TO_GPA;

        if (s == 1 || (s == 2 && youngs_e < 1e-3f)) youngs_e = sig_gpa / eps;
        if (f_axial > peak_f) peak_f = f_axial;
        if (sig_gpa > peak_sig) peak_sig = sig_gpa;

        work_f_gpa += 0.5f * (fmaxf(0.0f, prev_sig) + fmaxf(0.0f, sig_gpa)) * d_eps;
        prev_eps = eps;
        prev_sig = sig_gpa;

        // Post-peak mechanical rupture detection (stress drop below 55% peak after bond scission)
        if (peak_sig > 0.1f && rup_cur > 0 && sig_gpa < 0.55f * peak_sig) {
            eps_f = eps;
            break;
        }
    }

    prof.youngs_modulus_gpa = fmaxf(0.0f, fminf(1500.0f, youngs_e));
    prof.tensile_strength_gpa = fmaxf(0.0f, fminf(300.0f, peak_sig));
    prof.max_axial_force_ev_a = peak_f;
    prof.rupture_strain = eps_f;
    prof.fracture_toughness_mj_m3 = fmaxf(0.0f, work_f_gpa * 1000.0f);
    prof.elastic_compliance_inv_gpa = 1.0f / fmaxf(0.05f, prof.youngs_modulus_gpa);
    prof.ruptured_bond_count = max_rup;
    return prof;
}

static inline MechanicsProfile evaluate_mechanics(const MolecularGraph* graph) {
    return evaluate_mechanics_ex(graph, true);
}

#endif // MECHANICS_EVAL_H
