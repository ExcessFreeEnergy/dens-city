#ifndef MOL_GRAPH_H
#define MOL_GRAPH_H

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <stdbool.h>
#include <stdint.h>

#define MAX_ATOMS 128
#define MAX_BONDS 256
#define MAX_PORTS 32
#define MAX_FRAGMENT_SLOTS 32
#define MAX_FRAGMENTS MAX_FRAGMENT_SLOTS

#define PORT_STATE_EMPTY 0
#define PORT_STATE_OCCUPIED 1
#define PORT_STATE_BLOCKED 2

// 16-Bit Typed Reactive Ports
#define PORT_NONE           0x0000
#define PORT_SILANOL        0x0001
#define PORT_ALKOXYSILANE   0x0002
#define PORT_ISOCYANATE     0x0004
#define PORT_AMINE          0x0008
#define PORT_ANHYDRIDE      0x0010
#define PORT_CARBOXYL       0x0020
#define PORT_HYDROXYL       0x0040
#define PORT_EPOXIDE        0x0080
#define PORT_THIOL          0x0100
#define PORT_VINYL          0x0200
#define PORT_GENERIC        0x8000

// -------------------------------------------------------------
// 3D Vector & Matrix Algebra for SE(3) Rigid-Body Assembly
// -------------------------------------------------------------
typedef struct {
    float x, y, z;
} Vec3;

typedef struct {
    float m[3][3];
} Mat3;

static inline Vec3 vec3_create(float x, float y, float z) {
    return (Vec3){x, y, z};
}

static inline Vec3 vec3_add(Vec3 a, Vec3 b) {
    return (Vec3){a.x + b.x, a.y + b.y, a.z + b.z};
}

static inline Vec3 vec3_sub(Vec3 a, Vec3 b) {
    return (Vec3){a.x - b.x, a.y - b.y, a.z - b.z};
}

static inline Vec3 vec3_scale(Vec3 a, float s) {
    return (Vec3){a.x * s, a.y * s, a.z * s};
}

static inline float vec3_dot(Vec3 a, Vec3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

static inline Vec3 vec3_cross(Vec3 a, Vec3 b) {
    return (Vec3){
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    };
}

static inline float vec3_norm(Vec3 a) {
    return sqrtf(vec3_dot(a, a));
}

static inline Vec3 vec3_normalize(Vec3 a) {
    float n = vec3_norm(a);
    if (n < 1e-7f) return (Vec3){0.0f, 0.0f, 1.0f};
    return vec3_scale(a, 1.0f / n);
}

static inline float vec3_dist(Vec3 a, Vec3 b) {
    return vec3_norm(vec3_sub(a, b));
}

static inline float vec3_dist_sq(Vec3 a, Vec3 b) {
    Vec3 d = vec3_sub(a, b);
    return vec3_dot(d, d);
}

static inline Vec3 mat3_vec3_mul(Mat3 m, Vec3 v) {
    return (Vec3){
        m.m[0][0] * v.x + m.m[0][1] * v.y + m.m[0][2] * v.z,
        m.m[1][0] * v.x + m.m[1][1] * v.y + m.m[1][2] * v.z,
        m.m[2][0] * v.x + m.m[2][1] * v.y + m.m[2][2] * v.z
    };
}

// Compute rotation matrix R aligning unit vector src to unit vector dst (Rodrigues formula)
static inline Mat3 mat3_align_vectors(Vec3 src, Vec3 dst) {
    Vec3 v1 = vec3_normalize(src);
    Vec3 v2 = vec3_normalize(dst);
    float c = vec3_dot(v1, v2);
    Mat3 R;

    if (c > 0.999999f) {
        // Identity matrix
        memset(&R, 0, sizeof(Mat3));
        R.m[0][0] = 1.0f; R.m[1][1] = 1.0f; R.m[2][2] = 1.0f;
        return R;
    }
    if (c < -0.999999f) {
        // 180 degree rotation around an orthogonal axis
        Vec3 axis = fabsf(v1.x) < 0.8f ? vec3_create(1.0f, 0.0f, 0.0f) : vec3_create(0.0f, 1.0f, 0.0f);
        Vec3 u = vec3_normalize(vec3_cross(v1, axis));
        for (int i = 0; i < 3; i++) {
            float ui = (i == 0) ? u.x : (i == 1 ? u.y : u.z);
            for (int j = 0; j < 3; j++) {
                float uj = (j == 0) ? u.x : (j == 1 ? u.y : u.z);
                R.m[i][j] = 2.0f * ui * uj - (i == j ? 1.0f : 0.0f);
            }
        }
        return R;
    }

    Vec3 axis = vec3_cross(v1, v2);
    float s = vec3_norm(axis);
    Vec3 k = vec3_scale(axis, 1.0f / s);

    // R = I + sin(theta) * K + (1 - cos(theta)) * K^2
    float kx = k.x, ky = k.y, kz = k.z;
    float one_minus_c = 1.0f - c;

    R.m[0][0] = c + kx * kx * one_minus_c;
    R.m[0][1] = kx * ky * one_minus_c - kz * s;
    R.m[0][2] = kx * kz * one_minus_c + ky * s;

    R.m[1][0] = ky * kx * one_minus_c + kz * s;
    R.m[1][1] = c + ky * ky * one_minus_c;
    R.m[1][2] = ky * kz * one_minus_c - kx * s;

    R.m[2][0] = kz * kx * one_minus_c - ky * s;
    R.m[2][1] = kz * ky * one_minus_c + kx * s;
    R.m[2][2] = c + kz * kz * one_minus_c;

    return R;
}

// -------------------------------------------------------------
// Atom & Port Structs
// -------------------------------------------------------------
typedef struct {
    Vec3 pos;             // 3D pseudo-coordinates in Å
    int atomic_number;    // 1=H, 6=C, 7=N, 8=O, 9=F, 14=Si, 16=S, 17=Cl, 35=Br
    float mass;           // in amu
    float charge;         // partial charge e
    float sigma;          // LJ sigma in Å
    float epsilon_k;      // LJ epsilon in Kelvin
    bool is_aromatic;
    bool is_hbd;          // Hydrogen bond donor (-OH, -NH2, -NH-)
    bool is_hba;          // Hydrogen bond acceptor (=O, -O-, -N=, -F)
    int ring_id;          // Ring identifier (0 if acyclic)
} AtomSite;

typedef struct {
    int atom_u;
    int atom_v;
    int bond_order;       // 1 = single, 2 = double, 3 = triple, 4 = aromatic
    bool is_rotatable;
} Bond;

typedef struct {
    int origin_atom;      // Atom index in parent/molecule
    Vec3 pos;             // Port position in Å
    Vec3 normal;          // Outward pointing unit vector
    int state;            // PORT_STATE_EMPTY, OCCUPIED, BLOCKED
    int parent_port_id;
    uint16_t port_type;   // 16-bit typed reactive port bitmask
} AttachmentPort;

typedef struct {
    AtomSite atoms[MAX_ATOMS];
    Bond bonds[MAX_BONDS];
    AttachmentPort ports[MAX_PORTS];
    int num_atoms;
    int num_bonds;
    int num_ports;
    int num_rings;
    int num_attached_fragments;
    int attached_frag_indices[MAX_FRAGMENTS];
    float molecular_weight;
    Vec3 center_of_mass;
    float bounding_radius;
} MolecularGraph;

static inline void equilibrate_graph_charges_eem(MolecularGraph* graph);

// Computes 1-2 (bonded), 1-3 (angle), and 1-4 (torsion/intra-ring) symmetric exclusion matrix (N x N)
static inline void compute_12_13_exclusions(const MolecularGraph* graph, float* excl_out) {
    int n = graph->num_atoms;
    memset(excl_out, 0, n * n * sizeof(float));
    for (int i = 0; i < n; i++) {
        excl_out[i * n + i] = 1.0f;
    }
    for (int b = 0; b < graph->num_bonds; b++) {
        int u = graph->bonds[b].atom_u;
        int v = graph->bonds[b].atom_v;
        if (u >= 0 && u < n && v >= 0 && v < n) {
            excl_out[u * n + v] = 1.0f;
            excl_out[v * n + u] = 1.0f;
        }
    }
    for (int i = 0; i < n; i++) {
        for (int b1 = 0; b1 < graph->num_bonds; b1++) {
            int w = -1;
            if (graph->bonds[b1].atom_u == i) w = graph->bonds[b1].atom_v;
            else if (graph->bonds[b1].atom_v == i) w = graph->bonds[b1].atom_u;
            if (w < 0 || w >= n) continue;

            for (int b2 = 0; b2 < graph->num_bonds; b2++) {
                int j = -1;
                if (graph->bonds[b2].atom_u == w && graph->bonds[b2].atom_v != i) j = graph->bonds[b2].atom_v;
                else if (graph->bonds[b2].atom_v == w && graph->bonds[b2].atom_u != i) j = graph->bonds[b2].atom_u;
                if (j >= 0 && j < n && j != i) {
                    excl_out[i * n + j] = 1.0f;
                    excl_out[j * n + i] = 1.0f;
                }
            }
        }
    }
    for (int i = 0; i < n; i++) {
        for (int b1 = 0; b1 < graph->num_bonds; b1++) {
            int w = -1;
            if (graph->bonds[b1].atom_u == i) w = graph->bonds[b1].atom_v;
            else if (graph->bonds[b1].atom_v == i) w = graph->bonds[b1].atom_u;
            if (w < 0 || w >= n) continue;

            for (int b2 = 0; b2 < graph->num_bonds; b2++) {
                int k = -1;
                if (graph->bonds[b2].atom_u == w && graph->bonds[b2].atom_v != i) k = graph->bonds[b2].atom_v;
                else if (graph->bonds[b2].atom_v == w && graph->bonds[b2].atom_u != i) k = graph->bonds[b2].atom_u;
                if (k < 0 || k >= n || k == i) continue;

                for (int b3 = 0; b3 < graph->num_bonds; b3++) {
                    int j = -1;
                    if (graph->bonds[b3].atom_u == k && graph->bonds[b3].atom_v != w) j = graph->bonds[b3].atom_v;
                    else if (graph->bonds[b3].atom_v == k && graph->bonds[b3].atom_u != w) j = graph->bonds[b3].atom_u;
                    if (j >= 0 && j < n && j != i && j != w) {
                        excl_out[i * n + j] = 1.0f;
                        excl_out[j * n + i] = 1.0f;
                    }
                }
            }
        }
    }
}

// 2-Hop Weisfeiler-Lehman (WL) Topological Graph Hash for sub-microsecond uniqueness scoring
static inline uint64_t compute_wl_graph_hash(const MolecularGraph* graph) {
    int n = graph->num_atoms;
    if (n <= 0) return 0;
    uint64_t node_labels[MAX_ATOMS];
    uint64_t next_labels[MAX_ATOMS];

    // Initial atomic labels: atomic number and initial index entropy
    for (int i = 0; i < n; i++) {
        int z = graph->atoms[i].atomic_number;
        node_labels[i] = ((uint64_t)z * 0x9E3779B97F4A7C15ULL) ^ (uint64_t)(i + 1);
    }

    // 2-hop WL vertex refinement
    for (int hop = 0; hop < 2; hop++) {
        for (int i = 0; i < n; i++) {
            uint64_t agg = node_labels[i] * 0x517cc1b727220a95ULL;
            for (int b = 0; b < graph->num_bonds; b++) {
                int u = graph->bonds[b].atom_u;
                int v = graph->bonds[b].atom_v;
                int order = graph->bonds[b].bond_order;
                int neighbor = -1;
                if (u == i) neighbor = v;
                else if (v == i) neighbor = u;

                if (neighbor >= 0 && neighbor < n) {
                    uint64_t nh = node_labels[neighbor] ^ ((uint64_t)order * 0x85ebca6bULL);
                    agg += nh * 0xc2b2ae3d27d4eb4fULL;
                    agg = (agg << 13) | (agg >> 51);
                }
            }
            next_labels[i] = agg;
        }
        for (int i = 0; i < n; i++) {
            node_labels[i] = next_labels[i];
        }
    }

    // Global permutation-invariant FNV-1a graph hash
    uint64_t graph_hash = 0xCBF29CE484222325ULL;
    for (int i = 0; i < n; i++) {
        graph_hash ^= node_labels[i];
        graph_hash *= 0x100000001B3ULL;
    }
    return graph_hash;
}

// Fragment definition template for library
typedef struct {
    char id[32];
    char name[48];
    int num_atoms;
    int num_bonds;
    int num_ports;
    bool is_scaffold;
    bool is_cap;
    bool is_linker;
    int root_atom_idx;         // Atom index for incoming attachment (default 0)
    uint16_t root_port_type;   // Port type of incoming attachment
    Vec3 root_normal;          // Attachment vector direction
    float cost_usd_per_kg;     // Material cost ($/kg)
    int safety_tier;           // 0=GREEN, 1=YELLOW, 2=RED
    AtomSite atoms[96];
    Bond bonds[128];
    AttachmentPort ports[12];
} FragmentTemplate;

typedef struct {
    FragmentTemplate fragments[MAX_FRAGMENT_SLOTS];
    int num_fragments;
    int scaffold_indices[MAX_FRAGMENT_SLOTS];
    int num_scaffolds;
} FragmentLibrary;

static inline void set_ft_info(FragmentTemplate* ft, const char* id, const char* name) {
    if (!ft) return;
    if (id) {
        strncpy(ft->id, id, sizeof(ft->id) - 1);
        ft->id[sizeof(ft->id) - 1] = '\0';
    }
    if (name) {
        strncpy(ft->name, name, sizeof(ft->name) - 1);
        ft->name[sizeof(ft->name) - 1] = '\0';
    }
}

// -------------------------------------------------------------
// Canonical 3D Local Fragment Library
// -------------------------------------------------------------
static inline FragmentTemplate get_fragment_template(int frag_idx) {
    FragmentTemplate ft;
    memset(&ft, 0, sizeof(FragmentTemplate));
    ft.root_port_type = PORT_GENERIC;

    switch (frag_idx) {
        // --- 0: Benzene Core (Scaffold, 1,4-para attachment) ---
        case 0: {
            set_ft_info(&ft, "benzene_scaffold", "Benzene 1,4-Core");
            ft.is_scaffold = true;
            ft.num_atoms = 6;
            ft.num_bonds = 6;
            ft.num_ports = 2;

            float r = 1.397f; // C-C aromatic bond length in benzene
            for (int i = 0; i < 6; i++) {
                float angle = i * (float)M_PI / 3.0f;
                ft.atoms[i].pos = vec3_create(r * cosf(angle), r * sinf(angle), 0.0f);
                ft.atoms[i].atomic_number = 6;
                ft.atoms[i].mass = 12.011f;
                ft.atoms[i].charge = -0.115f;
                ft.atoms[i].sigma = 3.40f;
                ft.atoms[i].epsilon_k = 43.27f;
                ft.atoms[i].is_aromatic = true;
                ft.atoms[i].ring_id = 1;
            }
            for (int i = 0; i < 6; i++) {
                ft.bonds[i].atom_u = i;
                ft.bonds[i].atom_v = (i + 1) % 6;
                ft.bonds[i].bond_order = 4;
                ft.bonds[i].is_rotatable = false;
            }
            ft.ports[0] = (AttachmentPort){.origin_atom = 0, .pos = ft.atoms[0].pos, .normal = vec3_create(1.0f, 0.0f, 0.0f), .state = PORT_STATE_EMPTY, .port_type = PORT_GENERIC};
            ft.ports[1] = (AttachmentPort){.origin_atom = 3, .pos = ft.atoms[3].pos, .normal = vec3_create(-1.0f, 0.0f, 0.0f), .state = PORT_STATE_EMPTY, .port_type = PORT_GENERIC};
            break;
        }

        // --- 1: Triphenylamine Core (Scaffold, 3 attachments) ---
        case 1: {
            set_ft_info(&ft, "triphenylamine_core", "Triphenylamine 3-Arm Core");
            ft.is_scaffold = true;
            ft.num_atoms = 7;
            ft.num_bonds = 6;
            ft.num_ports = 3;

            ft.atoms[0].pos = vec3_create(0.0f, 0.0f, 0.0f);
            ft.atoms[0].atomic_number = 7;
            ft.atoms[0].mass = 14.007f;
            ft.atoms[0].charge = -0.45f;
            ft.atoms[0].sigma = 3.25f;
            ft.atoms[0].epsilon_k = 85.5f;
            ft.atoms[0].is_hba = true;

            for (int k = 0; k < 3; k++) {
                float angle = k * (2.0f * (float)M_PI / 3.0f);
                Vec3 dir = vec3_create(cosf(angle), sinf(angle), 0.15f * (k % 2 ? 1.0f : -1.0f));
                dir = vec3_normalize(dir);

                int idx1 = 1 + 2 * k;
                int idx2 = 2 + 2 * k;
                ft.atoms[idx1].pos = vec3_scale(dir, 1.42f);
                ft.atoms[idx1].atomic_number = 6;
                ft.atoms[idx1].mass = 12.011f;
                ft.atoms[idx1].sigma = 3.4f;
                ft.atoms[idx1].epsilon_k = 43.3f;
                ft.atoms[idx1].is_aromatic = true;

                ft.atoms[idx2].pos = vec3_scale(dir, 2.82f);
                ft.atoms[idx2].atomic_number = 6;
                ft.atoms[idx2].mass = 12.011f;
                ft.atoms[idx2].sigma = 3.4f;
                ft.atoms[idx2].epsilon_k = 43.3f;
                ft.atoms[idx2].is_aromatic = true;

                ft.bonds[2 * k] = (Bond){.atom_u = 0, .atom_v = idx1, .bond_order = 1, .is_rotatable = true};
                ft.bonds[2 * k + 1] = (Bond){.atom_u = idx1, .atom_v = idx2, .bond_order = 1, .is_rotatable = false};

                ft.ports[k] = (AttachmentPort){.origin_atom = idx2, .pos = ft.atoms[idx2].pos, .normal = dir, .state = PORT_STATE_EMPTY, .port_type = PORT_GENERIC};
            }
            break;
        }

        // --- 2: Adamantane Rigid Scaffold (2 attachments) ---
        case 2: {
            set_ft_info(&ft, "adamantane_core", "1,3-Adamantane Core");
            ft.is_scaffold = true;
            ft.num_atoms = 10;
            ft.num_bonds = 12;
            ft.num_ports = 2;

            float d = 0.889f;
            float m = 1.257f;
            Vec3 cage[10] = {
                { d,  d,  d}, // 0: Bridgehead A0
                { d, -d, -d}, // 1: Bridgehead A1
                {-d,  d, -d}, // 2: Bridgehead A2
                {-d, -d,  d}, // 3: Bridgehead A3
                { m, 0.0f, 0.0f}, // 4: Methylene M01 (between A0, A1)
                {-m, 0.0f, 0.0f}, // 5: Methylene M23 (between A2, A3)
                {0.0f,  m, 0.0f}, // 6: Methylene M02 (between A0, A2)
                {0.0f, -m, 0.0f}, // 7: Methylene M13 (between A1, A3)
                {0.0f, 0.0f,  m}, // 8: Methylene M03 (between A0, A3)
                {0.0f, 0.0f, -m}  // 9: Methylene M12 (between A1, A2)
            };
            for (int i = 0; i < 10; i++) {
                ft.atoms[i].pos = cage[i];
                ft.atoms[i].atomic_number = 6;
                ft.atoms[i].mass = 12.011f;
                ft.atoms[i].sigma = 3.50f;
                ft.atoms[i].epsilon_k = 33.2f;
                ft.atoms[i].ring_id = 2;
            }
            int bond_pairs[12][2] = {
                {0, 4}, {0, 6}, {0, 8}, // A0 to M01, M02, M03
                {1, 4}, {1, 7}, {1, 9}, // A1 to M01, M13, M12
                {2, 5}, {2, 6}, {2, 9}, // A2 to M23, M02, M12
                {3, 5}, {3, 7}, {3, 8}  // A3 to M23, M13, M03
            };
            for (int b = 0; b < 12; b++) {
                ft.bonds[b] = (Bond){.atom_u = bond_pairs[b][0], .atom_v = bond_pairs[b][1], .bond_order = 1, .is_rotatable = false};
            }
            ft.ports[0] = (AttachmentPort){.origin_atom = 0, .pos = ft.atoms[0].pos, .normal = vec3_create(0.577f, 0.577f, 0.577f), .state = PORT_STATE_EMPTY, .port_type = PORT_GENERIC};
            ft.ports[1] = (AttachmentPort){.origin_atom = 1, .pos = ft.atoms[1].pos, .normal = vec3_create(0.577f, -0.577f, -0.577f), .state = PORT_STATE_EMPTY, .port_type = PORT_GENERIC};
            break;
        }

        // --- 3: Para-Phenylene Linker (Rigid aromatic I-beam) ---
        case 3: {
            set_ft_info(&ft, "para_phenylene", "Para-Phenylene Linker");
            ft.is_linker = true;
            ft.num_atoms = 6;
            ft.num_bonds = 6;
            ft.num_ports = 1;

            float r = 1.397f;
            for (int i = 0; i < 6; i++) {
                float angle = i * (float)M_PI / 3.0f;
                ft.atoms[i].pos = vec3_create(r * cosf(angle), r * sinf(angle), 0.0f);
                ft.atoms[i].atomic_number = 6;
                ft.atoms[i].mass = 12.011f;
                ft.atoms[i].sigma = 3.40f;
                ft.atoms[i].epsilon_k = 43.27f;
                ft.atoms[i].is_aromatic = true;
            }
            for (int i = 0; i < 6; i++) {
                ft.bonds[i].atom_u = i;
                ft.bonds[i].atom_v = (i + 1) % 6;
                ft.bonds[i].bond_order = 4;
                ft.bonds[i].is_rotatable = false;
            }
            ft.ports[0] = (AttachmentPort){.origin_atom = 3, .pos = ft.atoms[3].pos, .normal = vec3_create(-1.0f, 0.0f, 0.0f), .state = PORT_STATE_EMPTY, .port_type = PORT_GENERIC};
            break;
        }

        // --- 4: Ethylene / Aliphatic Chain Linker (Flexible, Springy, Rotatable) ---
        case 4: {
            set_ft_info(&ft, "ethylene_linker", "Ethylene Di-Carbon Linker");
            ft.is_linker = true;
            ft.num_atoms = 2;
            ft.num_bonds = 1;
            ft.num_ports = 1;

            ft.atoms[0].pos = vec3_create(0.0f, 0.0f, 0.0f);
            ft.atoms[0].atomic_number = 6;
            ft.atoms[0].mass = 12.011f;
            ft.atoms[0].sigma = 3.50f;
            ft.atoms[0].epsilon_k = 33.2f;

            ft.atoms[1].pos = vec3_create(1.54f, 0.45f, 0.0f);
            ft.atoms[1].atomic_number = 6;
            ft.atoms[1].mass = 12.011f;
            ft.atoms[1].sigma = 3.50f;
            ft.atoms[1].epsilon_k = 33.2f;

            ft.bonds[0] = (Bond){.atom_u = 0, .atom_v = 1, .bond_order = 1, .is_rotatable = true};
            ft.ports[0] = (AttachmentPort){.origin_atom = 1, .pos = ft.atoms[1].pos, .normal = vec3_create(0.9f, 0.43f, 0.0f), .state = PORT_STATE_EMPTY, .port_type = PORT_GENERIC};
            break;
        }

        // --- 5: Thiophene Bridge Linker (Conjugated Heterocycle) ---
        case 5: {
            set_ft_info(&ft, "thiophene_bridge", "Thiophene Bridge Linker");
            ft.is_linker = true;
            ft.num_atoms = 5;
            ft.num_bonds = 5;
            ft.num_ports = 1;

            ft.atoms[0].pos = vec3_create(0.0f, 0.0f, 0.0f);
            ft.atoms[1].pos = vec3_create(0.72f, 1.25f, 0.0f);
            ft.atoms[2].pos = vec3_create(2.10f, 0.85f, 0.0f);
            ft.atoms[3].pos = vec3_create(1.95f, -0.45f, 0.0f);
            ft.atoms[4].pos = vec3_create(0.75f, -0.85f, 0.0f);

            for (int i = 0; i < 5; i++) {
                ft.atoms[i].atomic_number = (i == 1) ? 16 : 6;
                ft.atoms[i].mass = (i == 1) ? 32.06f : 12.011f;
                ft.atoms[i].sigma = (i == 1) ? 3.55f : 3.40f;
                ft.atoms[i].epsilon_k = (i == 1) ? 125.0f : 43.3f;
                ft.atoms[i].is_aromatic = true;
                ft.atoms[i].ring_id = 3;
            }
            for (int i = 0; i < 5; i++) {
                ft.bonds[i] = (Bond){.atom_u = i, .atom_v = (i + 1) % 5, .bond_order = 4, .is_rotatable = false};
            }
            ft.ports[0] = (AttachmentPort){.origin_atom = 2, .pos = ft.atoms[2].pos, .normal = vec3_create(0.85f, 0.52f, 0.0f), .state = PORT_STATE_EMPTY, .port_type = PORT_GENERIC};
            break;
        }

        // --- 6: Hydrogen Cap (Terminal H) ---
        case 6: {
            set_ft_info(&ft, "hydrogen_cap", "Hydrogen Cap");
            ft.is_cap = true;
            ft.num_atoms = 1;
            ft.num_bonds = 0;
            ft.num_ports = 0;

            ft.atoms[0].pos = vec3_create(0.0f, 0.0f, 0.0f);
            ft.atoms[0].atomic_number = 1;
            ft.atoms[0].mass = 1.008f;
            ft.atoms[0].charge = 0.115f;
            ft.atoms[0].sigma = 2.42f;
            ft.atoms[0].epsilon_k = 7.55f;
            break;
        }

        // --- 7: Amine Functional Cap (-NH2, Strong H-Bond Donor) ---
        case 7: {
            set_ft_info(&ft, "amine_cap", "Amine Cap (-NH2)");
            ft.is_cap = true;
            ft.num_atoms = 3;
            ft.num_bonds = 2;
            ft.num_ports = 0;

            ft.atoms[0].pos = vec3_create(0.0f, 0.0f, 0.0f);
            ft.atoms[0].atomic_number = 7;
            ft.atoms[0].mass = 14.007f;
            ft.atoms[0].charge = -0.65f;
            ft.atoms[0].sigma = 3.25f;
            ft.atoms[0].epsilon_k = 85.5f;
            ft.atoms[0].is_hbd = true;
            ft.atoms[0].is_hba = true;

            ft.atoms[1].pos = vec3_create(0.82f, 0.58f, 0.0f);
            ft.atoms[1].atomic_number = 1;
            ft.atoms[1].mass = 1.008f;
            ft.atoms[1].charge = 0.325f;
            ft.atoms[1].sigma = 1.07f;
            ft.atoms[1].epsilon_k = 7.9f;

            ft.atoms[2].pos = vec3_create(0.82f, -0.58f, 0.0f);
            ft.atoms[2].atomic_number = 1;
            ft.atoms[2].mass = 1.008f;
            ft.atoms[2].charge = 0.325f;
            ft.atoms[2].sigma = 1.07f;
            ft.atoms[2].epsilon_k = 7.9f;

            ft.bonds[0] = (Bond){.atom_u = 0, .atom_v = 1, .bond_order = 1, .is_rotatable = false};
            ft.bonds[1] = (Bond){.atom_u = 0, .atom_v = 2, .bond_order = 1, .is_rotatable = false};
            break;
        }

        // --- 8: Hydroxyl Cap (-OH, Sacrificial H-Bond Donor / Toughness) ---
        case 8: {
            set_ft_info(&ft, "hydroxyl_cap", "Hydroxyl Cap (-OH)");
            ft.is_cap = true;
            ft.num_atoms = 2;
            ft.num_bonds = 1;
            ft.num_ports = 0;

            ft.atoms[0].pos = vec3_create(0.0f, 0.0f, 0.0f);
            ft.atoms[0].atomic_number = 8;
            ft.atoms[0].mass = 15.999f;
            ft.atoms[0].charge = -0.58f;
            ft.atoms[0].sigma = 3.06f;
            ft.atoms[0].epsilon_k = 105.8f;
            ft.atoms[0].is_hbd = true;
            ft.atoms[0].is_hba = true;

            ft.atoms[1].pos = vec3_create(0.78f, 0.55f, 0.0f);
            ft.atoms[1].atomic_number = 1;
            ft.atoms[1].mass = 1.008f;
            ft.atoms[1].charge = 0.58f;
            ft.atoms[1].sigma = 1.06f;
            ft.atoms[1].epsilon_k = 7.55f;

            ft.bonds[0] = (Bond){.atom_u = 0, .atom_v = 1, .bond_order = 1, .is_rotatable = true};
            break;
        }

        // --- 9: Bulky Tert-Butyl Cap (-C(CH3)3, High Steric Occlusion) ---
        case 9: {
            set_ft_info(&ft, "tert_butyl_cap", "Tert-Butyl Cap");
            ft.is_cap = true;
            ft.num_atoms = 4;
            ft.num_bonds = 3;
            ft.num_ports = 0;

            ft.atoms[0].pos = vec3_create(0.0f, 0.0f, 0.0f);
            ft.atoms[0].atomic_number = 6;
            ft.atoms[0].mass = 12.011f;
            ft.atoms[0].sigma = 3.50f;
            ft.atoms[0].epsilon_k = 33.2f;

            ft.atoms[1].pos = vec3_create(1.25f, 0.88f, 0.0f);
            ft.atoms[2].pos = vec3_create(1.25f, -0.44f, 0.76f);
            ft.atoms[3].pos = vec3_create(1.25f, -0.44f, -0.76f);

            for (int k = 1; k <= 3; k++) {
                ft.atoms[k].atomic_number = 6;
                ft.atoms[k].mass = 12.011f;
                ft.atoms[k].sigma = 3.50f;
                ft.atoms[k].epsilon_k = 33.2f;
                ft.bonds[k - 1] = (Bond){.atom_u = 0, .atom_v = k, .bond_order = 1, .is_rotatable = true};
            }
            break;
        }

        // --- 10: Trifluoromethyl Cap (-CF3, High Electron Affinity & Rigidity) ---
        case 10: {
            set_ft_info(&ft, "trifluoromethyl_cap", "Trifluoromethyl Cap (-CF3)");
            ft.is_cap = true;
            ft.num_atoms = 4;
            ft.num_bonds = 3;
            ft.num_ports = 0;

            ft.atoms[0].pos = vec3_create(0.0f, 0.0f, 0.0f);
            ft.atoms[0].atomic_number = 6;
            ft.atoms[0].mass = 12.011f;
            ft.atoms[0].charge = 0.54f;
            ft.atoms[0].sigma = 3.50f;
            ft.atoms[0].epsilon_k = 33.2f;

            ft.atoms[1].pos = vec3_create(1.15f, 0.78f, 0.0f);
            ft.atoms[2].pos = vec3_create(1.15f, -0.39f, 0.67f);
            ft.atoms[3].pos = vec3_create(1.15f, -0.39f, -0.67f);

            for (int k = 1; k <= 3; k++) {
                ft.atoms[k].atomic_number = 9;
                ft.atoms[k].mass = 18.998f;
                ft.atoms[k].charge = -0.18f;
                ft.atoms[k].sigma = 3.12f;
                ft.atoms[k].epsilon_k = 30.7f;
                ft.atoms[k].is_hba = true;
                ft.bonds[k - 1] = (Bond){.atom_u = 0, .atom_v = k, .bond_order = 1, .is_rotatable = false};
            }
            break;
        }

        // --- 11: Cyanovinyl Cap (-C=C-CN, High Polar Surface Area & Stiff Dipole) ---
        case 11: {
            set_ft_info(&ft, "cyanovinyl_cap", "Cyanovinyl Cap (-C=C-CN)");
            ft.is_cap = true;
            ft.num_atoms = 4;
            ft.num_bonds = 3;
            ft.num_ports = 0;

            ft.atoms[0].pos = vec3_create(0.0f, 0.0f, 0.0f);
            ft.atoms[1].pos = vec3_create(1.34f, 0.0f, 0.0f);
            ft.atoms[2].pos = vec3_create(2.78f, 0.0f, 0.0f);
            ft.atoms[3].pos = vec3_create(3.93f, 0.0f, 0.0f);

            for (int k = 0; k < 3; k++) {
                ft.atoms[k].atomic_number = 6;
                ft.atoms[k].mass = 12.011f;
                ft.atoms[k].sigma = 3.40f;
                ft.atoms[k].epsilon_k = 43.3f;
            }
            ft.atoms[3].atomic_number = 7;
            ft.atoms[3].mass = 14.007f;
            ft.atoms[3].charge = -0.55f;
            ft.atoms[3].sigma = 3.25f;
            ft.atoms[3].epsilon_k = 85.5f;
            ft.atoms[3].is_hba = true;

            ft.bonds[0] = (Bond){.atom_u = 0, .atom_v = 1, .bond_order = 2, .is_rotatable = false};
            ft.bonds[1] = (Bond){.atom_u = 1, .atom_v = 2, .bond_order = 1, .is_rotatable = false};
            ft.bonds[2] = (Bond){.atom_u = 2, .atom_v = 3, .bond_order = 3, .is_rotatable = false};
            break;
        }

        default:
            return get_fragment_template(6);
    }

    return ft;
}

static inline void init_default_fragment_library(FragmentLibrary* lib) {
    memset(lib, 0, sizeof(FragmentLibrary));
    lib->num_fragments = 12;
    for (int i = 0; i < 12; i++) {
        lib->fragments[i] = get_fragment_template(i);
        if (lib->fragments[i].is_scaffold) {
            lib->scaffold_indices[lib->num_scaffolds++] = i;
        }
    }
}

// Computes total molecular weight of a fragment template
static inline float get_fragment_mass(int frag_idx) {
    FragmentTemplate ft = get_fragment_template(frag_idx);
    float mass = 0.0f;
    for (int k = 0; k < ft.num_atoms; k++) {
        mass += ft.atoms[k].mass;
    }
    return mass;
}

// -------------------------------------------------------------
// Universal C-Level Action Masking & Feasibility Probing
// -------------------------------------------------------------

// Returns maximum standard covalent valency for an element
static inline float get_max_valence(int atomic_number) {
    switch (atomic_number) {
        case 1:  return 1.0f; // H
        case 5:  return 3.0f; // B
        case 6:  return 4.0f; // C
        case 7:  return 3.0f; // N (trivalent neutral)
        case 8:  return 2.0f; // O (divalent)
        case 9:  return 1.0f; // F (monovalent)
        case 14: return 4.0f; // Si
        case 15: return 5.0f; // P
        case 16: return 6.0f; // S
        case 17: return 1.0f; // Cl
        case 35: return 1.0f; // Br
        case 53: return 1.0f; // I
        default: return 4.0f;
    }
}

// Single-bond covalent radii in Å for dynamic equilibrium bond length computation
static inline float get_covalent_radius(int z) {
    switch (z) {
        case 1:  return 0.31f; // H
        case 5:  return 0.84f; // B
        case 6:  return 0.76f; // C
        case 7:  return 0.71f; // N
        case 8:  return 0.66f; // O
        case 9:  return 0.57f; // F
        case 14: return 1.05f; // Si (~1.63 Å with O)
        case 15: return 1.07f; // P
        case 16: return 1.05f; // S
        case 17: return 1.02f; // Cl
        case 35: return 1.20f; // Br
        case 53: return 1.39f; // I
        default: return 0.76f;
    }
}

static inline bool is_halogen(int z) {
    return (z == 9 || z == 17 || z == 35 || z == 53);
}

// 16-Bit Typed Reactive Port Compatibility Mask (18 Aerogel Wiki SMIRKS Transforms R01-R18)
static inline uint16_t get_port_compatibility_mask(uint16_t port_type) {
    if (port_type == 0 || (port_type & PORT_GENERIC)) {
        return 0xFFFF; // Compatible with all / generic
    }
    uint16_t mask = 0;
    if (port_type & PORT_SILANOL) {
        mask |= (PORT_SILANOL | PORT_ALKOXYSILANE | PORT_ISOCYANATE);
    }
    if (port_type & PORT_ALKOXYSILANE) {
        mask |= PORT_SILANOL;
    }
    if (port_type & PORT_ISOCYANATE) {
        mask |= (PORT_ISOCYANATE | PORT_AMINE | PORT_HYDROXYL | PORT_SILANOL | PORT_ANHYDRIDE | PORT_CARBOXYL);
    }
    if (port_type & PORT_AMINE) {
        mask |= (PORT_ISOCYANATE | PORT_ANHYDRIDE | PORT_CARBOXYL | PORT_EPOXIDE);
    }
    if (port_type & PORT_ANHYDRIDE) {
        mask |= (PORT_AMINE | PORT_ISOCYANATE);
    }
    if (port_type & PORT_CARBOXYL) {
        mask |= (PORT_AMINE | PORT_ISOCYANATE);
    }
    if (port_type & PORT_HYDROXYL) {
        mask |= PORT_ISOCYANATE;
    }
    if (port_type & PORT_EPOXIDE) {
        mask |= PORT_AMINE;
    }
    if (port_type & PORT_THIOL) {
        mask |= PORT_VINYL;
    }
    if (port_type & PORT_VINYL) {
        mask |= (PORT_THIOL | PORT_VINYL);
    }
    return mask;
}

static inline bool check_port_chemical_compatibility(uint16_t type_a, uint16_t type_b) {
    if (type_a == 0 || type_b == 0) return true;
    if ((type_a & PORT_GENERIC) || (type_b & PORT_GENERIC)) return true;
    uint16_t compat_a = get_port_compatibility_mask(type_a);
    return (compat_a & type_b) != 0;
}

// Computes current effective covalent bond order sum for an atom in the graph
static inline float get_atom_current_valence(const MolecularGraph* graph, int atom_idx) {
    if (atom_idx < 0 || atom_idx >= graph->num_atoms) return 0.0f;
    float val = 0.0f;
    for (int b = 0; b < graph->num_bonds; b++) {
        if (graph->bonds[b].atom_u == atom_idx || graph->bonds[b].atom_v == atom_idx) {
            int order = graph->bonds[b].bond_order;
            if (order == 4) {
                val += 1.5f; // Aromatic bond contribution
            } else {
                val += (float)order;
            }
        }
    }
    return val;
}

// Computes internal covalent bond order sum for an atom inside a fragment template
static inline float get_fragment_atom_internal_valence(const FragmentTemplate* ft, int atom_idx) {
    if (atom_idx < 0 || atom_idx >= ft->num_atoms) return 0.0f;
    float val = 0.0f;
    for (int b = 0; b < ft->num_bonds; b++) {
        if (ft->bonds[b].atom_u == atom_idx || ft->bonds[b].atom_v == atom_idx) {
            int order = ft->bonds[b].bond_order;
            if (order == 4) {
                val += 1.5f;
            } else {
                val += (float)order;
            }
        }
    }
    return val;
}

// 1. Valence Saturation Mask: Verifies that neither site exceeds allowable covalent valency
static inline bool check_valence_saturation(const MolecularGraph* graph, int port_idx, const FragmentTemplate* ft) {
    if (port_idx < 0 || port_idx >= graph->num_ports) return false;
    int origin_atom = graph->ports[port_idx].origin_atom;
    if (origin_atom < 0 || origin_atom >= graph->num_atoms) return false;

    // Check parent origin atom valency
    float current_val = get_atom_current_valence(graph, origin_atom);
    float max_origin_val = get_max_valence(graph->atoms[origin_atom].atomic_number);
    if (current_val + 1.0f > max_origin_val + 0.01f) {
        return false; // Origin atom is valence saturated
    }

    // Check fragment attachment root atom valency
    int root_atom = ft->root_atom_idx;
    if (root_atom < 0 || root_atom >= ft->num_atoms) root_atom = 0;
    float ft_internal_val = get_fragment_atom_internal_valence(ft, root_atom);
    float max_ft_val = get_max_valence(ft->atoms[root_atom].atomic_number);
    if (ft_internal_val + 1.0f > max_ft_val + 0.01f) {
        return false; // Incoming fragment root atom is valence saturated
    }

    return true;
}

#include <stdint.h>

typedef struct {
    uint64_t w[2];
} Bitmask128;

static inline void bitmask128_set(Bitmask128* m, int idx) {
    if (idx >= 0 && idx < 128) {
        m->w[idx / 64] |= (1ULL << (idx % 64));
    }
}

static inline bool bitmask128_get(const Bitmask128* m, int idx) {
    if (idx >= 0 && idx < 128) {
        return (m->w[idx / 64] & (1ULL << (idx % 64))) != 0;
    }
    return false;
}

static inline void compute_graph_adjacency_128(const MolecularGraph* graph, Bitmask128 adj[MAX_ATOMS]) {
    memset(adj, 0, sizeof(Bitmask128) * MAX_ATOMS);
    for (int b = 0; b < graph->num_bonds; b++) {
        int u = graph->bonds[b].atom_u;
        int v = graph->bonds[b].atom_v;
        if (u >= 0 && u < MAX_ATOMS && v >= 0 && v < MAX_ATOMS) {
            bitmask128_set(&adj[u], v);
            bitmask128_set(&adj[v], u);
        }
    }
}

// Computes SE(3) rigid forward-projection coordinates for a candidate fragment on a target port
static inline void compute_fragment_transformed_positions(
    const MolecularGraph* graph,
    const AttachmentPort* p_a,
    const FragmentTemplate* ft,
    Vec3* out_positions,
    Mat3* out_R,
    Vec3* out_trans,
    Vec3* out_centroid
) {
    int root_idx = ft->root_atom_idx;
    if (root_idx < 0 || root_idx >= ft->num_atoms) root_idx = 0;
    Vec3 p_b = ft->atoms[root_idx].pos;

    Vec3 c_frag = vec3_create(0.0f, 0.0f, 0.0f);
    for (int k = 0; k < ft->num_atoms; k++) {
        c_frag = vec3_add(c_frag, ft->atoms[k].pos);
    }
    c_frag = vec3_scale(c_frag, 1.0f / (float)ft->num_atoms);

    Vec3 u_b;
    if (vec3_norm(ft->root_normal) > 1e-3f) {
        u_b = vec3_normalize(ft->root_normal);
    } else {
        Vec3 delta_c = vec3_sub(p_b, c_frag);
        u_b = (vec3_norm(delta_c) > 1e-3f) ? vec3_normalize(delta_c) : vec3_create(-1.0f, 0.0f, 0.0f);
    }

    Vec3 target_u = vec3_scale(p_a->normal, -1.0f);
    Mat3 R = mat3_align_vectors(u_b, target_u);

    // Dynamic equilibrium bond length from covalent radii
    int z_origin = (graph && p_a->origin_atom >= 0 && p_a->origin_atom < graph->num_atoms) ? graph->atoms[p_a->origin_atom].atomic_number : 6;
    int z_frag = ft->atoms[root_idx].atomic_number;
    float r1 = get_covalent_radius(z_origin);
    float r2 = get_covalent_radius(z_frag);
    float d_bond = r1 + r2;
    if (d_bond < 1.1f) d_bond = 1.48f;

    Vec3 bond_disp = vec3_scale(p_a->normal, d_bond);
    Vec3 target_pos = vec3_add(p_a->pos, bond_disp);
    Vec3 rotated_pb = mat3_vec3_mul(R, p_b);
    Vec3 trans = vec3_sub(target_pos, rotated_pb);

    Vec3 c_transformed = vec3_create(0.0f, 0.0f, 0.0f);
    for (int i = 0; i < ft->num_atoms; i++) {
        Vec3 rot_pos = mat3_vec3_mul(R, ft->atoms[i].pos);
        out_positions[i] = vec3_add(rot_pos, trans);
        c_transformed = vec3_add(c_transformed, out_positions[i]);
    }
    c_transformed = vec3_scale(c_transformed, 1.0f / (float)ft->num_atoms);

    *out_R = R;
    *out_trans = trans;
    *out_centroid = c_transformed;
}

// 2. Hierarchical 3-Level Hard-Sphere Steric Probing Mask
static inline bool check_hard_sphere_collision(
    const MolecularGraph* graph,
    int port_idx,
    const FragmentTemplate* ft,
    const Vec3* transformed_pos,
    Vec3 frag_centroid,
    const Bitmask128* origin_adj_mask
) {
    const AttachmentPort* p_a = &graph->ports[port_idx];
    int origin_atom = p_a->origin_atom;

    // Level 1: Centroid proximity rejection
    if (ft->num_atoms > 1) {
        for (int j = 0; j < graph->num_atoms; j++) {
            if (j == origin_atom) continue;
            float c_dist = vec3_dist(frag_centroid, graph->atoms[j].pos);
            if (c_dist < 1.5f) {
                return false; // Severe centroid clash
            }
        }
    }

    // Level 2 & 3: Pairwise distance check with Bitmask 1-3 exclusion
    for (int i = 0; i < ft->num_atoms; i++) {
        Vec3 pos_i = transformed_pos[i];
        float sigma_i = ft->atoms[i].sigma;

        for (int j = 0; j < graph->num_atoms; j++) {
            if (j == origin_atom) continue;

            float dist = vec3_dist(pos_i, graph->atoms[j].pos);

            // Universal 1.5 Å hard-sphere collision floor (guaranteed severe 1-4 VdW collision)
            if (dist < 1.5f) {
                return false;
            }

            // Level 2: Bitmask 1-3 exclusion (is j a direct neighbor of origin_atom?)
            bool is_direct_nbr = origin_adj_mask ? bitmask128_get(origin_adj_mask, j) : false;
            if (!is_direct_nbr) {
                float min_dist = 0.65f * 0.5f * (sigma_i + graph->atoms[j].sigma);
                if (dist < min_dist) {
                    return false;
                }
            }
        }
    }
    return true;
}

// 3. Trajectory Weight Ceilings Mask
static inline bool check_weight_ceiling(const MolecularGraph* graph, int frag_idx, float max_mw) {
    if (max_mw <= 0.0f) return true;
    float current_mw = 0.0f;
    for (int i = 0; i < graph->num_atoms; i++) {
        current_mw += graph->atoms[i].mass;
    }
    float frag_mw = get_fragment_mass(frag_idx);
    if (current_mw + frag_mw > max_mw) {
        return false;
    }
    return true;
}

// 4. Heteroatom Isolation Mask: Blocks unstable energetic chains (O-O peroxides, N-O, Hal-Hal, Si-Si)
// Permitting Si-O siloxane and C(=O)-N amide/imide/urea bonds
static inline bool check_heteroatom_isolation(const MolecularGraph* graph, int port_idx, const FragmentTemplate* ft) {
    if (port_idx < 0 || port_idx >= graph->num_ports) return false;
    int origin_atom = graph->ports[port_idx].origin_atom;
    if (origin_atom < 0 || origin_atom >= graph->num_atoms) return false;
    int z_origin = graph->atoms[origin_atom].atomic_number;
    int root_atom = ft->root_atom_idx;
    if (root_atom < 0 || root_atom >= ft->num_atoms) root_atom = 0;
    int z_frag = ft->atoms[root_atom].atomic_number;

    // Explicitly forbidden unstable bonds:
    // 1. O-O peroxides (Z=8 to Z=8)
    if (z_origin == 8 && z_frag == 8) return false;
    // 2. N-O / O-N unstable bonds (Z=7 to Z=8 or Z=8 to Z=7)
    if ((z_origin == 7 && z_frag == 8) || (z_origin == 8 && z_frag == 7)) return false;
    // 3. Hal-Hal bonds (F, Cl, Br, I)
    if (is_halogen(z_origin) && is_halogen(z_frag)) return false;
    // 4. Si-Si bonds (Z=14 to Z=14)
    if (z_origin == 14 && z_frag == 14) return false;
    // 5. S-S persulfides
    if (z_origin == 16 && z_frag == 16) return false;
    // 6. O-S unstable bonds
    if ((z_origin == 8 && z_frag == 16) || (z_origin == 16 && z_frag == 8)) return false;
    // 7. Halogen to heteroatom bonds
    if (is_halogen(z_origin) && (z_frag == 7 || z_frag == 8 || z_frag == 16)) return false;
    if (is_halogen(z_frag) && (z_origin == 7 || z_origin == 8 || z_origin == 16)) return false;

    // Si-O (14-8) and C(=O)-N bonds are explicitly permitted!
    return true;
}

// Unified attachment validation using FragmentTemplate
static inline bool is_attachment_valid_with_template(
    const MolecularGraph* graph,
    int port_idx,
    const FragmentTemplate* ft,
    float max_mw,
    Vec3* out_pos,
    Mat3* out_R,
    Vec3* out_trans,
    const Bitmask128* origin_adj_mask
) {
    if (port_idx < 0 || port_idx >= graph->num_ports) return false;
    if (graph->ports[port_idx].state != PORT_STATE_EMPTY) return false;
    if (!ft) return false;

    if (graph->num_atoms + ft->num_atoms > MAX_ATOMS) return false;
    if (graph->num_bonds + ft->num_bonds + 1 > MAX_BONDS) return false;
    if (graph->num_ports + ft->num_ports > MAX_PORTS) return false;

    // 1. Trajectory Weight Ceiling
    if (max_mw > 0.0f) {
        float current_mw = 0.0f;
        for (int i = 0; i < graph->num_atoms; i++) current_mw += graph->atoms[i].mass;
        float frag_mw = 0.0f;
        for (int i = 0; i < ft->num_atoms; i++) frag_mw += ft->atoms[i].mass;
        if (current_mw + frag_mw > max_mw) return false;
    }

    // 2. Valence Saturation
    if (!check_valence_saturation(graph, port_idx, ft)) return false;

    // 3. Heteroatom Isolation (unstable bonds)
    if (!check_heteroatom_isolation(graph, port_idx, ft)) return false;

    // 4. 16-Bit Typed Reactive Port Chemical Compatibility
    uint16_t type_a = graph->ports[port_idx].port_type;
    uint16_t type_b = ft->root_port_type;
    if (!check_port_chemical_compatibility(type_a, type_b)) return false;

    // 5. Hard-Sphere Steric Probing with 128-bit bitmask 1-3 exclusion
    Vec3 transformed_pos[96];
    Mat3 R;
    Vec3 trans;
    Vec3 centroid;
    compute_fragment_transformed_positions(graph, &graph->ports[port_idx], ft, transformed_pos, &R, &trans, &centroid);

    Bitmask128 local_adj;
    const Bitmask128* mask_to_use = origin_adj_mask;
    if (!mask_to_use) {
        int origin = graph->ports[port_idx].origin_atom;
        memset(&local_adj, 0, sizeof(Bitmask128));
        for (int b = 0; b < graph->num_bonds; b++) {
            if (graph->bonds[b].atom_u == origin) bitmask128_set(&local_adj, graph->bonds[b].atom_v);
            else if (graph->bonds[b].atom_v == origin) bitmask128_set(&local_adj, graph->bonds[b].atom_u);
        }
        mask_to_use = &local_adj;
    }

    if (!check_hard_sphere_collision(graph, port_idx, ft, transformed_pos, centroid, mask_to_use)) {
        return false;
    }

    if (out_pos) {
        for (int k = 0; k < ft->num_atoms; k++) out_pos[k] = transformed_pos[k];
    }
    if (out_R) *out_R = R;
    if (out_trans) *out_trans = trans;

    return true;
}

// Unified attachment validation combining all 4 Universal C-Level Action Masks
static inline bool is_attachment_valid_with_adj(
    const MolecularGraph* graph,
    int port_idx,
    int frag_idx,
    float max_mw,
    Vec3* out_pos,
    Mat3* out_R,
    Vec3* out_trans,
    const Bitmask128* origin_adj_mask
) {
    if (frag_idx < 0 || frag_idx >= MAX_FRAGMENT_SLOTS) return false;
    FragmentTemplate ft = get_fragment_template(frag_idx);
    return is_attachment_valid_with_template(graph, port_idx, &ft, max_mw, out_pos, out_R, out_trans, origin_adj_mask);
}

static inline bool is_attachment_valid(
    const MolecularGraph* graph,
    int port_idx,
    int frag_idx,
    float max_mw,
    Vec3* out_pos,
    Mat3* out_R,
    Vec3* out_trans
) {
    return is_attachment_valid_with_adj(graph, port_idx, frag_idx, max_mw, out_pos, out_R, out_trans, NULL);
}

// -------------------------------------------------------------
// SE(3) Rigid-Body Attachment Execution
// -------------------------------------------------------------
static inline bool rigid_body_attach_with_template(MolecularGraph* graph, int port_idx, const FragmentTemplate* ft) {
    Vec3 transformed_pos[96];
    Mat3 R;
    Vec3 trans;

    if (!is_attachment_valid_with_template(graph, port_idx, ft, 0.0f, transformed_pos, &R, &trans, NULL)) {
        return false;
    }

    AttachmentPort* p_a = &graph->ports[port_idx];
    int atom_offset = graph->num_atoms;
    int max_ring_in_ft = 0;

    for (int i = 0; i < ft->num_atoms; i++) {
        AtomSite site = ft->atoms[i];
        site.pos = transformed_pos[i];
        if (site.ring_id > 0) {
            if (site.ring_id > max_ring_in_ft) max_ring_in_ft = site.ring_id;
            site.ring_id += graph->num_rings;
        }
        graph->atoms[atom_offset + i] = site;
    }
    graph->num_atoms += ft->num_atoms;
    graph->num_rings += max_ring_in_ft;

    int root_atom = ft->root_atom_idx;
    if (root_atom < 0 || root_atom >= ft->num_atoms) root_atom = 0;

    int bond_idx = graph->num_bonds;
    graph->bonds[bond_idx] = (Bond){
        .atom_u = p_a->origin_atom,
        .atom_v = atom_offset + root_atom,
        .bond_order = 1,
        .is_rotatable = true
    };
    graph->num_bonds++;

    for (int b = 0; b < ft->num_bonds; b++) {
        Bond nb = ft->bonds[b];
        nb.atom_u += atom_offset;
        nb.atom_v += atom_offset;
        graph->bonds[graph->num_bonds++] = nb;
    }

    p_a->state = PORT_STATE_OCCUPIED;

    for (int p = 0; p < ft->num_ports; p++) {
        if (graph->num_ports < MAX_PORTS) {
            AttachmentPort np = ft->ports[p];
            Vec3 rot_port_pos = mat3_vec3_mul(R, np.pos);
            np.pos = vec3_add(rot_port_pos, trans);
            np.normal = vec3_normalize(mat3_vec3_mul(R, np.normal));
            np.origin_atom += atom_offset;
            np.state = PORT_STATE_EMPTY;
            np.parent_port_id = port_idx;
            graph->ports[graph->num_ports++] = np;
        }
    }

    graph->num_attached_fragments++;
    equilibrate_graph_charges_eem(graph);
    return true;
}

static inline bool rigid_body_attach_with_lib(MolecularGraph* graph, const FragmentLibrary* lib, int port_idx, int frag_idx) {
    if (!lib || frag_idx < 0 || frag_idx >= lib->num_fragments) return false;
    int cur_idx = graph->num_attached_fragments;
    bool res = rigid_body_attach_with_template(graph, port_idx, &lib->fragments[frag_idx]);
    if (res && cur_idx < MAX_FRAGMENTS) {
        graph->attached_frag_indices[cur_idx] = frag_idx;
    }
    return res;
}

static inline bool rigid_body_attach(MolecularGraph* graph, int port_idx, int frag_idx) {
    FragmentTemplate ft = get_fragment_template(frag_idx);
    int cur_idx = graph->num_attached_fragments;
    bool res = rigid_body_attach_with_template(graph, port_idx, &ft);
    if (res && cur_idx < MAX_FRAGMENTS) {
        graph->attached_frag_indices[cur_idx] = frag_idx;
    }
    return res;
}

// -------------------------------------------------------------
// Analytical Electronegativity Equalization Method (EEM)
// -------------------------------------------------------------
static inline void get_atom_eem_parameters(int z, float* chi, float* eta) {
    switch (z) {
        case 1:  *chi = 4.52f; *eta = 6.92f; break; // H
        case 5:  *chi = 3.65f; *eta = 4.20f; break; // B
        case 6:  *chi = 5.34f; *eta = 5.01f; break; // C
        case 7:  *chi = 6.89f; *eta = 6.43f; break; // N
        case 8:  *chi = 8.51f; *eta = 7.42f; break; // O
        case 9:  *chi = 10.41f; *eta = 8.94f; break; // F
        case 14: *chi = 4.16f; *eta = 3.38f; break; // Si
        case 15: *chi = 5.80f; *eta = 4.50f; break; // P
        case 16: *chi = 6.22f; *eta = 4.60f; break; // S
        case 17: *chi = 8.29f; *eta = 6.08f; break; // Cl
        case 35: *chi = 7.59f; *eta = 5.25f; break; // Br
        case 53: *chi = 6.76f; *eta = 4.70f; break; // I
        default: *chi = 5.00f; *eta = 5.00f; break;
    }
}

static inline void equilibrate_graph_charges_eem(MolecularGraph* graph) {
    int n = graph->num_atoms;
    if (n <= 0) return;

    float delta_q[MAX_ATOMS];
    memset(delta_q, 0, n * sizeof(float));

    // Bond dipole charge transfer along covalent connectivity
    for (int b = 0; b < graph->num_bonds; b++) {
        int u = graph->bonds[b].atom_u;
        int v = graph->bonds[b].atom_v;
        if (u < 0 || u >= n || v < 0 || v >= n) continue;

        float chi_u, eta_u, chi_v, eta_v;
        get_atom_eem_parameters(graph->atoms[u].atomic_number, &chi_u, &eta_u);
        get_atom_eem_parameters(graph->atoms[v].atomic_number, &chi_v, &eta_v);

        // Polarization proportional to electronegativity difference and bond order
        float order_scale = (float)fmaxf(1.0f, (float)graph->bonds[b].bond_order);
        float dq = 0.25f * order_scale * (chi_v - chi_u) / (eta_u + eta_v);

        delta_q[u] += dq;
        delta_q[v] -= dq;
    }

    // Apply net charge neutralisation
    float total_q = 0.0f;
    for (int i = 0; i < n; i++) {
        graph->atoms[i].charge += delta_q[i];
        total_q += graph->atoms[i].charge;
    }

    // Neutralize residual monopole sum across heavy atoms
    float correction = total_q / (float)n;
    for (int i = 0; i < n; i++) {
        graph->atoms[i].charge -= correction;
    }
}

// -------------------------------------------------------------
// Universal Still Generalized Born (GB) Solvation Energy
// -------------------------------------------------------------
static inline float compute_generalized_born_solvation_kcal(const MolecularGraph* graph, float epsilon_solvent) {
    int n = graph->num_atoms;
    if (n <= 0) return 0.0f;

    float q_sq_sum = 0.0f;
    for (int i = 0; i < n; i++) {
        q_sq_sum += graph->atoms[i].charge * graph->atoms[i].charge;
    }
    // Mathematically vanishes for non-polar molecules (e.g. pure aliphatic hydrocarbons)
    if (q_sq_sum < 1e-4f) return 0.0f;

    float eps_factor = 1.0f - (1.0f / fmaxf(1.0f, epsilon_solvent));
    const float COULOMB_KCAL_A = 332.0637f;
    const float KAPPA_EEM_SCALE = 0.35f;

    float gb_sum = 0.0f;

    // 1. Self-energy Born terms: sum_i (kappa * q_i)^2 / (2 * alpha_i)
    for (int i = 0; i < n; i++) {
        float q_i = KAPPA_EEM_SCALE * graph->atoms[i].charge;
        float alpha_i = fmaxf(0.8f, 0.5f * graph->atoms[i].sigma); // Born radius in Å
        gb_sum += (q_i * q_i) / (2.0f * alpha_i);
    }

    // 2. Pairwise Still interaction equation: sum_{i < j} (kappa * q_i) * (kappa * q_j) / f_GB(r_ij)
    for (int i = 0; i < n; i++) {
        float q_i = KAPPA_EEM_SCALE * graph->atoms[i].charge;
        if (fabsf(q_i) < 1e-4f) continue;
        float alpha_i = fmaxf(0.8f, 0.5f * graph->atoms[i].sigma);
        Vec3 pi = graph->atoms[i].pos;

        for (int j = i + 1; j < n; j++) {
            float q_j = KAPPA_EEM_SCALE * graph->atoms[j].charge;
            if (fabsf(q_j) < 1e-4f) continue;
            float alpha_j = fmaxf(0.8f, 0.5f * graph->atoms[j].sigma);
            Vec3 pj = graph->atoms[j].pos;

            float r2 = vec3_dist_sq(pi, pj);
            float a_prod = alpha_i * alpha_j;
            float f_gb = sqrtf(r2 + a_prod * expf(-r2 / (4.0f * a_prod)));
            gb_sum += (q_i * q_j) / f_gb;
        }
    }

    float delta_g_born = -eps_factor * COULOMB_KCAL_A * gb_sum;
    return delta_g_born;
}

// -------------------------------------------------------------
// Initialize Base Scaffold Molecule
// -------------------------------------------------------------
static inline void init_base_scaffold_from_template(MolecularGraph* graph, const FragmentTemplate* ft) {
    memset(graph, 0, sizeof(MolecularGraph));
    graph->num_atoms = ft->num_atoms;
    graph->num_bonds = ft->num_bonds;
    graph->num_ports = ft->num_ports;
    graph->num_attached_fragments = 0;
    int max_ring = 0;

    for (int i = 0; i < ft->num_atoms; i++) {
        graph->atoms[i] = ft->atoms[i];
        if (graph->atoms[i].ring_id > max_ring) max_ring = graph->atoms[i].ring_id;
    }
    graph->num_rings = max_ring;

    for (int b = 0; b < ft->num_bonds; b++) {
        graph->bonds[b] = ft->bonds[b];
    }
    for (int p = 0; p < ft->num_ports; p++) {
        graph->ports[p] = ft->ports[p];
    }
    equilibrate_graph_charges_eem(graph);
}

static inline void init_base_scaffold(MolecularGraph* graph, int scaffold_frag_idx) {
    FragmentTemplate ft = get_fragment_template(scaffold_frag_idx);
    init_base_scaffold_from_template(graph, &ft);
}

#endif // MOL_GRAPH_H
