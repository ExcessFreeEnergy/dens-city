#include "cdft_swarm.h"

// -------------------------------------------------------------
// Lifecycle & Buffer Management
// -------------------------------------------------------------
Env* env_create(unsigned int seed) {
    Env* env = (Env*)aligned_alloc(64, sizeof(Env));
    if (!env) return NULL;
    memset(env, 0, sizeof(Env));
    env->num_agents = 1;
    env->rng = seed;

    env->observations = (float*)aligned_alloc(64, TOTAL_OBS_SIZE * sizeof(float));
    env->actions = (float*)aligned_alloc(64, 2 * sizeof(float));
    env->rewards = (float*)aligned_alloc(64, 1 * sizeof(float));
    env->terminals = (unsigned char*)aligned_alloc(64, 1 * sizeof(unsigned char));
    env->action_mask = (unsigned char*)aligned_alloc(64, TOTAL_ACTION_MASK_SIZE * sizeof(unsigned char));

    memset(env->observations, 0, TOTAL_OBS_SIZE * sizeof(float));
    memset(env->actions, 0, 2 * sizeof(float));
    memset(env->rewards, 0, 1 * sizeof(float));
    memset(env->terminals, 0, 1 * sizeof(unsigned char));
    memset(env->action_mask, 0, TOTAL_ACTION_MASK_SIZE * sizeof(unsigned char));

    return env;
}

void env_free(Env* env) {
    if (!env) return;
    if (env->observations) free(env->observations);
    if (env->actions) free(env->actions);
    if (env->rewards) free(env->rewards);
    if (env->terminals) free(env->terminals);
    if (env->action_mask) free(env->action_mask);
    free(env);
}

void env_set_targets(
    Env* env,
    float elast,
    float tens,
    float tough,
    float light,
    float max_solv,
    float min_pwall,
    float max_mw,
    int min_val,
    float sa_thresh,
    float sa_slope,
    float shear,
    float cost,
    float safety,
    float contact
) {
    if (!env) return;
    env->targets.target_elasticity = elast;
    env->targets.target_tensile = tens;
    env->targets.target_toughness = tough;
    env->targets.target_lightweight = light;
    env->targets.max_solvation_kcal = max_solv;
    env->targets.min_wall_pressure_bar = min_pwall;
    env->targets.max_molecular_weight = max_mw;
    env->targets.min_valency = min_val;
    env->targets.sa_threshold = sa_thresh;
    env->targets.sa_penalty_slope = sa_slope;
    env->targets.target_shear_modulus_proxy = shear;
    env->targets.target_precursor_cost_usd = cost;
    env->targets.target_safety_tier_penalty = safety;
    env->targets.target_hydrophobic_contact_angle = contact;
}

void env_reset(Env* env) {
    if (!env) return;
    c_reset(env);
}

void env_step(Env* env, float port_action, float frag_action) {
    if (!env) return;
    env->actions[0] = port_action;
    env->actions[1] = frag_action;
    c_step(env);
}

float* env_get_observations(Env* env) { return env ? env->observations : NULL; }
float* env_get_rewards(Env* env) { return env ? env->rewards : NULL; }
unsigned char* env_get_terminals(Env* env) { return env ? env->terminals : NULL; }
unsigned char* env_get_action_mask(Env* env) {
    if (!env) return NULL;
    compute_action_mask(env);
    return env->action_mask;
}

// Telemetry getters
float env_get_p_wall(Env* env) {
    if (!env) return 0.0f;
    return (env->terminal_graph.num_atoms > 0) ? env->terminal_cdft_res.p_wall_bar : env->cdft_res.p_wall_bar;
}
float env_get_contact_ratio(Env* env) {
    if (!env) return 1.0f;
    return (env->terminal_graph.num_atoms > 0) ? env->terminal_cdft_res.contact_ratio : env->cdft_res.contact_ratio;
}
float env_get_omega_solv(Env* env) {
    if (!env) return 0.0f;
    return (env->terminal_graph.num_atoms > 0) ? env->terminal_cdft_res.omega_solv_kcal : env->cdft_res.omega_solv_kcal;
}
int env_get_converged(Env* env) {
    if (!env) return 0;
    return (env->terminal_graph.num_atoms > 0) ? env->terminal_cdft_res.converged : env->cdft_res.converged;
}
uint64_t env_get_wl_hash(Env* env) {
    if (!env) return 0;
    MolecularGraph* g = (env->terminal_graph.num_atoms > 0) ? &env->terminal_graph : &env->graph;
    return g ? compute_wl_graph_hash(g) : 0;
}
float env_get_molecular_weight(Env* env) {
    if (!env) return 0.0f;
    return (env->terminal_graph.num_atoms > 0) ? env->terminal_mechanics.molecular_weight : env->mechanics.molecular_weight;
}
float env_get_rotatable_fraction(Env* env) {
    if (!env) return 0.0f;
    return (env->terminal_graph.num_atoms > 0) ? env->terminal_mechanics.rotatable_bond_fraction : env->mechanics.rotatable_bond_fraction;
}
float env_get_aromatic_density(Env* env) {
    if (!env) return 0.0f;
    return (env->terminal_graph.num_atoms > 0) ? env->terminal_mechanics.aromatic_density : env->mechanics.aromatic_density;
}
float env_get_pmi_linearity(Env* env) {
    if (!env) return 0.0f;
    return (env->terminal_graph.num_atoms > 0) ? env->terminal_mechanics.pmi_linearity : env->mechanics.pmi_linearity;
}
int env_get_hbd_count(Env* env) {
    if (!env) return 0;
    return (env->terminal_graph.num_atoms > 0) ? env->terminal_mechanics.hbd_count : env->mechanics.hbd_count;
}
int env_get_hba_count(Env* env) {
    if (!env) return 0;
    return (env->terminal_graph.num_atoms > 0) ? env->terminal_mechanics.hba_count : env->mechanics.hba_count;
}

// First-Principles Atomistic AQS Mechanical Observable Getters
static inline const MechanicsProfile* get_active_mechanics(Env* env) {
    if (!env) return NULL;
    return (env->terminal_graph.num_atoms > 0) ? &env->terminal_mechanics : &env->mechanics;
}
float env_get_youngs_modulus_gpa(Env* env) { const MechanicsProfile* m = get_active_mechanics(env); return m ? m->youngs_modulus_gpa : 0.0f; }
float env_get_shear_modulus_gpa(Env* env) { const MechanicsProfile* m = get_active_mechanics(env); return m ? m->shear_modulus_gpa : 0.0f; }
float env_get_tensile_strength_gpa(Env* env) { const MechanicsProfile* m = get_active_mechanics(env); return m ? m->tensile_strength_gpa : 0.0f; }
float env_get_fracture_toughness_mj_m3(Env* env) { const MechanicsProfile* m = get_active_mechanics(env); return m ? m->fracture_toughness_mj_m3 : 0.0f; }
float env_get_rupture_strain(Env* env) { const MechanicsProfile* m = get_active_mechanics(env); return m ? m->rupture_strain : 0.0f; }
float env_get_intrinsic_density_g_cm3(Env* env) { const MechanicsProfile* m = get_active_mechanics(env); return m ? m->intrinsic_density_g_cm3 : 0.0f; }
float env_get_gauss_vdw_volume_a3(Env* env) { const MechanicsProfile* m = get_active_mechanics(env); return m ? m->gauss_vdw_volume_a3 : 0.0f; }
float env_get_hbond_rupture_energy_ev(Env* env) { const MechanicsProfile* m = get_active_mechanics(env); return m ? m->hbond_rupture_energy_ev : 0.0f; }

// Single-source stateless C99 AQS mechanics evaluator callable directly from Python / FunnelRanker
// out_8 must hold 8 floats: [E_gpa, G_gpa, sigma_max_gpa, W_f_mj_m3, eps_f, rho_g_cm3, V_vdw_a3, hb_e0_ev]
int eval_mol_mechanics_from_arrays(
    int num_atoms,
    const float* pos_xyz,
    const int* atomic_z,
    const float* masses,
    const float* charges,
    const float* sigmas,
    const float* epsilons_k,
    const int* is_aromatic,
    int num_bonds,
    const int* bond_u,
    const int* bond_v,
    const int* bond_order,
    const int* bond_rotatable,
    float* out_8
) {
    if (!out_8 || num_atoms <= 0 || num_atoms > MAX_ATOMS || num_bonds < 0 || num_bonds > MAX_BONDS) return -1;
    MolecularGraph g;
    memset(&g, 0, sizeof(MolecularGraph));
    g.num_atoms = num_atoms;
    for (int i = 0; i < num_atoms; i++) {
        g.atoms[i].pos = vec3_create(pos_xyz[i * 3 + 0], pos_xyz[i * 3 + 1], pos_xyz[i * 3 + 2]);
        g.atoms[i].atomic_number = atomic_z[i];
        g.atoms[i].mass = (masses && masses[i] > 0.0f) ? masses[i] : 12.011f;
        g.atoms[i].charge = charges ? charges[i] : 0.0f;
        g.atoms[i].sigma = (sigmas && sigmas[i] > 0.1f) ? sigmas[i] : 3.4f;
        g.atoms[i].epsilon_k = (epsilons_k && epsilons_k[i] >= 0.0f) ? epsilons_k[i] : 80.0f;
        g.atoms[i].is_aromatic = (is_aromatic && is_aromatic[i] != 0);
    }
    g.num_bonds = num_bonds;
    for (int b = 0; b < num_bonds; b++) {
        g.bonds[b].atom_u = bond_u[b];
        g.bonds[b].atom_v = bond_v[b];
        g.bonds[b].bond_order = bond_order ? bond_order[b] : 1;
        g.bonds[b].is_rotatable = (bond_rotatable && bond_rotatable[b] != 0);
    }
    MechanicsProfile p = evaluate_mechanics_ex(&g, true);
    out_8[0] = p.youngs_modulus_gpa;
    out_8[1] = p.shear_modulus_gpa;
    out_8[2] = p.tensile_strength_gpa;
    out_8[3] = p.fracture_toughness_mj_m3;
    out_8[4] = p.rupture_strain;
    out_8[5] = p.intrinsic_density_g_cm3;
    out_8[6] = p.gauss_vdw_volume_a3;
    out_8[7] = p.hbond_rupture_energy_ev;
    return 0;
}

// Molecular Graph getters
static inline MolecularGraph* get_active_graph(Env* env) {
    if (!env) return NULL;
    return (env->terminal_graph.num_atoms > 0) ? &env->terminal_graph : &env->graph;
}

int env_get_num_atoms(Env* env) { MolecularGraph* g = get_active_graph(env); return g ? g->num_atoms : 0; }
int env_get_num_bonds(Env* env) { MolecularGraph* g = get_active_graph(env); return g ? g->num_bonds : 0; }
int env_get_num_ports(Env* env) { MolecularGraph* g = get_active_graph(env); return g ? g->num_ports : 0; }

float env_get_atom_pos_x(Env* env, int i) { MolecularGraph* g = get_active_graph(env); return g ? g->atoms[i].pos.x : 0.0f; }
float env_get_atom_pos_y(Env* env, int i) { MolecularGraph* g = get_active_graph(env); return g ? g->atoms[i].pos.y : 0.0f; }
float env_get_atom_pos_z(Env* env, int i) { MolecularGraph* g = get_active_graph(env); return g ? g->atoms[i].pos.z : 0.0f; }
int env_get_atom_z(Env* env, int i) { MolecularGraph* g = get_active_graph(env); return g ? g->atoms[i].atomic_number : 0; }
int env_get_atom_is_aromatic(Env* env, int i) { MolecularGraph* g = get_active_graph(env); return g ? (g->atoms[i].is_aromatic ? 1 : 0) : 0; }
float env_get_atom_charge(Env* env, int i) { MolecularGraph* g = get_active_graph(env); return g ? g->atoms[i].charge : 0.0f; }
float env_get_atom_sigma(Env* env, int i) { MolecularGraph* g = get_active_graph(env); return g ? g->atoms[i].sigma : 3.4f; }
float env_get_atom_epsilon_k(Env* env, int i) { MolecularGraph* g = get_active_graph(env); return g ? g->atoms[i].epsilon_k : 120.0f; }

int env_get_atoms_block(Env* env, float* coords_out, float* sigmas_out, float* epsilons_out, float* charges_out, int* z_out) {
    MolecularGraph* g = get_active_graph(env);
    if (!g) return 0;
    int n = g->num_atoms;
    for (int i = 0; i < n; i++) {
        coords_out[i * 3 + 0] = g->atoms[i].pos.x;
        coords_out[i * 3 + 1] = g->atoms[i].pos.y;
        coords_out[i * 3 + 2] = g->atoms[i].pos.z;
        sigmas_out[i] = g->atoms[i].sigma;
        epsilons_out[i] = g->atoms[i].epsilon_k;
        charges_out[i] = g->atoms[i].charge;
        z_out[i] = g->atoms[i].atomic_number;
    }
    return n;
}

int env_get_bond_u(Env* env, int b) { MolecularGraph* g = get_active_graph(env); return g ? g->bonds[b].atom_u : 0; }
int env_get_bond_v(Env* env, int b) { MolecularGraph* g = get_active_graph(env); return g ? g->bonds[b].atom_v : 0; }
int env_get_bond_order(Env* env, int b) { MolecularGraph* g = get_active_graph(env); return g ? g->bonds[b].bond_order : 0; }

int env_get_atom_exclusions(Env* env, float* excl_out) {
    MolecularGraph* g = get_active_graph(env);
    if (!g) return 0;
    compute_12_13_exclusions(g, excl_out);
    return g->num_atoms;
}

// Vacuum-hull and Score Telemetry Getters
float env_get_r_shear(Env* env) { return env ? env->log.r_shear : 0.0f; }
float env_get_r_cost(Env* env) { return env ? env->log.r_cost : 0.0f; }
float env_get_r_safety(Env* env) { return env ? env->log.r_safety : 0.0f; }
float env_get_r_contact_angle(Env* env) { return env ? env->log.r_contact_angle : 0.0f; }
float env_get_score(Env* env) { return env ? env->log.score : 0.0f; }
float env_get_perf(Env* env) { return env ? env->log.perf : 0.0f; }

// Dynamic Fragment Library API
int env_clear_fragments(Env* env) {
    if (!env) return -1;
    memset(&env->lib, 0, sizeof(FragmentLibrary));
    return 0;
}

int env_get_num_fragments(Env* env) {
    if (!env) return 0;
    return env->lib.num_fragments;
}

int env_register_fragment(
    Env* env,
    const char* id,
    const char* name,
    int is_scaffold,
    int is_cap,
    int is_linker,
    uint16_t root_port_type,
    float cost_usd_per_kg,
    int safety_tier,
    int num_atoms,
    const float* atom_pos_xyz,
    const int* atom_z,
    const float* atom_mass,
    const float* atom_charge,
    const float* atom_sigma,
    const float* atom_eps,
    const int* atom_aromatic,
    const int* atom_ring_id,
    int num_bonds,
    const int* bond_u,
    const int* bond_v,
    const int* bond_order,
    const int* bond_rotatable,
    int num_ports,
    const int* port_origin,
    const float* port_pos,
    const float* port_normal,
    const uint16_t* port_types
) {
    if (!env) return -1;
    if (env->lib.num_fragments >= MAX_FRAGMENT_SLOTS) return -2;

    int slot = env->lib.num_fragments;
    FragmentTemplate* ft = &env->lib.fragments[slot];
    memset(ft, 0, sizeof(FragmentTemplate));

    set_ft_info(ft, id, name);
    ft->is_scaffold = (is_scaffold != 0);
    ft->is_cap = (is_cap != 0);
    ft->is_linker = (is_linker != 0);
    ft->root_port_type = root_port_type;
    ft->cost_usd_per_kg = cost_usd_per_kg;
    ft->safety_tier = safety_tier;

    if (num_atoms > 96) num_atoms = 96;
    ft->num_atoms = num_atoms;
    for (int i = 0; i < num_atoms; i++) {
        ft->atoms[i].pos = vec3_create(atom_pos_xyz[i * 3 + 0], atom_pos_xyz[i * 3 + 1], atom_pos_xyz[i * 3 + 2]);
        ft->atoms[i].atomic_number = atom_z[i];
        ft->atoms[i].mass = atom_mass[i];
        ft->atoms[i].charge = atom_charge ? atom_charge[i] : 0.0f;
        ft->atoms[i].sigma = atom_sigma ? atom_sigma[i] : 3.4f;
        ft->atoms[i].epsilon_k = atom_eps ? atom_eps[i] : 100.0f;
        ft->atoms[i].is_aromatic = (atom_aromatic && atom_aromatic[i] != 0);
        ft->atoms[i].ring_id = atom_ring_id ? atom_ring_id[i] : 0;
    }

    if (num_bonds > 128) num_bonds = 128;
    ft->num_bonds = num_bonds;
    for (int b = 0; b < num_bonds; b++) {
        ft->bonds[b].atom_u = bond_u[b];
        ft->bonds[b].atom_v = bond_v[b];
        ft->bonds[b].bond_order = bond_order[b];
        ft->bonds[b].is_rotatable = (bond_rotatable && bond_rotatable[b] != 0);
    }

    if (num_ports > 12) num_ports = 12;
    ft->num_ports = num_ports;
    for (int p = 0; p < num_ports; p++) {
        ft->ports[p].origin_atom = port_origin[p];
        ft->ports[p].pos = vec3_create(port_pos[p * 3 + 0], port_pos[p * 3 + 1], port_pos[p * 3 + 2]);
        ft->ports[p].normal = vec3_create(port_normal[p * 3 + 0], port_normal[p * 3 + 1], port_normal[p * 3 + 2]);
        ft->ports[p].state = PORT_STATE_EMPTY;
        ft->ports[p].port_type = port_types ? port_types[p] : PORT_GENERIC;
    }

    if (ft->is_scaffold && env->lib.num_scaffolds < MAX_FRAGMENT_SLOTS) {
        env->lib.scaffold_indices[env->lib.num_scaffolds++] = slot;
    }

    env->lib.num_fragments++;
    return slot;
}

// Performance Gate Benchmark
#include <malloc.h>
#include <time.h>

int benchmark_c_step_rate_on_env(Env* env, int num_steps, double* elapsed_seconds, size_t* heap_allocs) {
    if (!env || num_steps <= 0) return -1;

    c_reset(env);

    // Warmup
    for (int i = 0; i < 50; i++) {
        compute_action_mask(env);
        c_step(env);
    }

    malloc_trim(0);
    struct mallinfo2 mi_before = mallinfo2();

    struct timespec ts_start, ts_end;
    clock_gettime(CLOCK_MONOTONIC, &ts_start);

    for (int step = 0; step < num_steps; step++) {
        compute_action_mask(env);
        int sel_port = 0;
        for (int p = 0; p < MAX_PORTS; p++) {
            if (env->action_mask[p]) {
                sel_port = p;
                break;
            }
        }
        int sel_frag = 0;
        for (int f = 0; f < NUM_FRAGMENT_CHOICES; f++) {
            if (env->action_mask[MAX_PORTS + f]) {
                sel_frag = f;
                break;
            }
        }
        env->actions[0] = (float)sel_port;
        env->actions[1] = (float)sel_frag;

        c_step(env);
    }

    clock_gettime(CLOCK_MONOTONIC, &ts_end);
    struct mallinfo2 mi_after = mallinfo2();

    double sec = (ts_end.tv_sec - ts_start.tv_sec) + (ts_end.tv_nsec - ts_start.tv_nsec) * 1e-9;
    if (elapsed_seconds) *elapsed_seconds = sec;

    size_t alloc_diff = 0;
    if (mi_after.uordblks > mi_before.uordblks) {
        alloc_diff = (size_t)(mi_after.uordblks - mi_before.uordblks);
    }
    if (heap_allocs) *heap_allocs = alloc_diff;

    return 0;
}

int benchmark_c_step_rate(int num_steps, double* elapsed_seconds, size_t* heap_allocs) {
    if (num_steps <= 0) return -1;

    Env* env = env_create(42);
    if (!env) return -2;

    int ret = benchmark_c_step_rate_on_env(env, num_steps, elapsed_seconds, heap_allocs);

    env_free(env);
    return ret;
}


// -------------------------------------------------------------
// Vectorized Multi-Environment Batch Engine (PufferLib OpenMP)
// -------------------------------------------------------------
#include <omp.h>

typedef struct {
    int num_envs;
    Env** envs;
    float* obs;
    float* actions;
    float* rewards;
    unsigned char* terminals;
    unsigned char* action_masks;
    float* p_walls;
    float* contact_ratios;
    float* omega_solvs;
    float* molecular_weights;
    float* rotatable_fractions;
    float* pmi_linearities;
    float* sa_scores;
    float* r_sa_penalties;
    int* converged;
    uint64_t* wl_hashes;
} VecSwarm;

VecSwarm* vec_swarm_create(int num_envs, unsigned int seed) {
    VecSwarm* v = (VecSwarm*)malloc(sizeof(VecSwarm));
    if (!v) return NULL;
    v->num_envs = num_envs;
    v->envs = (Env**)malloc(num_envs * sizeof(Env*));
    v->obs = (float*)aligned_alloc(64, (size_t)num_envs * TOTAL_OBS_SIZE * sizeof(float));
    v->actions = (float*)aligned_alloc(64, (size_t)num_envs * 2 * sizeof(float));
    v->rewards = (float*)aligned_alloc(64, (size_t)num_envs * 1 * sizeof(float));
    v->terminals = (unsigned char*)aligned_alloc(64, (size_t)num_envs * 1 * sizeof(unsigned char));
    v->action_masks = (unsigned char*)aligned_alloc(64, (size_t)num_envs * TOTAL_ACTION_MASK_SIZE * sizeof(unsigned char));
    v->p_walls = (float*)aligned_alloc(64, (size_t)num_envs * sizeof(float));
    v->contact_ratios = (float*)aligned_alloc(64, (size_t)num_envs * sizeof(float));
    v->omega_solvs = (float*)aligned_alloc(64, (size_t)num_envs * sizeof(float));
    v->molecular_weights = (float*)aligned_alloc(64, (size_t)num_envs * sizeof(float));
    v->rotatable_fractions = (float*)aligned_alloc(64, (size_t)num_envs * sizeof(float));
    v->pmi_linearities = (float*)aligned_alloc(64, (size_t)num_envs * sizeof(float));
    v->sa_scores = (float*)aligned_alloc(64, (size_t)num_envs * sizeof(float));
    v->r_sa_penalties = (float*)aligned_alloc(64, (size_t)num_envs * sizeof(float));
    v->converged = (int*)aligned_alloc(64, (size_t)num_envs * sizeof(int));
    v->wl_hashes = (uint64_t*)aligned_alloc(64, (size_t)num_envs * sizeof(uint64_t));

    memset(v->obs, 0, (size_t)num_envs * TOTAL_OBS_SIZE * sizeof(float));
    memset(v->actions, 0, (size_t)num_envs * 2 * sizeof(float));
    memset(v->rewards, 0, (size_t)num_envs * 1 * sizeof(float));
    memset(v->terminals, 0, (size_t)num_envs * 1 * sizeof(unsigned char));
    memset(v->action_masks, 0, (size_t)num_envs * TOTAL_ACTION_MASK_SIZE * sizeof(unsigned char));
    memset(v->p_walls, 0, (size_t)num_envs * sizeof(float));
    memset(v->contact_ratios, 0, (size_t)num_envs * sizeof(float));
    memset(v->omega_solvs, 0, (size_t)num_envs * sizeof(float));
    memset(v->molecular_weights, 0, (size_t)num_envs * sizeof(float));
    memset(v->rotatable_fractions, 0, (size_t)num_envs * sizeof(float));
    memset(v->pmi_linearities, 0, (size_t)num_envs * sizeof(float));
    memset(v->sa_scores, 0, (size_t)num_envs * sizeof(float));
    memset(v->r_sa_penalties, 0, (size_t)num_envs * sizeof(float));
    memset(v->converged, 0, (size_t)num_envs * sizeof(int));
    memset(v->wl_hashes, 0, (size_t)num_envs * sizeof(uint64_t));

    for (int i = 0; i < num_envs; i++) {
        v->envs[i] = (Env*)aligned_alloc(64, sizeof(Env));
        memset(v->envs[i], 0, sizeof(Env));
        v->envs[i]->num_agents = 1;
        v->envs[i]->rng = seed + (unsigned int)i * 1000 + 1;
        v->envs[i]->observations = &v->obs[i * TOTAL_OBS_SIZE];
        v->envs[i]->actions = &v->actions[i * 2];
        v->envs[i]->rewards = &v->rewards[i];
        v->envs[i]->terminals = &v->terminals[i];
        v->envs[i]->action_mask = &v->action_masks[i * TOTAL_ACTION_MASK_SIZE];
        c_reset(v->envs[i]);
    }
    return v;
}

void vec_swarm_set_targets(
    VecSwarm* v,
    float elast,
    float tens,
    float tough,
    float light,
    float max_solv,
    float min_pwall,
    float max_mw,
    int min_val,
    float sa_thresh,
    float sa_slope,
    float shear,
    float cost,
    float safety,
    float contact
) {
    if (!v) return;
    for (int i = 0; i < v->num_envs; i++) {
        env_set_targets(
            v->envs[i], elast, tens, tough, light, max_solv, min_pwall,
            max_mw, min_val, sa_thresh, sa_slope, shear, cost, safety, contact
        );
    }
}

int vec_swarm_clear_fragments(VecSwarm* v) {
    if (!v) return -1;
    for (int i = 0; i < v->num_envs; i++) {
        env_clear_fragments(v->envs[i]);
    }
    return 0;
}

int vec_swarm_register_fragment(
    VecSwarm* v,
    const char* id,
    const char* name,
    int is_scaffold,
    int is_cap,
    int is_linker,
    uint16_t root_port_type,
    float cost_usd_per_kg,
    int safety_tier,
    int num_atoms,
    const float* atom_pos_xyz,
    const int* atom_z,
    const float* atom_mass,
    const float* atom_charge,
    const float* atom_sigma,
    const float* atom_eps,
    const int* atom_aromatic,
    const int* atom_ring_id,
    int num_bonds,
    const int* bond_u,
    const int* bond_v,
    const int* bond_order,
    const int* bond_rotatable,
    int num_ports,
    const int* port_origin,
    const float* port_pos,
    const float* port_normal,
    const uint16_t* port_types
) {
    if (!v) return -1;
    int ret = 0;
    for (int i = 0; i < v->num_envs; i++) {
        ret = env_register_fragment(
            v->envs[i], id, name, is_scaffold, is_cap, is_linker, root_port_type,
            cost_usd_per_kg, safety_tier, num_atoms, atom_pos_xyz, atom_z, atom_mass,
            atom_charge, atom_sigma, atom_eps, atom_aromatic, atom_ring_id,
            num_bonds, bond_u, bond_v, bond_order, bond_rotatable,
            num_ports, port_origin, port_pos, port_normal, port_types
        );
    }
    return ret;
}

void vec_swarm_reset(VecSwarm* v) {
    if (!v) return;
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < v->num_envs; i++) {
        c_reset(v->envs[i]);
    }
}

void vec_swarm_step(VecSwarm* v) {
    if (!v) return;
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < v->num_envs; i++) {
        c_step(v->envs[i]);
        Env* env = v->envs[i];
        if (env->terminal_graph.num_atoms > 0) {
            v->p_walls[i] = env->terminal_cdft_res.p_wall_bar;
            v->contact_ratios[i] = env->terminal_cdft_res.contact_ratio;
            v->omega_solvs[i] = env->terminal_cdft_res.omega_solv_kcal;
            v->molecular_weights[i] = env->terminal_mechanics.molecular_weight;
            v->rotatable_fractions[i] = env->terminal_mechanics.rotatable_bond_fraction;
            v->pmi_linearities[i] = env->terminal_mechanics.pmi_linearity;
            v->sa_scores[i] = env->terminal_mechanics.sa_score;
            v->wl_hashes[i] = compute_wl_graph_hash(&env->terminal_graph);
            float r_sa = 0.0f;
            if (env->targets.sa_threshold > 0.0f && env->terminal_mechanics.sa_score > env->targets.sa_threshold) {
                float slope = (env->targets.sa_penalty_slope > 0.0f) ? env->targets.sa_penalty_slope : 2.0f;
                r_sa = -slope * (env->terminal_mechanics.sa_score - env->targets.sa_threshold);
            }
            v->r_sa_penalties[i] = r_sa;
            v->converged[i] = env->terminal_cdft_res.converged;
        } else {
            v->p_walls[i] = env->cdft_res.p_wall_bar;
            v->contact_ratios[i] = env->cdft_res.contact_ratio;
            v->omega_solvs[i] = env->cdft_res.omega_solv_kcal;
            v->molecular_weights[i] = env->mechanics.molecular_weight;
            v->rotatable_fractions[i] = env->mechanics.rotatable_bond_fraction;
            v->pmi_linearities[i] = env->mechanics.pmi_linearity;
            v->sa_scores[i] = env->mechanics.sa_score;
            v->wl_hashes[i] = compute_wl_graph_hash(&env->graph);
            float r_sa = 0.0f;
            if (env->targets.sa_threshold > 0.0f && env->mechanics.sa_score > env->targets.sa_threshold) {
                float slope = (env->targets.sa_penalty_slope > 0.0f) ? env->targets.sa_penalty_slope : 2.0f;
                r_sa = -slope * (env->mechanics.sa_score - env->targets.sa_threshold);
            }
            v->r_sa_penalties[i] = r_sa;
            v->converged[i] = env->cdft_res.converged;
        }
    }
}

void vec_swarm_free(VecSwarm* v) {
    if (!v) return;
    for (int i = 0; i < v->num_envs; i++) {
        if (v->envs[i]) free(v->envs[i]);
    }
    if (v->envs) free(v->envs);
    if (v->obs) free(v->obs);
    if (v->actions) free(v->actions);
    if (v->rewards) free(v->rewards);
    if (v->terminals) free(v->terminals);
    if (v->action_masks) free(v->action_masks);
    if (v->p_walls) free(v->p_walls);
    if (v->contact_ratios) free(v->contact_ratios);
    if (v->omega_solvs) free(v->omega_solvs);
    if (v->molecular_weights) free(v->molecular_weights);
    if (v->rotatable_fractions) free(v->rotatable_fractions);
    if (v->pmi_linearities) free(v->pmi_linearities);
    if (v->sa_scores) free(v->sa_scores);
    if (v->r_sa_penalties) free(v->r_sa_penalties);
    if (v->converged) free(v->converged);
    if (v->wl_hashes) free(v->wl_hashes);
    free(v);
}

float* vec_swarm_get_obs(VecSwarm* v) { return v ? v->obs : NULL; }
float* vec_swarm_get_actions(VecSwarm* v) { return v ? v->actions : NULL; }
float* vec_swarm_get_rewards(VecSwarm* v) { return v ? v->rewards : NULL; }
unsigned char* vec_swarm_get_terminals(VecSwarm* v) { return v ? v->terminals : NULL; }
unsigned char* vec_swarm_get_action_masks(VecSwarm* v) { return v ? v->action_masks : NULL; }
float* vec_swarm_get_p_walls(VecSwarm* v) { return v ? v->p_walls : NULL; }
float* vec_swarm_get_contact_ratios(VecSwarm* v) { return v ? v->contact_ratios : NULL; }
float* vec_swarm_get_omega_solvs(VecSwarm* v) { return v ? v->omega_solvs : NULL; }
float* vec_swarm_get_molecular_weights(VecSwarm* v) { return v ? v->molecular_weights : NULL; }
float* vec_swarm_get_rotatable_fractions(VecSwarm* v) { return v ? v->rotatable_fractions : NULL; }
float* vec_swarm_get_pmi_linearities(VecSwarm* v) { return v ? v->pmi_linearities : NULL; }
float* vec_swarm_get_sa_scores(VecSwarm* v) { return v ? v->sa_scores : NULL; }
float* vec_swarm_get_r_sa_penalties(VecSwarm* v) { return v ? v->r_sa_penalties : NULL; }
int* vec_swarm_get_converged(VecSwarm* v) { return v ? v->converged : NULL; }
uint64_t* vec_swarm_get_wl_hashes(VecSwarm* v) { return v ? v->wl_hashes : NULL; }
Env* vec_swarm_get_env_ptr(VecSwarm* v, int i) { return (v && i >= 0 && i < v->num_envs) ? v->envs[i] : NULL; }

