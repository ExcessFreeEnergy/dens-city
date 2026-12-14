#ifndef CDFT_SWARM_H
#define CDFT_SWARM_H

#include "mol_graph.h"
#include "mechanics_eval.h"
#include "cdft_solver.h"

#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include <string.h>
#include <stdbool.h>

#define MAX_EPISODE_STEPS 16
#define NUM_FRAGMENT_CHOICES MAX_FRAGMENT_SLOTS // 32
#define ACTION_FINALIZE MAX_FRAGMENT_SLOTS      // 32

#define OBS_GRAPH_FEATS 16
#define OBS_PORT_FEATS (MAX_PORTS * 4) // 32 * 4 = 128
#define OBS_TARGET_FEATS 8
#define TOTAL_OBS_SIZE (OBS_GRAPH_FEATS + OBS_PORT_FEATS + OBS_TARGET_FEATS) // 16 + 128 + 8 = 152

#define TOTAL_ACTION_MASK_SIZE (MAX_PORTS + NUM_FRAGMENT_CHOICES + 1) // 32 + 32 + 1 = 65

// Multi-Objective Target Specification from YAML
typedef struct {
    float target_elasticity;     // Target weight for springiness / rotatable bonds [0.0, 1.0]
    float target_tensile;        // Target weight for yield stress / aromatic / PMI [0.0, 1.0]
    float target_toughness;      // Target weight for cracking resistance / H-bonds [0.0, 1.0]
    float target_lightweight;    // Target weight for low mass / high FFV [0.0, 1.0]
    float max_solvation_kcal;    // Target upper bound for solvation free energy (e.g. -5.0 kcal/mol)
    float min_wall_pressure_bar; // Target lower bound for wall contact pressure (e.g. 10.0 bar)
    float max_molecular_weight;  // Maximum molecular weight ceiling (e.g. 850.0 amu)
    int min_valency;             // Minimum reactive crosslinking sites required (e.g. 2)
    float sa_threshold;          // SA score penalty threshold (e.g. 4.5)
    float sa_penalty_slope;      // SA score excess penalty slope (e.g. 2.0)
    // Vacuum-hull objectives:
    float target_shear_modulus_proxy;
    float target_precursor_cost_usd;
    float target_safety_tier_penalty;
    float target_hydrophobic_contact_angle;
} TargetSpec;

// Required PufferLib Log struct (all floats, n last)
typedef struct {
    float perf;
    float score;
    float r_thermo;
    float r_elasticity;
    float r_tensile;
    float r_toughness;
    float r_lightweight;
    float p_wall;
    float omega_solv;
    float valid_molecules;
    float sa_score;
    float r_sa_penalty;
    float r_shear;
    float r_cost;
    float r_safety;
    float r_contact_angle;
    float n; // Required as last field
} Log;

// PufferLib Environment Struct
typedef struct CDFT_Swarm_Env {
    Log log;
    float* observations;
    float* actions;
    float* rewards;
    unsigned char* terminals;
    unsigned char* action_mask;
    int num_agents;
    unsigned int rng;

    // Molecular graph & state
    MolecularGraph graph;
    FragmentLibrary lib;
    MechanicsProfile mechanics;
    FluidCDFTParams params;
    CDFT_Env_Context ctx;
    CDFT_Result cdft_res;

    // Completed episode snapshots
    MolecularGraph terminal_graph;
    MechanicsProfile terminal_mechanics;
    CDFT_Result terminal_cdft_res;

    TargetSpec targets;
    int step_count;
    int current_scaffold_idx;

    // Rolling topological hash ring buffer for sub-microsecond novelty scoring
    uint64_t recent_hashes[64];
    int hash_ring_idx;
    int hash_count;
} CDFT_Swarm_Env;

#define Env CDFT_Swarm_Env

static inline bool check_and_insert_hash(Env* env, uint64_t h) {
    if (h == 0) return false;
    for (int i = 0; i < env->hash_count; i++) {
        if (env->recent_hashes[i] == h) return false; // Duplicate topology encountered
    }
    env->recent_hashes[env->hash_ring_idx] = h;
    env->hash_ring_idx = (env->hash_ring_idx + 1) % 64;
    if (env->hash_count < 64) env->hash_count++;
    return true;
}


// -------------------------------------------------------------
// Action Masking Computation (MY_ACTION_MASK)
// -------------------------------------------------------------
static inline void compute_action_mask(Env* env) {
    if (!env->action_mask) return;
    memset(env->action_mask, 0, TOTAL_ACTION_MASK_SIZE);

    int empty_port_count = 0;
    bool port_has_valid_frag[MAX_PORTS] = {false};
    bool frag_has_valid_port[NUM_FRAGMENT_CHOICES] = {false};

    // Precompute 128-bit adjacency masks for all atoms in graph
    Bitmask128 adj[MAX_ATOMS];
    compute_graph_adjacency_128(&env->graph, adj);

    int num_frags = env->lib.num_fragments;
    if (num_frags > NUM_FRAGMENT_CHOICES) num_frags = NUM_FRAGMENT_CHOICES;

    // Evaluate pair-wise feasibility across all open ports and fragment choices
    for (int p = 0; p < env->graph.num_ports; p++) {
        if (env->graph.ports[p].state != PORT_STATE_EMPTY) continue;
        empty_port_count++;
        int origin = env->graph.ports[p].origin_atom;
        const Bitmask128* origin_adj = (origin >= 0 && origin < MAX_ATOMS) ? &adj[origin] : NULL;

        for (int f = 0; f < num_frags; f++) {
            if (is_attachment_valid_with_template(&env->graph, p, &env->lib.fragments[f], env->targets.max_molecular_weight, NULL, NULL, NULL, origin_adj)) {
                port_has_valid_frag[p] = true;
                frag_has_valid_port[f] = true;
            }
        }
    }

    // 1. Port action mask (indices 0..31): 1 if port is empty and has at least one valid fragment attachment
    for (int p = 0; p < MAX_PORTS; p++) {
        if (p < env->graph.num_ports && port_has_valid_frag[p]) {
            env->action_mask[p] = 1;
        } else {
            env->action_mask[p] = 0;
        }
    }

    // 2. Fragment choice action mask (indices 32..63 for fragments 0..31)
    unsigned char* frag_mask = &env->action_mask[MAX_PORTS];
    for (int f = 0; f < NUM_FRAGMENT_CHOICES; f++) {
        frag_mask[f] = (f < num_frags && frag_has_valid_port[f]) ? 1 : 0;
    }

    // 3. Finalize action mask (index 64)
    // Allowed if molecule has grown past bare scaffold or met min_valency
    if (empty_port_count >= env->targets.min_valency &&
        (env->graph.num_atoms >= 16 && env->graph.num_attached_fragments >= 2 && env->mechanics.molecular_weight >= 180.0f)) {
        frag_mask[NUM_FRAGMENT_CHOICES] = 1; // Can finalize
    } else {
        frag_mask[NUM_FRAGMENT_CHOICES] = 0;
    }
}

// -------------------------------------------------------------
// Observation Builder
// -------------------------------------------------------------
static inline void compute_observations(Env* env) {
    float* obs = env->observations;
    int idx = 0;

    // 1. Molecular Graph Features (16 floats)
    obs[idx++] = (float)env->graph.num_atoms / (float)MAX_ATOMS;
    obs[idx++] = (float)env->graph.num_bonds / (float)MAX_BONDS;
    obs[idx++] = (float)env->graph.num_ports / (float)MAX_PORTS;
    obs[idx++] = env->mechanics.molecular_weight / env->targets.max_molecular_weight;
    obs[idx++] = env->mechanics.rotatable_bond_fraction;
    obs[idx++] = env->mechanics.aromatic_density;
    obs[idx++] = env->mechanics.pmi_linearity;
    obs[idx++] = env->mechanics.kuhn_persistence_proxy;
    obs[idx++] = (float)env->mechanics.hbd_count / 10.0f;
    obs[idx++] = (float)env->mechanics.hba_count / 10.0f;
    obs[idx++] = env->mechanics.fractional_free_volume;
    obs[idx++] = env->mechanics.tpsa_proxy / 200.0f;
    obs[idx++] = (float)env->mechanics.multivalency_count / 8.0f;
    obs[idx++] = (float)env->step_count / (float)MAX_EPISODE_STEPS;
    obs[idx++] = env->cdft_res.converged ? 1.0f : 0.0f;
    obs[idx++] = env->cdft_res.contact_ratio / 10.0f;

    // 2. Open Port Geometric Vectors (32 * 4 = 128 floats)
    for (int p = 0; p < MAX_PORTS; p++) {
        if (p < env->graph.num_ports) {
            obs[idx++] = env->graph.ports[p].normal.x;
            obs[idx++] = env->graph.ports[p].normal.y;
            obs[idx++] = env->graph.ports[p].normal.z;
            obs[idx++] = (env->graph.ports[p].state == PORT_STATE_EMPTY) ? 1.0f : 0.0f;
        } else {
            obs[idx++] = 0.0f;
            obs[idx++] = 0.0f;
            obs[idx++] = 0.0f;
            obs[idx++] = 0.0f;
        }
    }

    // 3. YAML Target Objective Vector (8 floats)
    obs[idx++] = env->targets.target_elasticity;
    obs[idx++] = env->targets.target_tensile;
    obs[idx++] = env->targets.target_toughness;
    obs[idx++] = env->targets.target_lightweight;
    obs[idx++] = env->targets.max_solvation_kcal;
    obs[idx++] = env->targets.min_wall_pressure_bar / 10.0f;
    obs[idx++] = env->targets.max_molecular_weight / 1000.0f;
    obs[idx++] = (float)env->targets.min_valency / 4.0f;
}

// -------------------------------------------------------------
// c_reset
// -------------------------------------------------------------
static inline void c_reset(Env* env) {
    env->step_count = 0;

    if (env->lib.num_fragments == 0) {
        init_default_fragment_library(&env->lib);
    }

    int scaffold_frag_idx = 0;
    if (env->lib.num_scaffolds > 0) {
        int s_idx = rand_r(&env->rng) % env->lib.num_scaffolds;
        scaffold_frag_idx = env->lib.scaffold_indices[s_idx];
    } else if (env->lib.num_fragments > 0) {
        scaffold_frag_idx = 0;
    }
    env->current_scaffold_idx = scaffold_frag_idx;
    init_base_scaffold_from_template(&env->graph, &env->lib.fragments[scaffold_frag_idx]);
    env->mechanics = evaluate_mechanics(&env->graph);

    // If targets are unset, assign balanced default targets
    if (env->targets.max_molecular_weight <= 0.0f) {
        env->targets.target_elasticity = 0.35f;
        env->targets.target_tensile = 0.35f;
        env->targets.target_toughness = 0.20f;
        env->targets.target_lightweight = 0.10f;
        env->targets.max_solvation_kcal = -3.0f;
        env->targets.min_wall_pressure_bar = 15.0f;
        env->targets.max_molecular_weight = 850.0f;
        env->targets.min_valency = 2;
        env->targets.sa_threshold = 4.5f;
        env->targets.sa_penalty_slope = 2.0f;
        env->targets.target_shear_modulus_proxy = 0.0f;
        env->targets.target_precursor_cost_usd = 50.0f;
        env->targets.target_safety_tier_penalty = 1.0f;
        env->targets.target_hydrophobic_contact_angle = 120.0f;
    }

    compute_observations(env);
    compute_action_mask(env);
}

// -------------------------------------------------------------
// c_step
// -------------------------------------------------------------
static inline void c_step(Env* env) {
    env->step_count++;
    env->rewards[0] = 0.0f;
    env->terminals[0] = 0;

    int selected_port = (int)env->actions[0];
    int selected_frag = (int)env->actions[1];

    bool final_step = false;

    // Check if agent triggered FINALIZE or hit step limit
    if (selected_frag >= ACTION_FINALIZE || (env->lib.num_fragments > 0 && selected_frag >= env->lib.num_fragments) || env->step_count >= MAX_EPISODE_STEPS) {
        final_step = true;
    } else {
        // Execute SE(3) Rigid-Body Attachment with runtime library
        bool attached = rigid_body_attach_with_lib(&env->graph, &env->lib, selected_port, selected_frag);
        if (!attached) {
            // Invalid attachment attempted (penalize slightly)
            env->rewards[0] -= 0.10f;
        } else {
            // Episodic objective evaluation: zero intermediate cookie crumbs
            env->rewards[0] = 0.0f;
        }

        // Check if all ports are now filled
        int empty_ports = 0;
        for (int p = 0; p < env->graph.num_ports; p++) {
            if (env->graph.ports[p].state == PORT_STATE_EMPTY) empty_ports++;
        }
        if (empty_ports == 0) {
            final_step = true;
        }
    }

    // Evaluate Mechanics
    env->mechanics = evaluate_mechanics(&env->graph);

    // Final Evaluation & Dual Reward
    if (final_step) {
        env->terminals[0] = 1;
        env->log.n += 1.0f;

        // 1. Solve 1D cDFT Thermodynamics + Universal Generalized Born Electrostatics
        derive_fluid_parameters_from_graph(&env->graph, &env->params);
        init_cdft_context(&env->ctx, &env->params);
        env->cdft_res = solve_cdft_pufferlib_step(&env->ctx, &env->params);

        // Universal Born Solvation free energy correction in dielectric medium (epsilon_solvent = 40.0)
        float delta_g_born = compute_generalized_born_solvation_kcal(&env->graph, 40.0f);
        env->cdft_res.omega_solv_kcal += delta_g_born;

        // 2. Compute Dual Reward Components
        // A. Thermodynamic Survival Check (Smooth Differentiable Bounds)
        float r_thermo = 0.0f;
        if (!env->cdft_res.converged) {
            r_thermo = -5.0f; // Harsh penalty for unphysical non-convergence
        } else {
            // Smooth Softplus penalty for solvation free energy exceeding target maximum bound
            float solv_diff = env->targets.max_solvation_kcal - env->cdft_res.omega_solv_kcal;
            if (solv_diff >= 0.0f) {
                r_thermo += 2.0f * tanhf(0.1f * solv_diff);
            } else {
                // Infinitely differentiable Softplus transition: -2.0 * ln(1 + exp(excess))
                float excess = -solv_diff;
                float clamped_excess = fmaxf(-20.0f, fminf(20.0f, excess));
                r_thermo -= 2.0f * log1pf(expf(clamped_excess));
            }

            // Wall wetting contact ratio check: bounded bonus in [-3.0, +2.0]
            float contact_ratio = env->cdft_res.contact_ratio;
            float target_ratio = env->targets.min_wall_pressure_bar;
            float p_diff = contact_ratio - target_ratio;
            if (p_diff >= 0.0f) {
                r_thermo += 2.0f * tanhf(0.20f * p_diff);
            } else {
                r_thermo -= 1.0f + 2.0f * tanhf(0.20f * fabsf(p_diff));
            }
        }

        // B. Mechanical Heuristics Matches
        float r_elasticity = env->targets.target_elasticity * (
            2.0f * env->mechanics.rotatable_bond_fraction +
            1.5f * (1.0f - fminf(1.0f, env->mechanics.kuhn_persistence_proxy)) +
            0.1f * fminf(20.0f, env->mechanics.crosslink_node_distance)
        );

        float r_tensile = env->targets.target_tensile * (
            2.5f * env->mechanics.aromatic_density +
            3.0f * env->mechanics.pmi_linearity +
            1.0f * (float)fminf(4, env->mechanics.multivalency_count)
        );

        float r_toughness = env->targets.target_toughness * (
            1.5f * (float)fminf(6, env->mechanics.hbd_count + env->mechanics.hba_count) +
            2.0f * fminf(5.0f, env->mechanics.sacrificial_hbond_score) +
            1.5f * fminf(4.0f, env->mechanics.pi_pi_stacking_score)
        );

        float r_lightweight = env->targets.target_lightweight * (
            2.0f * env->mechanics.fractional_free_volume -
            1.0f * env->mechanics.heavy_atom_penalty
        );

        // C. Topological Novelty Bonus (Sub-Microsecond Weisfeiler-Lehman Graph Hash)
        uint64_t g_hash = compute_wl_graph_hash(&env->graph);
        bool is_novel = check_and_insert_hash(env, g_hash);
        float r_novelty = is_novel ? 1.0f : 0.0f;

        // D. Vacuum-Hull Objectives (Ticket 03)
        // 1. Nodal connectivity f_bar and shear modulus proxy
        int junction_count = 0;
        int junction_degree_sum = 0;
        for (int i = 0; i < env->graph.num_atoms; i++) {
            if (env->graph.atoms[i].atomic_number > 1) {
                int deg = 0;
                for (int b = 0; b < env->graph.num_bonds; b++) {
                    if (env->graph.bonds[b].atom_u == i || env->graph.bonds[b].atom_v == i) deg++;
                }
                if (deg >= 3) {
                    junction_count++;
                    junction_degree_sum += deg;
                }
            }
        }
        float f_bar = (junction_count > 0) ? ((float)junction_degree_sum / (float)junction_count) : 2.0f;
        float r_shear = 0.0f;
        if (env->targets.target_shear_modulus_proxy > 0.0f) {
            float f_bonus = (f_bar >= 2.5f) ? (2.0f * (f_bar - 2.0f)) : (-2.0f * (2.5f - f_bar));
            r_shear = env->targets.target_shear_modulus_proxy * (
                f_bonus +
                2.5f * env->mechanics.aromatic_density +
                1.5f * env->mechanics.pmi_linearity
            );
        }

        // 2. Precursor Cost Proxy
        float r_cost = 0.0f;
        if (env->targets.target_precursor_cost_usd > 0.0f) {
            float cost_sum = 0.0f;
            int cost_count = 0;
            if (env->current_scaffold_idx >= 0 && env->current_scaffold_idx < env->lib.num_fragments) {
                cost_sum += env->lib.fragments[env->current_scaffold_idx].cost_usd_per_kg;
                cost_count++;
            }
            for (int k = 0; k < env->graph.num_attached_fragments && k < MAX_FRAGMENTS; k++) {
                int f_idx = env->graph.attached_frag_indices[k];
                if (f_idx >= 0 && f_idx < env->lib.num_fragments) {
                    cost_sum += env->lib.fragments[f_idx].cost_usd_per_kg;
                    cost_count++;
                }
            }
            float avg_cost = (cost_count > 0) ? (cost_sum / (float)cost_count) : 25.0f;
            float target_cost = env->targets.target_precursor_cost_usd;
            if (avg_cost <= target_cost) {
                r_cost = 1.0f + tanhf(0.05f * (target_cost - avg_cost));
            } else {
                r_cost = -1.0f * ((avg_cost - target_cost) / (target_cost + 1.0f));
            }
        }

        // 3. Safety Tier Penalty
        float r_safety = 0.0f;
        if (env->targets.target_safety_tier_penalty > 0.0f) {
            int max_safety = 0;
            if (env->current_scaffold_idx >= 0 && env->current_scaffold_idx < env->lib.num_fragments) {
                if (env->lib.fragments[env->current_scaffold_idx].safety_tier > max_safety) {
                    max_safety = env->lib.fragments[env->current_scaffold_idx].safety_tier;
                }
            }
            for (int k = 0; k < env->graph.num_attached_fragments && k < MAX_FRAGMENTS; k++) {
                int f_idx = env->graph.attached_frag_indices[k];
                if (f_idx >= 0 && f_idx < env->lib.num_fragments) {
                    if (env->lib.fragments[f_idx].safety_tier > max_safety) {
                        max_safety = env->lib.fragments[f_idx].safety_tier;
                    }
                }
            }
            if (max_safety > 0) {
                r_safety = -env->targets.target_safety_tier_penalty * (float)max_safety;
            }
        }

        // 4. Hydrophobic Contact Angle Proxy (theta >= 120 deg)
        float r_contact_angle = 0.0f;
        if (env->targets.target_hydrophobic_contact_angle > 0.0f) {
            float theta_proxy = 90.0f + 35.0f * env->cdft_res.contact_ratio - 0.15f * env->mechanics.tpsa_proxy;
            float target_theta = env->targets.target_hydrophobic_contact_angle;
            if (theta_proxy >= target_theta) {
                r_contact_angle = 2.0f * tanhf(0.05f * (theta_proxy - target_theta));
            } else {
                r_contact_angle = -1.0f - 2.0f * tanhf(0.05f * (target_theta - theta_proxy));
            }
        }

        // Valence constraint penalty & Mechanical Obliteration
        int active_valency = 0;
        for (int p = 0; p < env->graph.num_ports; p++) {
            if (env->graph.ports[p].state == PORT_STATE_EMPTY) active_valency++;
        }

        float r_penalties = 0.0f;
        if (active_valency < env->targets.min_valency) {
            // Unreactive molecule: Explicitly obliterate all mechanical rewards
            r_elasticity = 0.0f;
            r_tensile = 0.0f;
            r_toughness = 0.0f;
            r_lightweight = 0.0f;
            r_shear = 0.0f;
            r_penalties += 10.0f * (float)(env->targets.min_valency - active_valency);
        }

        // Under-size penalty for failing to grow beyond scaffold
        if (env->graph.num_atoms < 16 || env->graph.num_attached_fragments < 2) {
            r_elasticity = 0.0f;
            r_tensile = 0.0f;
            r_toughness = 0.0f;
            r_lightweight = 0.0f;
            r_shear = 0.0f;
            r_penalties += 15.0f * (1.0f - (float)env->graph.num_atoms / 16.0f);
        }

        // Steep Quadratic Overweight Penalty
        if (env->mechanics.molecular_weight > env->targets.max_molecular_weight) {
            float mw_excess = env->mechanics.molecular_weight - env->targets.max_molecular_weight;
            float mw_ratio = mw_excess / env->targets.max_molecular_weight;
            r_penalties += 5.0f * mw_ratio + 15.0f * (mw_ratio * mw_ratio);
        }

        // Synthetic Accessibility (SA) Score Penalty: Size-Normalized Complexity (SA_density)
        float r_sa = 0.0f;
        float sa_score = env->mechanics.sa_score;
        int n_heavy = env->graph.num_atoms;
        if (n_heavy <= 0) n_heavy = 1;
        float sa_allowance = 0.15f * (float)n_heavy + 1.0f;
        if (env->targets.sa_threshold > 0.0f) {
            sa_allowance = fmaxf(sa_allowance, env->targets.sa_threshold);
        }

        if (sa_score > sa_allowance) {
            float sa_excess = sa_score - sa_allowance;
            float slope = (env->targets.sa_penalty_slope > 0.0f) ? env->targets.sa_penalty_slope : 2.0f;
            r_sa = -slope * sa_excess;
            r_penalties -= r_sa; // Subtracting negative penalty adds to total penalties
        }

        float total_reward = r_thermo + r_elasticity + r_tensile + r_toughness + r_lightweight + r_novelty + r_shear + r_cost + r_safety + r_contact_angle - r_penalties;
        env->rewards[0] += total_reward;

        // Logging statistics
        env->log.r_thermo += r_thermo;
        env->log.r_elasticity += r_elasticity;
        env->log.r_tensile += r_tensile;
        env->log.r_toughness += r_toughness;
        env->log.r_lightweight += r_lightweight;
        env->log.r_shear += r_shear;
        env->log.r_cost += r_cost;
        env->log.r_safety += r_safety;
        env->log.r_contact_angle += r_contact_angle;
        env->log.p_wall = env->cdft_res.p_wall_bar;
        env->log.omega_solv = env->cdft_res.omega_solv_kcal;
        env->log.sa_score = sa_score;
        env->log.r_sa_penalty += r_sa;
        env->log.score += total_reward;
        env->log.perf += (total_reward > 0.0f) ? 1.0f : 0.0f;

        if (env->cdft_res.converged && r_penalties <= 0.0f) {
            env->log.valid_molecules += 1.0f;
        }

        env->terminal_graph = env->graph;
        env->terminal_mechanics = env->mechanics;
        env->terminal_cdft_res = env->cdft_res;
        c_reset(env);
        env->cdft_res = env->terminal_cdft_res;
        return;
    }

    compute_observations(env);
    compute_action_mask(env);
}

#endif // CDFT_SWARM_H
