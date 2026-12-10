#ifndef CARP_FVM_BITS_H
#define CARP_FVM_BITS_H

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#define CFVM_FULL_Q16     65535u
#define CFVM_FOLD_BIT     0x80000000u
#define CFVM_FOLD_LIQ_BIT 0x01000000u

/* ============================================================================
 * Decoupled 16-Byte (`4 x u32`) Partitioned Volume-Simplex Matter Cell
 *   w0: [sol_mat : u8 | liq_mat : u8 | gas_mat : u8 | flags : u8]
 *   w1: [sol_fill : u16 | liq_fill : u16]  (`sol + liq + gas <= 65535`)
 *   w2: [gas_fill : u16 | aux_u16  : u16]  (NO mandatory temp_dk -> rock folds under thermal gradients!)
 *   w3: [vx_i10 | vy_i10 | vz_i10]
 *
 * Inline Lossless `FOLD_BIT` Encoding in `dir[b_idx]` (`0` RingPool bricks):
 *   `CFVM_FOLD_BIT | (is_liq ? CFVM_FOLD_LIQ_BIT : 0) | ((mat_id & 0xFF) << 16)`
 * ============================================================================ */
typedef struct CfvmCell {
    uint32_t sol_mat;
    uint32_t liq_mat;
    uint32_t gas_mat;
    uint32_t flags;
    uint32_t sol_fill;
    uint32_t liq_fill;
    uint32_t gas_fill;
    uint32_t aux;
    int32_t  vx, vy, vz;
} CfvmCell;

typedef struct CfvmMatProps {
    uint32_t rho_sol;
    uint32_t rho_liq;
    uint32_t rho_gas;
    uint32_t visc_q8;
    uint32_t cond_q8;
    uint32_t t_melt_dk;
    uint32_t t_boil_dk;
} CfvmMatProps;

typedef struct CfvmReaction {
    uint32_t mat_a;
    uint32_t phase_a; /* 0 = sol, 1 = liq, 2 = gas */
    uint32_t mat_b;
    uint32_t phase_b; /* 0 = sol, 1 = liq, 2 = gas */
    uint32_t prod_mat;
    uint32_t prod_phase; /* 0 = sol, 1 = liq, 2 = gas */
    uint32_t rate_q16;
    int32_t  heat_delta_dk;
} CfvmReaction;

static inline uint32_t cfvm_encode_folded_matter(uint32_t mat_id, int is_liq) {
    return CFVM_FOLD_BIT | (is_liq ? CFVM_FOLD_LIQ_BIT : 0u) | ((mat_id & 0xFFu) << 16u);
}

static inline CfvmCell cfvm_empty_cell(void) {
    CfvmCell c = {0};
    return c;
}

static inline CfvmCell cfvm_decode_folded_matter(uint32_t slot) {
    CfvmCell c = {0};
    uint32_t m = (slot >> 16u) & 0xFFu;
    if ((slot & CFVM_FOLD_LIQ_BIT) != 0u) {
        c.liq_mat  = m;
        c.liq_fill = CFVM_FULL_Q16;
    } else {
        c.sol_mat  = m;
        c.sol_fill = CFVM_FULL_Q16;
    }
    return c;
}

static inline CfvmCell cfvm_unpack_cell(const uint32_t* w) {
    CfvmCell c;
    c.sol_mat  = w[0] & 0xFFu;
    c.liq_mat  = (w[0] >> 8u)  & 0xFFu;
    c.gas_mat  = (w[0] >> 16u) & 0xFFu;
    c.flags    = (w[0] >> 24u) & 0xFFu;
    c.sol_fill = w[1] & 0xFFFFu;
    c.liq_fill = (w[1] >> 16u) & 0xFFFFu;
    c.gas_fill = w[2] & 0xFFFFu;
    c.aux      = (w[2] >> 16u) & 0xFFFFu;
    if (c.sol_fill == 0u) c.sol_mat = 0u;
    if (c.liq_fill == 0u) c.liq_mat = 0u;
    if (c.gas_fill == 0u) c.gas_mat = 0u;
    c.vx = ((int32_t)(w[3] << 22u)) >> 22;
    c.vy = ((int32_t)(w[3] << 12u)) >> 22;
    c.vz = ((int32_t)(w[3] << 2u))  >> 22;
    return c;
}

static inline void cfvm_pack_cell(const CfvmCell* in_c, uint32_t* out_w) {
    uint32_t sm = (in_c->sol_fill == 0u) ? 0u : (in_c->sol_mat & 0xFFu);
    uint32_t lm = (in_c->liq_fill == 0u) ? 0u : (in_c->liq_mat & 0xFFu);
    uint32_t gm = (in_c->gas_fill == 0u) ? 0u : (in_c->gas_mat & 0xFFu);
    int32_t vx = in_c->vx; if (vx < -511) vx = -511; if (vx > 511) vx = 511;
    int32_t vy = in_c->vy; if (vy < -511) vy = -511; if (vy > 511) vy = 511;
    int32_t vz = in_c->vz; if (vz < -511) vz = -511; if (vz > 511) vz = 511;
    out_w[0] = sm | (lm << 8u) | (gm << 16u) | ((in_c->flags & 0xFFu) << 24u);
    out_w[1] = (in_c->sol_fill & 0xFFFFu) | ((in_c->liq_fill & 0xFFFFu) << 16u);
    out_w[2] = (in_c->gas_fill & 0xFFFFu) | ((in_c->aux & 0xFFFFu) << 16u);
    out_w[3] = ((uint32_t)vx & 0x3FFu) | (((uint32_t)vy & 0x3FFu) << 10u) | (((uint32_t)vz & 0x3FFu) << 20u);
}

/* Exact 64-bit total mass-quanta checksum across ALL folded + unfolded bricks of a Matter PyramidBlas64! */
static inline int64_t cfvm_sum_matter_quanta(
    const uint32_t* dir,
    int num_bricks,
    const uint32_t* hdr_words,
    const uint32_t* pool_words
) {
    uint64_t total = 0ull;
    for (int b = 0; b < num_bricks; b++) {
        uint32_t slot = dir[b];
        if (slot == 0u) continue;
        if ((slot & CFVM_FOLD_BIT) != 0u) {
            total += (uint64_t)CFVM_FULL_Q16 * 64ull;
        } else {
            uint32_t pid = slot & 0x3FFFFFFFu;
            uint64_t occ = ((uint64_t)hdr_words[pid * 8u + 1u] << 32) | (uint64_t)hdr_words[pid * 8u + 0u];
            if (occ == 0ull) continue;
            const uint32_t* base = pool_words + (size_t)pid * 256u;
            for (int k = 0; k < 64; k++) {
                if (((occ >> k) & 1ull) != 0ull) {
                    const uint32_t* cw = base + k * 4;
                    total += (uint64_t)(cw[1] & 0xFFFFu)
                           + (uint64_t)((cw[1] >> 16u) & 0xFFFFu)
                           + (uint64_t)(cw[2] & 0xFFFFu);
                }
            }
        }
    }
    return (int64_t)total;
}

/* Exact 64-bit scalar field sum across ALL folded + unfolded bricks of a 1-word Scalar PyramidBlas64! */
static inline int64_t cfvm_sum_scalar_quanta(
    const uint32_t* dir,
    int num_bricks,
    const uint32_t* pool_words
) {
    uint64_t total = 0ull;
    for (int b = 0; b < num_bricks; b++) {
        uint32_t slot = dir[b];
        if (slot == 0u) continue;
        if ((slot & CFVM_FOLD_BIT) != 0u) {
            total += (uint64_t)(slot & 0x3FFFFFFFu) * 64ull;
        } else {
            uint32_t pid = slot & 0x3FFFFFFFu;
            const uint32_t* base = pool_words + (size_t)pid * 64u;
            for (int k = 0; k < 64; k++) {
                total += (uint64_t)base[k];
            }
        }
    }
    return (int64_t)total;
}

static inline uint32_t cfvm_slot_fill(const CfvmCell* c, uint32_t phase) {
    return (phase == 0u) ? c->sol_fill : ((phase == 1u) ? c->liq_fill : c->gas_fill);
}
static inline uint32_t cfvm_slot_mat(const CfvmCell* c, uint32_t phase) {
    return (phase == 0u) ? c->sol_mat : ((phase == 1u) ? c->liq_mat : c->gas_mat);
}
static inline void cfvm_sub_slot(CfvmCell* c, uint32_t phase, uint32_t dm) {
    if (phase == 0u) { c->sol_fill -= dm; if (c->sol_fill == 0u) c->sol_mat = 0u; }
    else if (phase == 1u) { c->liq_fill -= dm; if (c->liq_fill == 0u) c->liq_mat = 0u; }
    else { c->gas_fill -= dm; if (c->gas_fill == 0u) c->gas_mat = 0u; }
}
static inline void cfvm_add_slot(CfvmCell* c, uint32_t phase, uint32_t mat, uint32_t dm) {
    if (dm == 0u) return;
    if (phase == 0u) { c->sol_mat = mat; c->sol_fill += dm; }
    else if (phase == 1u) { c->liq_mat = mat; c->liq_fill += dm; }
    else { c->gas_mat = mat; c->gas_fill += dm; }
}

/*Conservative Disjoint Matched-Pair Exchange between two adjacent Matter cells `L` and `R` (`Δ = 0` quanta!) */
static inline void cfvm_exchange_pair_c(
    uint32_t* raw_L,
    uint32_t* raw_R,
    double g_dir,
    const uint32_t* mat_lut_words, /* 7 u32s per mat_id 0..max_mat */
    int num_mats,
    int* out_moved_L,
    int* out_moved_R
) {
    CfvmCell L = cfvm_unpack_cell(raw_L);
    CfvmCell R = cfvm_unpack_cell(raw_R);
    *out_moved_L = 0;
    *out_moved_R = 0;

    if ((L.sol_fill | L.liq_fill | L.gas_fill | R.sol_fill | R.liq_fill | R.gas_fill) == 0u) {
        return;
    }

    /* 1. Liquid Gravity Pipe-Flow + Hydrostatic Leveling + Conservative Gas Counter-Displacement + Buoyancy Swap */
    if ((L.liq_fill | R.liq_fill) > 0u) {
        bool same_or_empty = (L.liq_fill == 0u) || (R.liq_fill == 0u) || (L.liq_mat == R.liq_mat);
        if (same_or_empty) {
            uint32_t m_liq = (L.liq_fill > 0u) ? L.liq_mat : R.liq_mat;
            int visc = ((int)m_liq < num_mats) ? (int)mat_lut_words[m_liq * 7u + 3u] : 180;
            int32_t dm_LR = 0;

            if (g_dir > 0.22) {
                int32_t room_R = (int32_t)(CFVM_FULL_Q16 - R.sol_fill) - (int32_t)R.liq_fill;
                int32_t raw_dm = ((int32_t)L.liq_fill < room_R) ? (int32_t)L.liq_fill : (room_R > 0 ? room_R : 0);
                int scale = (int)((double)visc * fmin(1.0, g_dir * 1.35));
                if (scale < 48) scale = 48;
                dm_LR = (raw_dm * scale) >> 8;
                if (raw_dm > 0 && L.liq_fill <= 128u) dm_LR = raw_dm;
            } else if (g_dir < -0.22) {
                int32_t room_L = (int32_t)(CFVM_FULL_Q16 - L.sol_fill) - (int32_t)L.liq_fill;
                int32_t raw_dm = ((int32_t)R.liq_fill < room_L) ? (int32_t)R.liq_fill : (room_L > 0 ? room_L : 0);
                int scale = (int)((double)visc * fmin(1.0, -g_dir * 1.35));
                if (scale < 48) scale = 48;
                int32_t dm_RL = (raw_dm * scale) >> 8;
                if (raw_dm > 0 && R.liq_fill <= 128u) dm_RL = raw_dm;
                dm_LR = -dm_RL;
            }

            if (dm_LR == 0 && fabs(g_dir) < 0.85) {
                int32_t head_L = (int32_t)(L.sol_fill + L.liq_fill) + (int32_t)(g_dir * 24000.0);
                int32_t head_R = (int32_t)(R.sol_fill + R.liq_fill);
                int32_t diff   = head_L - head_R;
                if (diff > 512 && L.liq_fill > 0u) {
                    int32_t room_R = (int32_t)(CFVM_FULL_Q16 - R.sol_fill) - (int32_t)R.liq_fill;
                    int32_t want   = diff / 2;
                    if (room_R < want) want = room_R > 0 ? room_R : 0;
                    if ((int32_t)L.liq_fill < want) want = (int32_t)L.liq_fill;
                    dm_LR = (want * visc) >> 8;
                } else if (diff < -512 && R.liq_fill > 0u) {
                    int32_t room_L = (int32_t)(CFVM_FULL_Q16 - L.sol_fill) - (int32_t)L.liq_fill;
                    int32_t want   = (-diff) / 2;
                    if (room_L < want) want = room_L > 0 ? room_L : 0;
                    if ((int32_t)R.liq_fill < want) want = (int32_t)R.liq_fill;
                    dm_LR = -((want * visc) >> 8);
                }
            }

            if (dm_LR > 0) {
                uint32_t dm = (uint32_t)dm_LR;
                int32_t excess = (int32_t)(R.sol_fill + R.liq_fill + dm + R.gas_fill) - (int32_t)CFVM_FULL_Q16;
                if (excess > 0) {
                    if (L.gas_fill == 0u || L.gas_mat == R.gas_mat) {
                        uint32_t gs = (R.gas_fill < (uint32_t)excess) ? R.gas_fill : (uint32_t)excess;
                        R.gas_fill -= gs;
                        if (gs > 0u) L.gas_mat = R.gas_mat;
                        L.gas_fill += gs;
                    } else {
                        int32_t free_R = (int32_t)CFVM_FULL_Q16 - (int32_t)(R.sol_fill + R.liq_fill + R.gas_fill);
                        dm = (free_R > 0) ? (uint32_t)free_R : 0u;
                    }
                }
                if (dm > 0u) {
                    L.liq_fill -= dm;
                    R.liq_mat   = m_liq;
                    R.liq_fill += dm;
                    if (dm >= 48u || L.liq_fill == 0u) { *out_moved_L = 1; *out_moved_R = 1; }
                }
            } else if (dm_LR < 0) {
                uint32_t dm = (uint32_t)(-dm_LR);
                int32_t excess = (int32_t)(L.sol_fill + L.liq_fill + dm + L.gas_fill) - (int32_t)CFVM_FULL_Q16;
                if (excess > 0) {
                    if (R.gas_fill == 0u || R.gas_mat == L.gas_mat) {
                        uint32_t gs = (L.gas_fill < (uint32_t)excess) ? L.gas_fill : (uint32_t)excess;
                        L.gas_fill -= gs;
                        if (gs > 0u) R.gas_mat = L.gas_mat;
                        R.gas_fill += gs;
                    } else {
                        int32_t free_L = (int32_t)CFVM_FULL_Q16 - (int32_t)(L.sol_fill + L.liq_fill + L.gas_fill);
                        dm = (free_L > 0) ? (uint32_t)free_L : 0u;
                    }
                }
                if (dm > 0u) {
                    R.liq_fill -= dm;
                    L.liq_mat   = m_liq;
                    L.liq_fill += dm;
                    if (dm >= 48u || R.liq_fill == 0u) { *out_moved_L = 1; *out_moved_R = 1; }
                }
            }
        } else {
            /* Archimedes Immiscible Buoyancy Swap (e.g. heavy Water sinks below lighter Oil!) */
            int rho_L = ((int)L.liq_mat < num_mats) ? (int)mat_lut_words[L.liq_mat * 7u + 1u] : 1000;
            int rho_R = ((int)R.liq_mat < num_mats) ? (int)mat_lut_words[R.liq_mat * 7u + 1u] : 1000;
            if ((g_dir > 0.20 && rho_L > rho_R) || (g_dir < -0.20 && rho_R > rho_L)) {
                uint32_t cap_L = CFVM_FULL_Q16 - L.sol_fill - L.gas_fill;
                uint32_t cap_R = CFVM_FULL_Q16 - R.sol_fill - R.gas_fill;
                if (L.liq_fill <= cap_R && R.liq_fill <= cap_L) {
                    uint32_t tm = L.liq_mat, tf = L.liq_fill;
                    L.liq_mat = R.liq_mat; L.liq_fill = R.liq_fill;
                    R.liq_mat = tm;        R.liq_fill = tf;
                    *out_moved_L = 1; *out_moved_R = 1;
                }
            }
        }
    }

    /* 2. Buoyant Gas Advection & Diffusion */
    if ((L.gas_fill | R.gas_fill) > 0u) {
        int32_t head_L = (int32_t)CFVM_FULL_Q16 - (int32_t)(L.sol_fill + L.liq_fill);
        int32_t head_R = (int32_t)CFVM_FULL_Q16 - (int32_t)(R.sol_fill + R.liq_fill);
        if (head_L > 32 && head_R > 32) {
            bool same_g = (L.gas_fill == 0u) || (R.gas_fill == 0u) || (L.gas_mat == R.gas_mat);
            if (same_g) {
                uint32_t m_gas = (L.gas_fill > 0u) ? L.gas_mat : R.gas_mat;
                double buoy = -g_dir * 0.58;
                int32_t dg_LR = 0;
                if (buoy > 0.08 && L.gas_fill > 0u) {
                    int32_t lift = (L.gas_fill <= 256u) ? (int32_t)L.gas_fill : (int32_t)((double)L.gas_fill * fmin(0.72, buoy));
                    int32_t diff = ((int32_t)L.gas_fill - (int32_t)R.gas_fill) / 3;
                    int32_t want = lift + (diff > 0 ? diff : 0);
                    int32_t cap  = head_R - (int32_t)R.gas_fill;
                    if ((int32_t)L.gas_fill < cap) cap = (int32_t)L.gas_fill;
                    dg_LR = (want < 0) ? 0 : ((want > cap) ? (cap > 0 ? cap : 0) : want);
                } else if (buoy < -0.08 && R.gas_fill > 0u) {
                    int32_t lift = (R.gas_fill <= 256u) ? (int32_t)R.gas_fill : (int32_t)((double)R.gas_fill * fmin(0.72, -buoy));
                    int32_t diff = ((int32_t)R.gas_fill - (int32_t)L.gas_fill) / 3;
                    int32_t want = lift + (diff > 0 ? diff : 0);
                    int32_t cap  = head_L - (int32_t)L.gas_fill;
                    if ((int32_t)R.gas_fill < cap) cap = (int32_t)R.gas_fill;
                    dg_LR = -((want < 0) ? 0 : ((want > cap) ? (cap > 0 ? cap : 0) : want));
                } else {
                    int32_t diff = (int32_t)L.gas_fill - (int32_t)R.gas_fill;
                    if (diff > 384) {
                        int32_t cap = head_R - (int32_t)R.gas_fill;
                        dg_LR = ((diff / 3) < cap) ? (diff / 3) : (cap > 0 ? cap : 0);
                    } else if (diff < -384) {
                        int32_t cap = head_L - (int32_t)L.gas_fill;
                        int32_t w   = (-diff) / 3;
                        dg_LR = -((w < cap) ? w : (cap > 0 ? cap : 0));
                    }
                }
                if (dg_LR > 0) {
                    uint32_t dg = (uint32_t)dg_LR;
                    L.gas_fill -= dg;
                    R.gas_mat   = m_gas;
                    R.gas_fill += dg;
                    if (dg >= 192u || L.gas_fill == 0u) { *out_moved_L = 1; *out_moved_R = 1; }
                } else if (dg_LR < 0) {
                    uint32_t dg = (uint32_t)(-dg_LR);
                    R.gas_fill -= dg;
                    L.gas_mat   = m_gas;
                    L.gas_fill += dg;
                    if (dg >= 192u || R.gas_fill == 0u) { *out_moved_L = 1; *out_moved_R = 1; }
                }
            }
        }
    }

    cfvm_pack_cell(&L, raw_L);
    cfvm_pack_cell(&R, raw_R);
}

/* Single-Cell Coupled Phase Flips (`sol <-> liq <-> gas` driven by external `temp_dk`) + `ReactionTable`!
 * Preserves `sol_fill + liq_fill + gas_fill` to the exact integer quantum (`Δ = 0`),
 * and reports `out_heat_delta_dk` to feed exothermic/endothermic energy back into the Heat BLAS! */
static inline int cfvm_react_and_phase_cell_c(
    uint32_t* raw_cell,
    int has_temp,
    uint32_t temp_dk,
    const uint32_t* mat_lut_words, /* 7 u32s per mat */
    int num_mats,
    const int32_t* rxn_words,      /* 8 i32s per reaction */
    int num_rxns,
    int32_t* out_heat_delta_dk
) {
    CfvmCell c = cfvm_unpack_cell(raw_cell);
    *out_heat_delta_dk = 0;
    if ((c.sol_fill | c.liq_fill | c.gas_fill) == 0u) return 0;
    int changed = 0;

    /* 1. Data-driven ReactionTable rules (`1:1` mass quanta preserved: `dm_A + dm_B -> 2 * dm` product!) */
    for (int r = 0; r < num_rxns; r++) {
        uint32_t ma = (uint32_t)rxn_words[r * 8 + 0];
        uint32_t pa = (uint32_t)rxn_words[r * 8 + 1];
        uint32_t mb = (uint32_t)rxn_words[r * 8 + 2];
        uint32_t pb = (uint32_t)rxn_words[r * 8 + 3];
        uint32_t pm = (uint32_t)rxn_words[r * 8 + 4];
        uint32_t pp = (uint32_t)rxn_words[r * 8 + 5];
        uint32_t rt = (uint32_t)rxn_words[r * 8 + 6];
        int32_t  hd = rxn_words[r * 8 + 7];

        if (pa == pb) continue;
        if (cfvm_slot_mat(&c, pa) == ma && cfvm_slot_mat(&c, pb) == mb) {
            uint32_t fa = cfvm_slot_fill(&c, pa);
            uint32_t fb = cfvm_slot_fill(&c, pb);
            uint32_t dm = (fa < fb) ? fa : fb;
            if (rt < dm) dm = rt;
            uint32_t cur_pm = cfvm_slot_mat(&c, pp);
            uint32_t cur_pf = cfvm_slot_fill(&c, pp);
            if (dm > 0u && (cur_pf == 0u || cur_pm == pm || pp == pa || pp == pb)) {
                cfvm_sub_slot(&c, pa, dm);
                cfvm_sub_slot(&c, pb, dm);
                cfvm_add_slot(&c, pp, pm, dm * 2u);
                *out_heat_delta_dk += hd;
                changed = 1;
            }
        }
    }

    /* 2. External-Field Thermal Phase Transitions (skipped cleanly if entity has no Heat field!) */
    if (has_temp) {
        /* 2a. Melting (`sol -> liq`) */
        if (c.sol_fill > 0u && (int)c.sol_mat < num_mats) {
            uint32_t tm = mat_lut_words[c.sol_mat * 7u + 5u];
            if (temp_dk > tm + 150u && (c.liq_fill == 0u || c.liq_mat == c.sol_mat)) {
                uint32_t over = temp_dk - tm;
                uint32_t dm   = over * 6u;
                if (dm < 512u) dm = 512u;
                if (dm > 16384u) dm = 16384u;
                if (dm > c.sol_fill) dm = c.sol_fill;
                uint32_t m = c.sol_mat;
                c.sol_fill -= dm;
                c.liq_mat   = m;
                c.liq_fill += dm;
                *out_heat_delta_dk -= (int32_t)(dm >> 6u); /* latent heat absorbed from Heat BLAS */
                changed = 1;
            }
        }
        /* 2b. Freezing (`liq -> sol`) */
        if (c.liq_fill > 0u && (int)c.liq_mat < num_mats) {
            uint32_t tm = mat_lut_words[c.liq_mat * 7u + 5u];
            if (temp_dk + 150u < tm && (c.sol_fill == 0u || c.sol_mat == c.liq_mat)) {
                uint32_t under = tm - temp_dk;
                uint32_t dm    = under * 6u;
                if (dm < 512u) dm = 512u;
                if (dm > 16384u) dm = 16384u;
                if (dm > c.liq_fill) dm = c.liq_fill;
                uint32_t m = c.liq_mat;
                c.liq_fill -= dm;
                c.sol_mat   = m;
                c.sol_fill += dm;
                *out_heat_delta_dk += (int32_t)(dm >> 6u);
                changed = 1;
            }
        }
        /* 2c. Boiling (`liq -> gas`) */
        if (c.liq_fill > 0u && (int)c.liq_mat < num_mats) {
            uint32_t tb = mat_lut_words[c.liq_mat * 7u + 6u];
            if (temp_dk > tb + 150u && (c.gas_fill == 0u || c.gas_mat == c.liq_mat)) {
                uint32_t over = temp_dk - tb;
                uint32_t dm   = over * 4u;
                if (dm < 512u) dm = 512u;
                if (dm > 12000u) dm = 12000u;
                if (dm > c.liq_fill) dm = c.liq_fill;
                uint32_t m = c.liq_mat;
                c.liq_fill -= dm;
                c.gas_mat   = m;
                c.gas_fill += dm;
                *out_heat_delta_dk -= (int32_t)(dm >> 5u);
                changed = 1;
            }
        }
        /* 2d. Condensation (`gas -> liq`) */
        if (c.gas_fill > 0u && (int)c.gas_mat < num_mats) {
            uint32_t tb = mat_lut_words[c.gas_mat * 7u + 6u];
            if (tb > 250u && temp_dk + 250u < tb && (c.liq_fill == 0u || c.liq_mat == c.gas_mat)) {
                uint32_t under = tb - temp_dk;
                uint32_t dm    = under * 3u;
                if (dm < 256u) dm = 256u;
                if (dm > 8192u) dm = 8192u;
                if (dm > c.gas_fill) dm = c.gas_fill;
                uint32_t m = c.gas_mat;
                c.gas_fill -= dm;
                c.liq_mat   = m;
                c.liq_fill += dm;
                *out_heat_delta_dk += (int32_t)(dm >> 5u);
                changed = 1;
            }
        }
    }

    if (changed) {
        cfvm_pack_cell(&c, raw_cell);
    }
    return changed;
}

/* ============================================================================
 * 3D Cut-Cell Continuum Hydrodynamics, 19-Point O(k^4) Isotropic Advection-Diffusion
 * & 27-Tap Partition-of-Unity Trilinear Tent Gather Reintegration (CPU Reference)
 * ============================================================================ */

static inline int cfvm_coord_n(int c, int n, int wall_mode) {
    if (wall_mode != 0) {
        return (c < 0) ? 0 : ((c >= n) ? (n - 1) : c);
    }
    int r = c % n;
    return (r < 0) ? (r + n) : r;
}

static inline int cfvm_idx3(int x, int y, int z, int n) {
    return (z * n + y) * n + x;
}

static inline double cfvm_clampd(double v, double lo, double hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

/* Bake Cut-Cell SDF Porosity (alpha in [0,1]) and 6 Staggered Face Apertures
 * (apertures[idx * 6 + f], f in {0=+X, 1=-X, 2=+Y, 3=-Y, 4=+Z, 5=-Z}) */
static inline void cfvm_bake_cutcells_c(
    int n,
    double cell_h,
    int wall_mode,
    const double* sdf,
    double* alpha_out,
    double* apertures_out
) {
    const double h_safe = (cell_h > 0.5) ? cell_h : 0.5;
    const int tot = n * n * n;
    for (int i = 0; i < tot; i++) {
        alpha_out[i] = cfvm_clampd(0.5 + sdf[i] / h_safe, 0.0, 1.0);
    }
    const int dx[6] = { 1, -1,  0,  0,  0,  0};
    const int dy[6] = { 0,  0,  1, -1,  0,  0};
    const int dz[6] = { 0,  0,  0,  0,  1, -1};
    for (int z = 0; z < n; z++) {
        for (int y = 0; y < n; y++) {
            for (int x = 0; x < n; x++) {
                const int idx = cfvm_idx3(x, y, z, n);
                const double a_me = alpha_out[idx];
                const double s_me = sdf[idx];
                for (int f = 0; f < 6; f++) {
                    const int nx = x + dx[f];
                    const int ny = y + dy[f];
                    const int nz = z + dz[f];
                    double beta = 0.0;
                    if (!(wall_mode != 0 && (nx < 0 || nx >= n || ny < 0 || ny >= n || nz < 0 || nz >= n))) {
                        const int nidx = cfvm_idx3(
                            cfvm_coord_n(nx, n, wall_mode),
                            cfvm_coord_n(ny, n, wall_mode),
                            cfvm_coord_n(nz, n, wall_mode), n);
                        const double a_nb = alpha_out[nidx];
                        if (a_me > 0.01 && a_nb > 0.01) {
                            const double s_face = 0.5 * (s_me + sdf[nidx]);
                            beta = cfvm_clampd(0.5 + s_face / h_safe, 0.0, 1.0);
                        }
                    }
                    apertures_out[idx * 6 + f] = beta;
                }
            }
        }
    }
}

/* 3D Cut-Cell Damped Artificial-Compressibility Navier-Stokes + Thermal Plume
 * + 3D Fedkiw-Stam-Jensen Vorticity Confinement + Rayleigh-Benard Boussinesq Buoyancy */
static inline void cfvm_step_navier_stokes_c(
    int n,
    int wall_mode,
    double dt,
    double visc,
    double vort_k,
    double buoy_k,
    double heat_diff,
    const double* alpha,
    const double* apertures,
    const double* vx_in,
    const double* vy_in,
    const double* vz_in,
    const double* tmp_in,
    const double* p_in,
    double* vx_out,
    double* vy_out,
    double* vz_out,
    double* tmp_out,
    double* p_out
) {
    const double dt_eff     = cfvm_clampd(dt, 0.01, 1.0);
    const double visc_k     = cfvm_clampd(visc, 0.0, 0.16);
    const double kt         = cfvm_clampd(heat_diff, 0.0, 0.16);
    const double adv_s      = 0.16 * dt_eff;
    const double drag_decay = cfvm_clampd(1.0 - (0.008 + visc_k * 0.20) * dt_eff, 0.88, 0.999);

    /* Pass 1: Symplectic Jacobi-Smoothed Artificial-Compressibility Pressure Update (p^{n+1} from div u^n) */
    for (int z = 0; z < n; z++) {
        for (int y = 0; y < n; y++) {
            for (int x = 0; x < n; x++) {
                const int idx  = cfvm_idx3(x, y, z, n);
                const double a = alpha[idx];
                if (a <= 0.01) {
                    p_out[idx] = 0.0;
                    continue;
                }
                const int i_xp = cfvm_idx3(cfvm_coord_n(x + 1, n, wall_mode), y, z, n);
                const int i_xm = cfvm_idx3(cfvm_coord_n(x - 1, n, wall_mode), y, z, n);
                const int i_yp = cfvm_idx3(x, cfvm_coord_n(y + 1, n, wall_mode), z, n);
                const int i_ym = cfvm_idx3(x, cfvm_coord_n(y - 1, n, wall_mode), z, n);
                const int i_zp = cfvm_idx3(x, y, cfvm_coord_n(z + 1, n, wall_mode), n);
                const int i_zm = cfvm_idx3(x, y, cfvm_coord_n(z - 1, n, wall_mode), n);

                const double u_me = vx_in[idx], v_me = vy_in[idx], w_me = vz_in[idx], p_me = p_in[idx];
                const double u_xp = (wall_mode != 0 && x + 1 >= n) ? 0.0 : vx_in[i_xp];
                const double u_xm = (wall_mode != 0 && x - 1 < 0)  ? 0.0 : vx_in[i_xm];
                const double v_yp = (wall_mode != 0 && y + 1 >= n) ? 0.0 : vy_in[i_yp];
                const double v_ym = (wall_mode != 0 && y - 1 < 0)  ? 0.0 : vy_in[i_ym];
                const double w_zp = (wall_mode != 0 && z + 1 >= n) ? 0.0 : vz_in[i_zp];
                const double w_zm = (wall_mode != 0 && z - 1 < 0)  ? 0.0 : vz_in[i_zm];

                const double bxp = apertures[idx * 6 + 0], bxm = apertures[idx * 6 + 1];
                const double byp = apertures[idx * 6 + 2], bym = apertures[idx * 6 + 3];
                const double bzp = apertures[idx * 6 + 4], bzm = apertures[idx * 6 + 5];
                const double cap_inv = 1.0 / ((a > 0.14) ? a : 0.14);

                const double fx_p = bxp * 0.5 * (u_me + u_xp);
                const double fx_m = bxm * 0.5 * (u_xm + u_me);
                const double fy_p = byp * 0.5 * (v_me + v_yp);
                const double fy_m = bym * 0.5 * (v_ym + v_me);
                const double fz_p = bzp * 0.5 * (w_me + w_zp);
                const double fz_m = bzm * 0.5 * (w_zm + w_me);
                const double div_u = ((fx_p - fx_m) + (fy_p - fy_m) + (fz_p - fz_m)) * cap_inv;

                const double p_lap = (bxp * (p_in[i_xp] - p_me) + bxm * (p_in[i_xm] - p_me)
                                    + byp * (p_in[i_yp] - p_me) + bym * (p_in[i_ym] - p_me)
                                    + bzp * (p_in[i_zp] - p_me) + bzm * (p_in[i_zm] - p_me)) * (1.0 / 6.0);
                p_out[idx] = cfvm_clampd((p_me + 0.24 * p_lap - 0.48 * div_u) * 0.992, -4.5, 4.5);
            }
        }
    }

    /* Pass 2: Symplectic Momentum, Thermal Plume, Vorticity Confinement & Buoyancy using p^{n+1} */
    for (int z = 0; z < n; z++) {
        for (int y = 0; y < n; y++) {
            for (int x = 0; x < n; x++) {
                const int idx  = cfvm_idx3(x, y, z, n);
                const double a = alpha[idx];
                if (a <= 0.01) {
                    vx_out[idx]  = 0.0;
                    vy_out[idx]  = 0.0;
                    vz_out[idx]  = 0.0;
                    tmp_out[idx] = 0.0;
                    continue;
                }
                const int i_xp = cfvm_idx3(cfvm_coord_n(x + 1, n, wall_mode), y, z, n);
                const int i_xm = cfvm_idx3(cfvm_coord_n(x - 1, n, wall_mode), y, z, n);
                const int i_yp = cfvm_idx3(x, cfvm_coord_n(y + 1, n, wall_mode), z, n);
                const int i_ym = cfvm_idx3(x, cfvm_coord_n(y - 1, n, wall_mode), z, n);
                const int i_zp = cfvm_idx3(x, y, cfvm_coord_n(z + 1, n, wall_mode), n);
                const int i_zm = cfvm_idx3(x, y, cfvm_coord_n(z - 1, n, wall_mode), n);

                const double u_me = vx_in[idx], v_me = vy_in[idx], w_me = vz_in[idx];
                const double t_me = tmp_in[idx], p_me = p_out[idx];

                const double u_xp = (wall_mode != 0 && x + 1 >= n) ? 0.0 : vx_in[i_xp];
                const double v_xp = vy_in[i_xp], w_xp = vz_in[i_xp], t_xp = tmp_in[i_xp], pr_xp = p_out[i_xp];

                const double u_xm = (wall_mode != 0 && x - 1 < 0) ? 0.0 : vx_in[i_xm];
                const double v_xm = vy_in[i_xm], w_xm = vz_in[i_xm], t_xm = tmp_in[i_xm], pr_xm = p_out[i_xm];

                const double u_yp = vx_in[i_yp];
                const double v_yp = (wall_mode != 0 && y + 1 >= n) ? 0.0 : vy_in[i_yp];
                const double w_yp = vz_in[i_yp], t_yp = tmp_in[i_yp], pr_yp = p_out[i_yp];

                const double u_ym = vx_in[i_ym];
                const double v_ym = (wall_mode != 0 && y - 1 < 0) ? 0.0 : vy_in[i_ym];
                const double w_ym = vz_in[i_ym], t_ym = tmp_in[i_ym], pr_ym = p_out[i_ym];

                const double u_zp = vx_in[i_zp], v_zp = vy_in[i_zp];
                const double w_zp = (wall_mode != 0 && z + 1 >= n) ? 0.0 : vz_in[i_zp];
                const double t_zp = tmp_in[i_zp], pr_zp = p_out[i_zp];

                const double u_zm = vx_in[i_zm], v_zm = vy_in[i_zm];
                const double w_zm = (wall_mode != 0 && z - 1 < 0) ? 0.0 : vz_in[i_zm];
                const double t_zm = tmp_in[i_zm], pr_zm = p_out[i_zm];

                const double bxp = apertures[idx * 6 + 0];
                const double bxm = apertures[idx * 6 + 1];
                const double byp = apertures[idx * 6 + 2];
                const double bym = apertures[idx * 6 + 3];
                const double bzp = apertures[idx * 6 + 4];
                const double bzm = apertures[idx * 6 + 5];

                const double cap_inv = 1.0 / ((a > 0.14) ? a : 0.14);

                const double fx_p = bxp * 0.5 * (u_me + u_xp);
                const double fx_m = bxm * 0.5 * (u_xm + u_me);
                const double fy_p = byp * 0.5 * (v_me + v_yp);
                const double fy_m = bym * 0.5 * (v_ym + v_me);
                const double fz_p = bzp * 0.5 * (w_me + w_zp);
                const double fz_m = bzm * 0.5 * (w_zm + w_me);

                /* 2. Upwind Momentum & Thermal Advection + Aperture-Weighted Viscosity - grad(p) */
                double du = 0.0, dv = 0.0, dw = 0.0;
                const double in_xp = fmax(0.0, -fx_p), in_xm = fmax(0.0, fx_m);
                const double in_yp = fmax(0.0, -fy_p), in_ym = fmax(0.0, fy_m);
                const double in_zp = fmax(0.0, -fz_p), in_zm = fmax(0.0, fz_m);

                du += visc_k * (bxp * (u_xp - u_me) + bxm * (u_xm - u_me))
                    + adv_s  * (in_xp * (u_xp - u_me) + in_xm * (u_xm - u_me))
                    - 0.28   * (bxp * (pr_xp - p_me) - bxm * (pr_xm - p_me));
                dv += visc_k * (bxp * (v_xp - v_me) + bxm * (v_xm - v_me))
                    + adv_s  * (in_xp * (v_xp - v_me) + in_xm * (v_xm - v_me));
                dw += visc_k * (bxp * (w_xp - w_me) + bxm * (w_xm - w_me))
                    + adv_s  * (in_xp * (w_xp - w_me) + in_xm * (w_xm - w_me));

                du += visc_k * (byp * (u_yp - u_me) + bym * (u_ym - u_me))
                    + adv_s  * (in_yp * (u_yp - u_me) + in_ym * (u_ym - u_me));
                dv += visc_k * (byp * (v_yp - v_me) + bym * (v_ym - v_me))
                    + adv_s  * (in_yp * (v_yp - v_me) + in_ym * (v_ym - v_me))
                    - 0.28   * (byp * (pr_yp - p_me) - bym * (pr_ym - p_me));
                dw += visc_k * (byp * (w_yp - w_me) + bym * (w_ym - w_me))
                    + adv_s  * (in_yp * (w_yp - w_me) + in_ym * (w_ym - w_me));

                du += visc_k * (bzp * (u_zp - u_me) + bzm * (u_zm - u_me))
                    + adv_s  * (in_zp * (u_zp - u_me) + in_zm * (u_zm - u_me));
                dv += visc_k * (bzp * (v_zp - v_me) + bzm * (v_zm - v_me))
                    + adv_s  * (in_zp * (v_zp - v_me) + in_zm * (v_zm - v_me));
                dw += visc_k * (bzp * (w_zp - w_me) + bzm * (w_zm - w_me))
                    + adv_s  * (in_zp * (w_zp - w_me) + in_zm * (w_zm - w_me))
                    - 0.28   * (bzp * (pr_zp - p_me) - bzm * (pr_zm - p_me));

                const double d_tmp =
                    kt    * (bxp * (t_xp - t_me) + bxm * (t_xm - t_me)
                           + byp * (t_yp - t_me) + bym * (t_ym - t_me)
                           + bzp * (t_zp - t_me) + bzm * (t_zm - t_me))
                  + adv_s * (in_xp * (t_xp - t_me) + in_xm * (t_xm - t_me)
                           + in_yp * (t_yp - t_me) + in_ym * (t_ym - t_me)
                           + in_zp * (t_zp - t_me) + in_zm * (t_zm - t_me));

                /* 3. 3D Fedkiw-Stam-Jensen Vorticity Confinement */
                double fv_x = 0.0, fv_y = 0.0, fv_z = 0.0;
                if (fabs(vort_k) > 1.0e-5) {
                    const double cx = 0.5 * ((w_yp - w_ym) - (v_zp - v_zm));
                    const double cy = 0.5 * ((u_zp - u_zm) - (w_xp - w_xm));
                    const double cz = 0.5 * ((v_xp - v_xm) - (u_yp - u_ym));

                    const double om_xp = 0.5 * hypot(w_xp - w_me, v_xp - v_me);
                    const double om_xm = 0.5 * hypot(w_me - w_xm, v_me - v_xm);
                    const double om_yp = 0.5 * hypot(w_yp - w_me, u_yp - u_me);
                    const double om_ym = 0.5 * hypot(w_me - w_ym, u_me - u_ym);
                    const double om_zp = 0.5 * hypot(v_zp - v_me, u_zp - u_me);
                    const double om_zm = 0.5 * hypot(v_me - v_zm, u_me - u_zm);

                    const double ex = om_xp - om_xm;
                    const double ey = om_yp - om_ym;
                    const double ez = om_zp - om_zm;
                    const double el = sqrt(ex * ex + ey * ey + ez * ez);
                    if (el > 1.0e-5) {
                        const double nx = ex / el, ny = ey / el, nz = ez / el;
                        const double sc = vort_k * 0.095 * a * dt_eff;
                        fv_x = (ny * cz - nz * cy) * sc;
                        fv_y = (nz * cx - nx * cz) * sc;
                        fv_z = (nx * cy - ny * cx) * sc;
                    }
                }

                double un = (u_me + du * cap_inv + fv_x) * drag_decay;
                double vn = (v_me + dv * cap_inv + fv_y) * drag_decay;
                double wn = (w_me + dw * cap_inv + fv_z) * drag_decay;
                double tn = cfvm_clampd((t_me + d_tmp * cap_inv) * 0.992, 0.0, 4.0);

                /* 4. Rayleigh-Benard Boussinesq Vertical Buoyancy */
                if (fabs(buoy_k) > 1.0e-6) {
                    vn += buoy_k * tn * (0.052 * dt_eff);
                }

                /* 5. Zero Normal Wall Penetration into Closed Cut-Cell Faces */
                if (bxm <= 0.02 && un < 0.0) un = 0.0;
                if (bxp <= 0.02 && un > 0.0) un = 0.0;
                if (bym <= 0.02 && vn < 0.0) vn = 0.0;
                if (byp <= 0.02 && vn > 0.0) vn = 0.0;
                if (bzm <= 0.02 && wn < 0.0) wn = 0.0;
                if (bzp <= 0.02 && wn > 0.0) wn = 0.0;

                const double vmag = sqrt(un * un + vn * vn + wn * wn);
                if (vmag > 1.75) {
                    const double s = 1.75 / vmag;
                    un *= s; vn *= s; wn *= s;
                }

                vx_out[idx]  = un;
                vy_out[idx]  = vn;
                vz_out[idx]  = wn;
                tmp_out[idx] = tn;
            }
        }
    }
}

/* 19-Point O(k^4)-Isotropic Convex Diffusion (1/12 faces + 1/24 edges away from walls)
 * + Cut-Cell Zero-Seepage Aperture-Weighted Neumann Advection-Diffusion */
static inline void cfvm_step_advection_diffusion_c(
    int n,
    double cell_h,
    int wall_mode,
    double dt,
    double diff_rate,
    double adv_scale,
    double decay,
    const double* sdf,
    const double* alpha,
    const double* apertures,
    const double* vx,
    const double* vy,
    const double* vz,
    const double* c_in,
    double* c_out
) {
    const double a_diff = cfvm_clampd(diff_rate, 0.0, 0.90);
    const double dec    = cfvm_clampd(decay, 0.0, 1.0);
    const double h_safe = (cell_h > 0.5) ? cell_h : 0.5;
    const int ex_off[12] = { 1, 1,-1,-1,  1, 1,-1,-1,  0, 0, 0, 0};
    const int ey_off[12] = { 1,-1, 1,-1,  0, 0, 0, 0,  1, 1,-1,-1};
    const int ez_off[12] = { 0, 0, 0, 0,  1,-1, 1,-1,  1,-1, 1,-1};

    for (int z = 0; z < n; z++) {
        for (int y = 0; y < n; y++) {
            for (int x = 0; x < n; x++) {
                const int idx = cfvm_idx3(x, y, z, n);
                const double a = alpha[idx];
                if (a <= 0.01) {
                    c_out[idx] = 0.0;
                    continue;
                }
                const double c0  = c_in[idx];
                const double cxp = c_in[cfvm_idx3(cfvm_coord_n(x + 1, n, wall_mode), y, z, n)];
                const double cxm = c_in[cfvm_idx3(cfvm_coord_n(x - 1, n, wall_mode), y, z, n)];
                const double cyp = c_in[cfvm_idx3(x, cfvm_coord_n(y + 1, n, wall_mode), z, n)];
                const double cym = c_in[cfvm_idx3(x, cfvm_coord_n(y - 1, n, wall_mode), z, n)];
                const double czp = c_in[cfvm_idx3(x, y, cfvm_coord_n(z + 1, n, wall_mode), n)];
                const double czm = c_in[cfvm_idx3(x, y, cfvm_coord_n(z - 1, n, wall_mode), n)];

                const double bxp = apertures[idx * 6 + 0];
                const double bxm = apertures[idx * 6 + 1];
                const double byp = apertures[idx * 6 + 2];
                const double bym = apertures[idx * 6 + 3];
                const double bzp = apertures[idx * 6 + 4];
                const double bzm = apertures[idx * 6 + 5];

                /* Verify all 6 faces and 12 edges are fully open before applying 19-point isotropic stencil */
                bool full_open = (sdf[idx] > 1.8 * h_safe)
                              && (bxp > 0.999 && bxm > 0.999 && byp > 0.999
                               && bym > 0.999 && bzp > 0.999 && bzm > 0.999);
                if (full_open) {
                    for (int e = 0; e < 12; e++) {
                        const int nx = x + ex_off[e], ny = y + ey_off[e], nz = z + ez_off[e];
                        if (wall_mode != 0 && (nx < 0 || nx >= n || ny < 0 || ny >= n || nz < 0 || nz >= n)) {
                            full_open = false;
                            break;
                        }
                        const int eidx = cfvm_idx3(
                            cfvm_coord_n(nx, n, wall_mode),
                            cfvm_coord_n(ny, n, wall_mode),
                            cfvm_coord_n(nz, n, wall_mode), n);
                        if (alpha[eidx] < 0.999) {
                            full_open = false;
                            break;
                        }
                    }
                }

                double d_diff = 0.0;
                if (full_open) {
                    double e_sum = 0.0;
                    for (int e = 0; e < 12; e++) {
                        const int eidx = cfvm_idx3(
                            cfvm_coord_n(x + ex_off[e], n, wall_mode),
                            cfvm_coord_n(y + ey_off[e], n, wall_mode),
                            cfvm_coord_n(z + ez_off[e], n, wall_mode), n);
                        e_sum += c_in[eidx];
                    }
                    const double f_sum = cxp + cxm + cyp + cym + czp + czm;
                    const double c_iso = f_sum * (1.0 / 12.0) + e_sum * (1.0 / 24.0);
                    d_diff = c_iso - c0;
                } else {
                    d_diff = (bxp * (cxp - c0) + bxm * (cxm - c0)
                            + byp * (cyp - c0) + bym * (cym - c0)
                            + bzp * (czp - c0) + bzm * (czm - c0)) / (6.0 * ((a > 0.20) ? a : 0.20));
                }

                double cn = c0 + a_diff * d_diff;

                if (adv_scale > 0.0) {
                    const double k_adv = (dt / h_safe) * adv_scale;
                    const double ux = cfvm_clampd(vx[idx] * k_adv, -0.28, 0.28);
                    const double uy = cfvm_clampd(vy[idx] * k_adv, -0.28, 0.28);
                    const double uz = cfvm_clampd(vz[idx] * k_adv, -0.28, 0.28);
                    const double ax = (ux >= 0.0) ? (bxm * ux * (cxm - c0)) : (bxp * (-ux) * (cxp - c0));
                    const double ay = (uy >= 0.0) ? (bym * uy * (cym - c0)) : (byp * (-uy) * (cyp - c0));
                    const double az = (uz >= 0.0) ? (bzm * uz * (czm - c0)) : (bzp * (-uz) * (czp - c0));
                    cn += (ax + ay + az) / ((a > 0.22) ? a : 0.22);
                }

                cn *= dec;
                if (cn < 0.0) cn = 0.0;
                c_out[idx] = cn;
            }
        }
    }
}

/* Helper: deterministic per-source displacement clamp ensuring 100% of trilinear tent weights
 * land strictly inside open fluid cells (alpha > 0.01) & inside domain walls -> 0.000% mass drift! */
static inline void cfvm_clamped_source_disp(
    int sx, int sy, int sz,
    int n,
    double cell_h,
    int wall_mode,
    double dt,
    const double* sdf,
    const double* alpha,
    const double* vx,
    const double* vy,
    const double* vz,
    double* out_dx,
    double* out_dy,
    double* out_dz
) {
    const int sidx = cfvm_idx3(sx, sy, sz, n);
    if (alpha[sidx] <= 0.01) {
        *out_dx = 0.0; *out_dy = 0.0; *out_dz = 0.0;
        return;
    }
    const double inv_h = 1.0 / ((cell_h > 1.0e-6) ? cell_h : 1.0);
    double dx = vx[sidx] * dt * inv_h;
    double dy = vy[sidx] * dt * inv_h;
    double dz = vz[sidx] * dt * inv_h;

    double dl = sqrt(dx * dx + dy * dy + dz * dz);
    if (dl > 0.88) {
        const double sc = 0.88 / dl;
        dx *= sc; dy *= sc; dz *= sc;
    }
    if (wall_mode != 0) {
        if (sx == 0     && dx < 0.0) dx = 0.0;
        if (sx == n - 1 && dx > 0.0) dx = 0.0;
        if (sy == 0     && dy < 0.0) dy = 0.0;
        if (sy == n - 1 && dy > 0.0) dy = 0.0;
        if (sz == 0     && dz < 0.0) dz = 0.0;
        if (sz == n - 1 && dz > 0.0) dz = 0.0;
    }

    /* Curved SDF tangential slip when approaching solid obstacle */
    const double sd0 = sdf[sidx] * inv_h;
    if (sd0 < 2.2) {
        const double s_xp = sdf[cfvm_idx3(cfvm_coord_n(sx + 1, n, wall_mode), sy, sz, n)] * inv_h;
        const double s_xm = sdf[cfvm_idx3(cfvm_coord_n(sx - 1, n, wall_mode), sy, sz, n)] * inv_h;
        const double s_yp = sdf[cfvm_idx3(sx, cfvm_coord_n(sy + 1, n, wall_mode), sz, n)] * inv_h;
        const double s_ym = sdf[cfvm_idx3(sx, cfvm_coord_n(sy - 1, n, wall_mode), sz, n)] * inv_h;
        const double s_zp = sdf[cfvm_idx3(sx, sy, cfvm_coord_n(sz + 1, n, wall_mode), n)] * inv_h;
        const double s_zm = sdf[cfvm_idx3(sx, sy, cfvm_coord_n(sz - 1, n, wall_mode), n)] * inv_h;
        const double gx = 0.5 * (s_xp - s_xm);
        const double gy = 0.5 * (s_yp - s_ym);
        const double gz = 0.5 * (s_zp - s_zm);
        const double sd_est = sd0 + gx * dx + gy * dy + gz * dz;
        if (sd_est <= 0.65) {
            const double gl = sqrt(gx * gx + gy * gy + gz * gz);
            if (gl > 1.0e-8) {
                const double nx = gx / gl, ny = gy / gl, nz = gz / gl;
                const double into = dx * nx + dy * ny + dz * nz;
                if (into < 0.0) {
                    dx -= nx * into;
                    dy -= ny * into;
                    dz -= nz * into;
                }
            }
            const double dl2 = sqrt(dx * dx + dy * dy + dz * dz);
            if (dl2 > 0.88) {
                const double sc2 = 0.88 / dl2;
                dx *= sc2; dy *= sc2; dz *= sc2;
            }
            if (wall_mode != 0) {
                if (sx == 0     && dx < 0.0) dx = 0.0;
                if (sx == n - 1 && dx > 0.0) dx = 0.0;
                if (sy == 0     && dy < 0.0) dy = 0.0;
                if (sy == n - 1 && dy > 0.0) dy = 0.0;
                if (sz == 0     && dz < 0.0) dz = 0.0;
                if (sz == n - 1 && dz > 0.0) dz = 0.0;
            }
        }
    }

    /* Exact face & corner target open-cell frontier guard: guarantees sum_{x in open} W(x; s) == 1.0! */
    if (dx > 0.0 && alpha[cfvm_idx3(cfvm_coord_n(sx + 1, n, wall_mode), sy, sz, n)] <= 0.01) dx = 0.0;
    if (dx < 0.0 && alpha[cfvm_idx3(cfvm_coord_n(sx - 1, n, wall_mode), sy, sz, n)] <= 0.01) dx = 0.0;
    if (dy > 0.0 && alpha[cfvm_idx3(sx, cfvm_coord_n(sy + 1, n, wall_mode), sz, n)] <= 0.01) dy = 0.0;
    if (dy < 0.0 && alpha[cfvm_idx3(sx, cfvm_coord_n(sy - 1, n, wall_mode), sz, n)] <= 0.01) dy = 0.0;
    if (dz > 0.0 && alpha[cfvm_idx3(sx, sy, cfvm_coord_n(sz + 1, n, wall_mode), n)] <= 0.01) dz = 0.0;
    if (dz < 0.0 && alpha[cfvm_idx3(sx, sy, cfvm_coord_n(sz - 1, n, wall_mode), n)] <= 0.01) dz = 0.0;

    const int sgx = (dx > 0.0) ? 1 : ((dx < 0.0) ? -1 : 0);
    const int sgy = (dy > 0.0) ? 1 : ((dy < 0.0) ? -1 : 0);
    const int sgz = (dz > 0.0) ? 1 : ((dz < 0.0) ? -1 : 0);
    for (int kz = 0; kz <= 1; kz++) {
        const int oz = kz * sgz;
        if (kz == 1 && oz == 0) continue;
        for (int ky = 0; ky <= 1; ky++) {
            const int oy = ky * sgy;
            if (ky == 1 && oy == 0) continue;
            for (int kx = 0; kx <= 1; kx++) {
                const int ox = kx * sgx;
                if (kx == 1 && ox == 0) continue;
                if (ox == 0 && oy == 0 && oz == 0) continue;
                const int tx = cfvm_coord_n(sx + ox, n, wall_mode);
                const int ty = cfvm_coord_n(sy + oy, n, wall_mode);
                const int tz = cfvm_coord_n(sz + oz, n, wall_mode);
                if (alpha[cfvm_idx3(tx, ty, tz, n)] <= 0.01) {
                    *out_dx = 0.0; *out_dy = 0.0; *out_dz = 0.0;
                    return;
                }
            }
        }
    }
    *out_dx = dx;
    *out_dy = dy;
    *out_dz = dz;
}

/* 27-Tap Partition-of-Unity Trilinear Tent Gather Reintegration (0.000% Mass Drift!) */
static inline void cfvm_step_tent_gather_c(
    int n,
    double cell_h,
    int wall_mode,
    double dt,
    const double* sdf,
    const double* alpha,
    const double* vx,
    const double* vy,
    const double* vz,
    const double* m_in,
    double* disp_x_scratch,
    double* disp_y_scratch,
    double* disp_z_scratch,
    double* m_out
) {
    /* Pass 1: Precompute clamped sub-voxel displacements d(s) for all source cells */
    for (int sz = 0; sz < n; sz++) {
        for (int sy = 0; sy < n; sy++) {
            for (int sx = 0; sx < n; sx++) {
                const int sidx = cfvm_idx3(sx, sy, sz, n);
                cfvm_clamped_source_disp(
                    sx, sy, sz, n, cell_h, wall_mode, dt,
                    sdf, alpha, vx, vy, vz,
                    &disp_x_scratch[sidx], &disp_y_scratch[sidx], &disp_z_scratch[sidx]);
            }
        }
    }

    /* Pass 2: Race-free 27-neighbor trilinear tent gather at every open target cell x */
    for (int z = 0; z < n; z++) {
        for (int y = 0; y < n; y++) {
            for (int x = 0; x < n; x++) {
                const int idx = cfvm_idx3(x, y, z, n);
                if (alpha[idx] <= 0.01) {
                    m_out[idx] = 0.0;
                    continue;
                }
                double acc = 0.0;
                for (int oz = -1; oz <= 1; oz++) {
                    const int raw_sz = z + oz;
                    if (wall_mode != 0 && (raw_sz < 0 || raw_sz >= n)) continue;
                    const int sz = cfvm_coord_n(raw_sz, n, wall_mode);
                    const double foz = (double)oz;
                    for (int oy = -1; oy <= 1; oy++) {
                        const int raw_sy = y + oy;
                        if (wall_mode != 0 && (raw_sy < 0 || raw_sy >= n)) continue;
                        const int sy = cfvm_coord_n(raw_sy, n, wall_mode);
                        const double foy = (double)oy;
                        for (int ox = -1; ox <= 1; ox++) {
                            const int raw_sx = x + ox;
                            if (wall_mode != 0 && (raw_sx < 0 || raw_sx >= n)) continue;
                            const int sx = cfvm_coord_n(raw_sx, n, wall_mode);
                            const int sidx = cfvm_idx3(sx, sy, sz, n);
                            const double ms = m_in[sidx];
                            if (ms == 0.0 || alpha[sidx] <= 0.01) continue;
                            const double fox = (double)ox;
                            const double wx = fmax(0.0, 1.0 - fabs(fox + disp_x_scratch[sidx]));
                            const double wy = fmax(0.0, 1.0 - fabs(foy + disp_y_scratch[sidx]));
                            const double wz = fmax(0.0, 1.0 - fabs(foz + disp_z_scratch[sidx]));
                            acc += ms * (wx * wy * wz);
                        }
                    }
                }
                m_out[idx] = acc;
            }
        }
    }
}

static inline double cfvm_rms_divergence_c(
    int n,
    int wall_mode,
    const double* alpha,
    const double* apertures,
    const double* vx,
    const double* vy,
    const double* vz
) {
    double sum_sq = 0.0;
    int cnt = 0;
    for (int z = 0; z < n; z++) {
        for (int y = 0; y < n; y++) {
            for (int x = 0; x < n; x++) {
                const int idx = cfvm_idx3(x, y, z, n);
                const double a = alpha[idx];
                if (a <= 0.01) continue;
                const int i_xp = cfvm_idx3(cfvm_coord_n(x + 1, n, wall_mode), y, z, n);
                const int i_xm = cfvm_idx3(cfvm_coord_n(x - 1, n, wall_mode), y, z, n);
                const int i_yp = cfvm_idx3(x, cfvm_coord_n(y + 1, n, wall_mode), z, n);
                const int i_ym = cfvm_idx3(x, cfvm_coord_n(y - 1, n, wall_mode), z, n);
                const int i_zp = cfvm_idx3(x, y, cfvm_coord_n(z + 1, n, wall_mode), n);
                const int i_zm = cfvm_idx3(x, y, cfvm_coord_n(z - 1, n, wall_mode), n);

                const double u_xp = (wall_mode != 0 && x + 1 >= n) ? 0.0 : vx[i_xp];
                const double u_xm = (wall_mode != 0 && x - 1 < 0)  ? 0.0 : vx[i_xm];
                const double v_yp = (wall_mode != 0 && y + 1 >= n) ? 0.0 : vy[i_yp];
                const double v_ym = (wall_mode != 0 && y - 1 < 0)  ? 0.0 : vy[i_ym];
                const double w_zp = (wall_mode != 0 && z + 1 >= n) ? 0.0 : vz[i_zp];
                const double w_zm = (wall_mode != 0 && z - 1 < 0)  ? 0.0 : vz[i_zm];

                const double fx_p = apertures[idx * 6 + 0] * 0.5 * (vx[idx] + u_xp);
                const double fx_m = apertures[idx * 6 + 1] * 0.5 * (u_xm + vx[idx]);
                const double fy_p = apertures[idx * 6 + 2] * 0.5 * (vy[idx] + v_yp);
                const double fy_m = apertures[idx * 6 + 3] * 0.5 * (v_ym + vy[idx]);
                const double fz_p = apertures[idx * 6 + 4] * 0.5 * (vz[idx] + w_zp);
                const double fz_m = apertures[idx * 6 + 5] * 0.5 * (w_zm + vz[idx]);
                const double cap_inv = 1.0 / ((a > 0.14) ? a : 0.14);
                const double div_u = ((fx_p - fx_m) + (fy_p - fy_m) + (fz_p - fz_m)) * cap_inv;
                sum_sq += div_u * div_u;
                cnt++;
            }
        }
    }
    return (cnt > 0) ? sqrt(sum_sq / (double)cnt) : 0.0;
}

static inline double cfvm_max_vorticity_c(
    int n,
    int wall_mode,
    const double* alpha,
    const double* vx,
    const double* vy,
    const double* vz
) {
    double max_om = 0.0;
    for (int z = 0; z < n; z++) {
        for (int y = 0; y < n; y++) {
            for (int x = 0; x < n; x++) {
                const int idx = cfvm_idx3(x, y, z, n);
                if (alpha[idx] <= 0.01) continue;
                const int i_xp = cfvm_idx3(cfvm_coord_n(x + 1, n, wall_mode), y, z, n);
                const int i_xm = cfvm_idx3(cfvm_coord_n(x - 1, n, wall_mode), y, z, n);
                const int i_yp = cfvm_idx3(x, cfvm_coord_n(y + 1, n, wall_mode), z, n);
                const int i_ym = cfvm_idx3(x, cfvm_coord_n(y - 1, n, wall_mode), z, n);
                const int i_zp = cfvm_idx3(x, y, cfvm_coord_n(z + 1, n, wall_mode), n);
                const int i_zm = cfvm_idx3(x, y, cfvm_coord_n(z - 1, n, wall_mode), n);
                const double cx = 0.5 * ((vz[i_yp] - vz[i_ym]) - (vy[i_zp] - vy[i_zm]));
                const double cy = 0.5 * ((vx[i_zp] - vx[i_zm]) - (vz[i_xp] - vz[i_xm]));
                const double cz = 0.5 * ((vy[i_xp] - vy[i_xm]) - (vx[i_yp] - vx[i_ym]));
                const double om = sqrt(cx * cx + cy * cy + cz * cz);
                if (om > max_om) max_om = om;
            }
        }
    }
    return max_om;
}

#endif /* CARP_FVM_BITS_H */
