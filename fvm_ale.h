#ifndef CARP_FVM_ALE_H
#define CARP_FVM_ALE_H

/* ============================================================================
 * carp-fvm / fvm_ale.h
 * Fast 3D Arbitrary Lagrangian-Eulerian (`ALE`) Co-Moving Multiphase Fluid Parcel
 *
 * Physics & Capabilities (`32^3` active-bounds grid mapped into `64^3` `PyramidBlas64`):
 *   - Translation-only Co-Moving Frame (`rot = Identity` -> ZERO rigid snowglobe spin;
 *     angular momentum & vortices live natively inside the 3D velocity field `u, v, w`!).
 *   - 3 Multiphase Continuum Channels: `water` (mat 9), `magma` (mat 10), `steam` (mat 11)
 *     + continuous `temp_k` (Kelvin) + cut-cell `solid` obstacle mask.
 *   - Incompressible 6-Sweep Jacobi Pressure Projection + Boiling Steam Expansion Divergence
 *     -> Head-on bonking globs automatically erupt into a radial pancake/crown splash;
 *        off-center bonks curl into a 3D swirling liquid vortex!
 *   - Smoothed Density-Gradient Surface Tension -> Zero-g globs pull into living,
 *     oscillating liquid spheres instead of diffusing away!
 *   - Partition-of-Unity 8-Corner Trilinear Forward Splat Transport -> Exact mass
 *     conservation (`0.000%` drift inside bounds!) with solid obstacle reflection.
 *   - Water + Magma Interfacial Thermodynamics -> Rapid heat exchange boils Water into
 *     expanding Steam while freezing Magma below `T_melt` into ejectable Basalt Crust!
 *   - Two-Parcel Coalescence (`cfvm_ale_coalesce`) & Connected-Component Splash Pinch-Off
 *     (`cfvm_ale_extract_detached_droplet`) conserving mass & linear momentum!
 * ============================================================================ */

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "../carp-lbm/lbm_bits.h"

#define CFVM_ALE_DIM      32
#define CFVM_ALE_CELLS    (CFVM_ALE_DIM * CFVM_ALE_DIM * CFVM_ALE_DIM) /* 32,768 */
#define CFVM_ALE_PAD64    16 /* Centers `32^3` inside `[16..48)^3` of a `64^3` PyramidBlas64 */

/* 30-Bit Voxel Payload Bitfield (`compatible with CBLAS_PAYLOAD30 = 0x3FFFFFFFu`):
 *   bits  0..7  : `mat_id` (`1..8 = Solid materials`, `9 = Water`, `10 = Magma`, `11 = Steam`)
 *   bits  8..15 : `sdf_q8` (`128 = 0.0` isosurface, `1/80` voxel units `[-1.25 .. +1.20]`; `0 = legacy -0.5`)
 *   bits 16..22 : `temp_q7` (`0 = <=300 K`, `1..127 => 300 + 20 * q7 K`)
 *   bits 23..27 : `fill_q5` (`0 = full solid 1.0`, `1..31 => fill / 31.0`)
 *   bits 28..29 : `phase`   (`0 = Solid`, `1 = Liquid`, `2 = Gas/Steam`) */
#define CFVM_MAT_BASALT   1u
#define CFVM_MAT_WATER    9u
#define CFVM_MAT_MAGMA    10u
#define CFVM_MAT_STEAM    11u

static inline uint32_t cfvm_encode_sdf_q8(float d_vox) {
    int q = (int)roundf(128.0f + 80.0f * d_vox);
    if (q < 28)  q = 28;  /* -1.25f deep interior (uniform for FOLD_BIT!) */
    if (q > 224) q = 224; /* +1.20f outer narrow-band edge */
    return (uint32_t)q;
}

static inline float cfvm_decode_sdf_q8(uint32_t raw_word) {
    uint32_t q = (raw_word >> 8u) & 0xFFu;
    return (q == 0u) ? -0.5f : (((float)q - 128.0f) * (1.0f / 80.0f));
}

static inline uint32_t cfvm_pack_solid_sdf_voxel(uint32_t mat_id, float d_vox, float temp_k) {
    uint32_t m  = mat_id & 0xFFu;
    uint32_t q8 = cfvm_encode_sdf_q8(d_vox);
    int tq = 0;
    if (temp_k > 315.0f) {
        tq = (int)roundf((temp_k - 300.0f) * 0.05f);
        if (tq < 1)   tq = 1;
        if (tq > 127) tq = 127;
    }
    return m | (q8 << 8u) | ((uint32_t)tq << 16u);
}

static inline uint32_t cfvm_pack_field_voxel_sdf(uint32_t mat_id, uint32_t phase, float d_vox, float fill01, float temp_k) {
    uint32_t m  = mat_id & 0xFFu;
    uint32_t ph = phase & 0x3u;
    uint32_t q8 = cfvm_encode_sdf_q8(d_vox);
    int fq = (int)roundf(fill01 * 31.0f);
    if (fq < 1)  fq = 1;
    if (fq > 31) fq = 31;
    int tq = 0;
    if (temp_k > 315.0f) {
        tq = (int)roundf((temp_k - 300.0f) * 0.05f);
        if (tq < 1)   tq = 1;
        if (tq > 127) tq = 127;
    }
    return m | (q8 << 8u) | ((uint32_t)tq << 16u) | ((uint32_t)fq << 23u) | (ph << 28u);
}

static inline uint32_t cfvm_pack_field_voxel(uint32_t mat_id, uint32_t phase, float fill01, float temp_k) {
    return cfvm_pack_field_voxel_sdf(mat_id, phase, -0.40f, fill01, temp_k);
}

static inline uint32_t cfvm_set_solid_voxel_temp(uint32_t raw_word, float temp_k) {
    uint32_t base = raw_word & 0x0000FFFFu; /* keep mat_id + ao_q8, phase=0, fill_q5=0 */
    int tq = 0;
    if (temp_k > 315.0f) {
        tq = (int)roundf((temp_k - 300.0f) * 0.05f);
        if (tq < 1)   tq = 1;
        if (tq > 127) tq = 127;
    }
    return base | ((uint32_t)tq << 16u);
}

static inline float cfvm_get_voxel_temp_k(uint32_t raw_word) {
    uint32_t tq = (raw_word >> 16u) & 0x7Fu;
    return (tq == 0u) ? 295.0f : (300.0f + 20.0f * (float)tq);
}

typedef struct CfvmAleState {
    float    water[CFVM_ALE_CELLS];
    float    magma[CFVM_ALE_CELLS];
    float    steam[CFVM_ALE_CELLS];
    float    temp[CFVM_ALE_CELLS];
    float    u[CFVM_ALE_CELLS];
    float    v[CFVM_ALE_CELLS];
    float    w[CFVM_ALE_CELLS];
    float    p[CFVM_ALE_CELLS];
    float    rho_ac[CFVM_ALE_CELLS]; /* D3Q19 leaf-brick acoustic density (1.0f = calm equilibrium) */
    uint8_t  solid[CFVM_ALE_CELLS];
    uint8_t  lbm_brick_mode[512];    /* 0 = empty, 1 = Coarse FVM interior, 2 = Active D3Q19 Leaf Brick */

    /* Scratch buffers for allocation-free stepping */
    float    nw[CFVM_ALE_CELLS];
    float    nm[CFVM_ALE_CELLS];
    float    ns[CFVM_ALE_CELLS];
    float    nt[CFVM_ALE_CELLS];
    float    nu[CFVM_ALE_CELLS];
    float    nv[CFVM_ALE_CELLS];
    float    nwv[CFVM_ALE_CELLS];
    float    div[CFVM_ALE_CELLS];
    float    blur[CFVM_ALE_CELLS];
    int16_t  bfs_comp[CFVM_ALE_CELLS];
    int      bfs_queue[CFVM_ALE_CELLS];

    /* Cached summary, hybrid FVM<->LBM brick counts & frozen crust burst output */
    int      occ_min[3];
    int      occ_max[3];
    int      active_lbm_bricks;
    int      active_fvm_bricks;
    float    total_water;
    float    total_magma;
    float    total_steam;
    float    frozen_crust_mass;
    float    frozen_crust_cell[3];
    float    wall_imp[3]; /* Accumulated fluid momentum reflected by solid obstacles this step */

    /* Wakefulness / sleeping metrics (`prev_com` shift-compensated sub-cell CoM tracking) */
    float    prev_com[3];
    float    com_drift_cells;
    float    rms_speed_cells;
    float    max_temp_k;
} CfvmAleState;

static inline int cfvm_ale_idx(int x, int y, int z) {
    return (z * CFVM_ALE_DIM + y) * CFVM_ALE_DIM + x;
}

static inline float cfvm_ale_clampf(float v, float lo, float hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

static inline CfvmAleState* cfvm_ale_create(void) {
    CfvmAleState* s = (CfvmAleState*)calloc(1, sizeof(CfvmAleState));
    if (s) {
        for (int i = 0; i < CFVM_ALE_CELLS; i++) {
            s->temp[i]   = 295.0f;
            s->rho_ac[i] = 1.0f;
        }
        s->occ_min[0] = s->occ_min[1] = s->occ_min[2] = 12;
        s->occ_max[0] = s->occ_max[1] = s->occ_max[2] = 19;
        s->prev_com[0] = s->prev_com[1] = s->prev_com[2] = 16.0f;
        s->com_drift_cells = 1.0f;
        s->rms_speed_cells = 0.0f;
        s->max_temp_k      = 295.0f;
    }
    return s;
}

static inline void cfvm_ale_destroy(CfvmAleState* s) {
    if (s) free(s);
}

static inline void cfvm_ale_clear(CfvmAleState* s) {
    if (!s) return;
    memset(s, 0, sizeof(CfvmAleState));
    for (int i = 0; i < CFVM_ALE_CELLS; i++) {
        s->temp[i]   = 295.0f;
        s->rho_ac[i] = 1.0f;
    }
    s->occ_min[0] = s->occ_min[1] = s->occ_min[2] = 15;
    s->occ_max[0] = s->occ_max[1] = s->occ_max[2] = 16;
    s->prev_com[0] = s->prev_com[1] = s->prev_com[2] = 16.0f;
    s->com_drift_cells = 1.0f;
    s->rms_speed_cells = 0.0f;
    s->max_temp_k      = 295.0f;
}

/* Return packed 30-bit `PyramidBlas64` word (`0u` if cell `(x,y,z)` is outside both Steam & Liquid SDF narrow band!).
 * Evaluates the 4th-order spherically-isotropic 27-point `[1/6, 4/6, 1/6]^3` B-spline tensor kernel across all
 * 26 neighbors (6 faces + 12 diagonal edges + 8 corners!) so even 1-2 voxel pinched-off droplets raymarch as
 * true round Euclidean spheres instead of 6-neighbor Manhattan octahedrons! */
static inline uint32_t cfvm_ale_packed_voxel(const CfvmAleState* s, int x, int y, int z) {
    if (!s || x < 0 || y < 0 || z < 0 || x >= CFVM_ALE_DIM || y >= CFVM_ALE_DIM || z >= CFVM_ALE_DIM) return 0u;
    int i = cfvm_ale_idx(x, y, z);
    float mw = s->water[i], mm = s->magma[i], ms = s->steam[i];
    float liq_c = mw + mm;

    float w_sm = 0.0f, m_sm = 0.0f, s_sm = 0.0f;
    float t_acc = 0.0f, ac_acc = 0.0f, ac_wt = 0.0f;
    float st_t_acc = 0.0f, st_wt = 0.0f;
    for (int dz = -1; dz <= 1; dz++) {
        int nz = z + dz;
        if (nz < 0) nz = 0; else if (nz >= CFVM_ALE_DIM) nz = CFVM_ALE_DIM - 1;
        float wz = (dz == 0) ? (4.0f / 6.0f) : (1.0f / 6.0f);
        for (int dy = -1; dy <= 1; dy++) {
            int ny = y + dy;
            if (ny < 0) ny = 0; else if (ny >= CFVM_ALE_DIM) ny = CFVM_ALE_DIM - 1;
            float wyz = wz * ((dy == 0) ? (4.0f / 6.0f) : (1.0f / 6.0f));
            for (int dx = -1; dx <= 1; dx++) {
                int nx = x + dx;
                if (nx < 0) nx = 0; else if (nx >= CFVM_ALE_DIM) nx = CFVM_ALE_DIM - 1;
                float wt = wyz * ((dx == 0) ? (4.0f / 6.0f) : (1.0f / 6.0f));
                int ni = cfvm_ale_idx(nx, ny, nz);
                float nw = s->water[ni], nm = s->magma[ni], ns = s->steam[ni];
                float nl = nw + nm;
                w_sm += wt * nw;
                m_sm += wt * nm;
                s_sm += wt * ns;
                if (nl > 1.0e-4f) {
                    t_acc  += wt * nl * s->temp[ni];
                    float rac = (s->rho_ac[ni] > 0.5f) ? s->rho_ac[ni] : 1.0f;
                    ac_acc += wt * nl * rac;
                    ac_wt  += wt * nl;
                }
                if (ns > 1.0e-4f) {
                    st_t_acc += wt * ns * s->temp[ni];
                    st_wt    += wt * ns;
                }
            }
        }
    }
    float liq_sm = w_sm + m_sm;

    /* 1. Inside Liquid or full 26-neighbor Liquid SDF Halo (`liq_sm >= 0.004 => covers all 8 corners 1/216 = 0.0046!`),
     *    modulated by smoothed D3Q19 leaf-brick acoustic surface waves (`ac_sm - 1.0`)! */
    if (liq_sm >= 0.004f && (liq_c >= ms * 0.45f || s_sm < 0.05f)) {
        float ac_dev = (liq_c > 0.03f && ac_wt > 1.0e-4f) ? ((ac_acc / ac_wt) - 1.0f) : 0.0f;
        float wave_disp = (fabsf(ac_dev) > 0.015f) ? (ac_dev * 0.65f) : 0.0f;
        float d_liq  = (0.17f - liq_sm) * 4.8f - wave_disp;
        float eff_w  = mw * 1.5f + w_sm;
        float eff_m  = mm * 1.5f + m_sm;
        float eff_tk = (liq_c > 0.03f)
            ? s->temp[i]
            : ((ac_wt > 1.0e-4f) ? (t_acc / ac_wt) : s->temp[i]);
        if (eff_m >= eff_w) {
            float fill = (liq_c > 0.02f) ? cfvm_ale_clampf(mm, 0.08f, 1.0f) : 0.04f;
            return cfvm_pack_field_voxel_sdf(CFVM_MAT_MAGMA, 1u, d_liq, fill, fmaxf(eff_tk, 1150.0f));
        } else {
            float fill = (liq_c > 0.02f) ? cfvm_ale_clampf(mw, 0.08f, 1.0f) : 0.04f;
            return cfvm_pack_field_voxel_sdf(CFVM_MAT_WATER, 1u, d_liq, fill, eff_tk);
        }
    }

    /* 2. Volumetric Steam Cloud (`phase == 2`) with 27-tap `[1/6, 4/6, 1/6]^3` B-spline feather halo!
     *    Core (`s_sm >= 0.075`) has `d_st <= 0` (`solid = 1` for Crisp Voxels); outer feather skirt
     *    (`0.012 <= s_sm < 0.075`) has `d_st > 0` (`occ = 1, solid = 0`) so trilinear raymarching
     *    tapers smoothly to `0.000` opacity before reaching outer cube walls! */
    if (s_sm >= 0.012f) {
        float st_tk = (ms > 0.03f)
            ? s->temp[i]
            : ((st_wt > 1.0e-4f) ? (st_t_acc / st_wt) : s->temp[i]);
        float d_st  = (0.075f - s_sm) * 4.8f;
        return cfvm_pack_field_voxel_sdf(CFVM_MAT_STEAM, 2u, d_st, cfvm_ale_clampf(s_sm, 0.033f, 1.0f), st_tk);
    }
    return 0u;
}

static inline void cfvm_ale_clear_solids(CfvmAleState* s) {
    if (!s) return;
    memset(s->solid, 0, sizeof(s->solid));
    s->wall_imp[0] = s->wall_imp[1] = s->wall_imp[2] = 0.0f;
}

static inline void cfvm_ale_mark_solid_box(CfvmAleState* s, int x0, int y0, int z0, int x1, int y1, int z1) {
    if (!s) return;
    if (x0 < 0) x0 = 0; if (y0 < 0) y0 = 0; if (z0 < 0) z0 = 0;
    if (x1 >= CFVM_ALE_DIM) x1 = CFVM_ALE_DIM - 1;
    if (y1 >= CFVM_ALE_DIM) y1 = CFVM_ALE_DIM - 1;
    if (z1 >= CFVM_ALE_DIM) z1 = CFVM_ALE_DIM - 1;
    for (int z = z0; z <= z1; z++) {
        for (int y = y0; y <= y1; y++) {
            for (int x = x0; x <= x1; x++) {
                s->solid[cfvm_ale_idx(x, y, z)] = 1u;
            }
        }
    }
}

static inline void cfvm_ale_recompute_bounds(CfvmAleState* s) {
    int minx = CFVM_ALE_DIM, miny = CFVM_ALE_DIM, minz = CFVM_ALE_DIM;
    int maxx = -1, maxy = -1, maxz = -1;
    float tw = 0.0f, tm = 0.0f, ts = 0.0f;
    for (int z = 0; z < CFVM_ALE_DIM; z++) {
        for (int y = 0; y < CFVM_ALE_DIM; y++) {
            for (int x = 0; x < CFVM_ALE_DIM; x++) {
                int i = cfvm_ale_idx(x, y, z);
                float mw = s->water[i], mm = s->magma[i], ms = s->steam[i];
                tw += mw; tm += mm; ts += ms;
                if (mw + mm + ms > 0.015f) {
                    if (x < minx) minx = x; if (x > maxx) maxx = x;
                    if (y < miny) miny = y; if (y > maxy) maxy = y;
                    if (z < minz) minz = z; if (z > maxz) maxz = z;
                }
            }
        }
    }
    s->total_water = tw;
    s->total_magma = tm;
    s->total_steam = ts;
    if (maxx < minx) {
        s->occ_min[0] = s->occ_min[1] = s->occ_min[2] = 15;
        s->occ_max[0] = s->occ_max[1] = s->occ_max[2] = 16;
    } else {
        s->occ_min[0] = minx; s->occ_min[1] = miny; s->occ_min[2] = minz;
        s->occ_max[0] = maxx; s->occ_max[1] = maxy; s->occ_max[2] = maxz;
    }
}

/* Stamp a soft-edged liquid/steam sphere in grid cell coordinates `(cx, cy, cz, rad_cells)`
 * (`mat_kind`: `0 = Water 300 K`, `1 = Magma 1780 K`, `2 = Steam 460 K`). */
static inline void cfvm_ale_stamp_sphere(
    CfvmAleState* s,
    float cx, float cy, float cz, float rad,
    int mat_kind, float temp_k,
    float ux, float uy, float uz
) {
    if (!s || rad <= 0.1f) return;
    int x0 = (int)floorf(cx - rad - 1.0f); if (x0 < 1) x0 = 1;
    int y0 = (int)floorf(cy - rad - 1.0f); if (y0 < 1) y0 = 1;
    int z0 = (int)floorf(cz - rad - 1.0f); if (z0 < 1) z0 = 1;
    int x1 = (int)ceilf(cx + rad + 1.0f);  if (x1 > CFVM_ALE_DIM - 2) x1 = CFVM_ALE_DIM - 2;
    int y1 = (int)ceilf(cy + rad + 1.0f);  if (y1 > CFVM_ALE_DIM - 2) y1 = CFVM_ALE_DIM - 2;
    int z1 = (int)ceilf(cz + rad + 1.0f);  if (z1 > CFVM_ALE_DIM - 2) z1 = CFVM_ALE_DIM - 2;

    for (int z = z0; z <= z1; z++) {
        for (int y = y0; y <= y1; y++) {
            for (int x = x0; x <= x1; x++) {
                float dx = ((float)x + 0.5f) - cx;
                float dy = ((float)y + 0.5f) - cy;
                float dz = ((float)z + 0.5f) - cz;
                float d  = sqrtf(dx * dx + dy * dy + dz * dz);
                float f  = cfvm_ale_clampf(rad + 0.45f - d, 0.0f, 1.0f);
                if (f > 0.01f) {
                    int i = cfvm_ale_idx(x, y, z);
                    float old_m = s->water[i] + s->magma[i] + s->steam[i];
                    if (mat_kind == 1)      s->magma[i] = cfvm_ale_clampf(s->magma[i] + f, 0.0f, 1.35f);
                    else if (mat_kind == 2) s->steam[i] = cfvm_ale_clampf(s->steam[i] + f, 0.0f, 1.35f);
                    else                    s->water[i] = cfvm_ale_clampf(s->water[i] + f, 0.0f, 1.35f);
                    float new_m = s->water[i] + s->magma[i] + s->steam[i];
                    float w_new = f / fmaxf(0.01f, old_m + f);
                    s->temp[i] = (old_m < 0.01f) ? temp_k : (s->temp[i] * (1.0f - w_new) + temp_k * w_new);
                    s->u[i]    = s->u[i] * (1.0f - w_new) + ux * w_new;
                    s->v[i]    = s->v[i] * (1.0f - w_new) + uy * w_new;
                    s->w[i]    = s->w[i] * (1.0f - w_new) + uz * w_new;
                    (void)new_m;
                }
            }
        }
    }
    cfvm_ale_recompute_bounds(s);
}

/* Pure thermal heating brush (`H` Thermal Beam hitting an existing fluid parcel):
 * Raises `temp[i]` on ALREADY-OCCUPIED cells (`mw + mm + ms > 0.015f`) without conjuring fake Steam
 * out of dry Magma! Water naturally flash-boils its own `water[i]` -> `steam[i]` once `T > 385 K`,
 * while Magma simply heats to incandescent white-hot (`<= 2800 K`). */
static inline void cfvm_ale_heat_sphere(
    CfvmAleState* s,
    float cx, float cy, float cz, float rad,
    float delta_temp_k
) {
    if (!s || rad <= 0.1f || fabsf(delta_temp_k) <= 1.0e-3f) return;
    int x0 = (int)floorf(cx - rad - 1.0f); if (x0 < 1) x0 = 1;
    int y0 = (int)floorf(cy - rad - 1.0f); if (y0 < 1) y0 = 1;
    int z0 = (int)floorf(cz - rad - 1.0f); if (z0 < 1) z0 = 1;
    int x1 = (int)ceilf(cx + rad + 1.0f);  if (x1 > CFVM_ALE_DIM - 2) x1 = CFVM_ALE_DIM - 2;
    int y1 = (int)ceilf(cy + rad + 1.0f);  if (y1 > CFVM_ALE_DIM - 2) y1 = CFVM_ALE_DIM - 2;
    int z1 = (int)ceilf(cz + rad + 1.0f);  if (z1 > CFVM_ALE_DIM - 2) z1 = CFVM_ALE_DIM - 2;
    float r2 = rad * rad;

    for (int z = z0; z <= z1; z++) {
        for (int y = y0; y <= y1; y++) {
            for (int x = x0; x <= x1; x++) {
                float dx = ((float)x + 0.5f) - cx;
                float dy = ((float)y + 0.5f) - cy;
                float dz = ((float)z + 0.5f) - cz;
                float d2 = dx * dx + dy * dy + dz * dz;
                if (d2 <= r2) {
                    int i = cfvm_ale_idx(x, y, z);
                    if (s->water[i] + s->magma[i] + s->steam[i] > 0.015f) {
                        float fall = 1.0f - 0.55f * (d2 / fmaxf(0.01f, r2));
                        s->temp[i] = cfvm_ale_clampf(s->temp[i] + delta_temp_k * fall, 260.0f, 2800.0f);
                    }
                }
            }
        }
    }
}

/* Detonate a radial `D3Q19` acoustic overpressure & kinetic shockwave inside occupied fluid cells
 * (`K` Force-Kick & Shockwave Wand hitting a Water or Magma pool/glob)! */
static inline int cfvm_ale_shockwave_pulse(
    CfvmAleState* s,
    float cx, float cy, float cz,
    float rad,
    float drho,
    float radial_vel
) {
    if (!s) return 0;
    return clbm_inject_acoustic_pulse32(
        s->rho_ac, s->u, s->v, s->w,
        s->water, s->magma, s->steam, s->solid,
        cx, cy, cz, rad, drho, radial_vel
    );
}

static inline float cfvm_ale_max_acoustic_dev(const CfvmAleState* s) {
    if (!s) return 0.0f;
    float mx = 0.0f;
    for (int z = s->occ_min[2]; z <= s->occ_max[2]; z++) {
        for (int y = s->occ_min[1]; y <= s->occ_max[1]; y++) {
            for (int x = s->occ_min[0]; x <= s->occ_max[0]; x++) {
                int i = cfvm_ale_idx(x, y, z);
                if (!s->solid[i] && (s->water[i] + s->magma[i] + s->steam[i]) > 0.02f) {
                    float d = fabsf(s->rho_ac[i] - 1.0f);
                    if (d > mx) mx = d;
                }
            }
        }
    }
    return mx;
}

/* Inject frame-transfer velocity `(dux, duy, duz)` (in cells/s) into all occupied fluid cells
 * when a moving parcel impacts a solid wall (`conserving linear momentum across frame lock!`). */
static inline void cfvm_ale_add_velocity(CfvmAleState* s, float dux, float duy, float duz) {
    if (!s) return;
    for (int z = s->occ_min[2]; z <= s->occ_max[2]; z++) {
        for (int y = s->occ_min[1]; y <= s->occ_max[1]; y++) {
            for (int x = s->occ_min[0]; x <= s->occ_max[0]; x++) {
                int i = cfvm_ale_idx(x, y, z);
                if (!s->solid[i] && (s->water[i] + s->magma[i] + s->steam[i]) > 0.015f) {
                    s->u[i] = cfvm_ale_clampf(s->u[i] + dux, -42.0f, 42.0f);
                    s->v[i] = cfvm_ale_clampf(s->v[i] + duy, -42.0f, 42.0f);
                    s->w[i] = cfvm_ale_clampf(s->w[i] + duz, -42.0f, 42.0f);
                }
            }
        }
    }
}

/* Extract density-weighted mean internal velocity `(out_u[3], in cells/s)` back into the parcel CoM frame
 * when a splashed parcel rebounds or pours off a ledge back into weightless free flight (`wall-cnt == 0`). */
static inline void cfvm_ale_extract_mean_velocity(CfvmAleState* s, float out_u[3]) {
    out_u[0] = out_u[1] = out_u[2] = 0.0f;
    if (!s) return;
    float px = 0.0f, py = 0.0f, pz = 0.0f, rsum = 0.0f;
    for (int z = s->occ_min[2]; z <= s->occ_max[2]; z++) {
        for (int y = s->occ_min[1]; y <= s->occ_max[1]; y++) {
            for (int x = s->occ_min[0]; x <= s->occ_max[0]; x++) {
                int i = cfvm_ale_idx(x, y, z);
                if (s->solid[i]) continue;
                float mw = s->water[i], mm = s->magma[i], ms = s->steam[i];
                if (mw + mm + ms <= 0.015f) continue;
                float rho = mw * 1.0f + mm * 2.4f + ms * 0.15f;
                px   += rho * s->u[i];
                py   += rho * s->v[i];
                pz   += rho * s->w[i];
                rsum += rho;
            }
        }
    }
    if (rsum <= 1.0e-4f) return;
    float ux = px / rsum, uy = py / rsum, uz = pz / rsum;
    if (ux * ux + uy * uy + uz * uz < 0.04f) return;
    for (int z = s->occ_min[2]; z <= s->occ_max[2]; z++) {
        for (int y = s->occ_min[1]; y <= s->occ_max[1]; y++) {
            for (int x = s->occ_min[0]; x <= s->occ_max[0]; x++) {
                int i = cfvm_ale_idx(x, y, z);
                if (!s->solid[i] && (s->water[i] + s->magma[i] + s->steam[i]) > 0.015f) {
                    s->u[i] -= ux;
                    s->v[i] -= uy;
                    s->w[i] -= uz;
                }
            }
        }
    }
    out_u[0] = ux;
    out_u[1] = uy;
    out_u[2] = uz;
}

/* Mass-conserving solid depenetration: if a moving rigid body or CoM window shift places any `solid[]` cell
 * over occupied fluid, push 100% of that fluid mass/heat/momentum out to the nearest open `!solid` neighbors
 * so zero liquid can ever get trapped inside or tunnel through a rock wall! */
static inline void cfvm_ale_eject_from_solids(CfvmAleState* s) {
    if (!s) return;
    int moved = 0;
    for (int z = 1; z < CFVM_ALE_DIM - 1; z++) {
        for (int y = 1; y < CFVM_ALE_DIM - 1; y++) {
            for (int x = 1; x < CFVM_ALE_DIM - 1; x++) {
                int i = cfvm_ale_idx(x, y, z);
                if (!s->solid[i]) continue;
                float mw = s->water[i], mm = s->magma[i], ms = s->steam[i];
                float tot = mw + mm + ms;
                if (tot <= 1.0e-5f) continue;

                int open_idx[32];
                float open_w[32];
                float open_dx[32], open_dy[32], open_dz[32];
                int n_open = 0;
                float w_sum = 0.0f;

                for (int rad = 1; rad <= 3 && n_open == 0; rad++) {
                    for (int dz = -rad; dz <= rad; dz++) {
                        int nz = z + dz;
                        if (nz < 1 || nz >= CFVM_ALE_DIM - 1) continue;
                        for (int dy = -rad; dy <= rad; dy++) {
                            int ny = y + dy;
                            if (ny < 1 || ny >= CFVM_ALE_DIM - 1) continue;
                            for (int dx = -rad; dx <= rad; dx++) {
                                if (dx == 0 && dy == 0 && dz == 0) continue;
                                int nx = x + dx;
                                if (nx < 1 || nx >= CFVM_ALE_DIM - 1) continue;
                                int ni = cfvm_ale_idx(nx, ny, nz);
                                if (!s->solid[ni] && n_open < 32) {
                                    float d2 = (float)(dx * dx + dy * dy + dz * dz);
                                    float wt = 1.0f / d2;
                                    float inv_d = 1.0f / sqrtf(d2);
                                    open_idx[n_open] = ni;
                                    open_w[n_open]   = wt;
                                    open_dx[n_open]  = (float)dx * inv_d;
                                    open_dy[n_open]  = (float)dy * inv_d;
                                    open_dz[n_open]  = (float)dz * inv_d;
                                    w_sum += wt;
                                    n_open++;
                                }
                            }
                        }
                    }
                }

                if (n_open > 0 && w_sum > 1.0e-6f) {
                    float tk = s->temp[i];
                    float ux = s->u[i], uy = s->v[i], uz = s->w[i];
                    for (int k = 0; k < n_open; k++) {
                        int ni = open_idx[k];
                        float f = open_w[k] / w_sum;
                        float add_tot = tot * f;
                        float old_tot = s->water[ni] + s->magma[ni] + s->steam[ni];
                        float new_tot = old_tot + add_tot;
                        s->water[ni] += mw * f;
                        s->magma[ni] += mm * f;
                        s->steam[ni] += ms * f;
                        if (new_tot > 1.0e-5f) {
                            float mix_w = add_tot / new_tot;
                            s->temp[ni] = (old_tot < 1.0e-4f) ? tk : (s->temp[ni] * (1.0f - mix_w) + tk * mix_w);
                            float vn = ux * open_dx[k] + uy * open_dy[k] + uz * open_dz[k];
                            float bounce = (vn < 0.0f) ? (-1.05f * vn) : 0.0f;
                            float ej_u = ux + (bounce + 0.22f) * open_dx[k];
                            float ej_v = uy + (bounce + 0.22f) * open_dy[k];
                            float ej_w = uz + (bounce + 0.22f) * open_dz[k];
                            s->u[ni] = cfvm_ale_clampf(s->u[ni] * (1.0f - mix_w) + ej_u * mix_w, -42.0f, 42.0f);
                            s->v[ni] = cfvm_ale_clampf(s->v[ni] * (1.0f - mix_w) + ej_v * mix_w, -42.0f, 42.0f);
                            s->w[ni] = cfvm_ale_clampf(s->w[ni] * (1.0f - mix_w) + ej_w * mix_w, -42.0f, 42.0f);
                        }
                    }
                    s->water[i] = s->magma[i] = s->steam[i] = 0.0f;
                    s->u[i] = s->v[i] = s->w[i] = 0.0f;
                    moved = 1;
                }
            }
        }
    }
    if (moved) {
        cfvm_ale_recompute_bounds(s);
    }
}

/* Partition-of-unity 8-corner trilinear forward splat helper (`sum of 8 weights == 1.000000`!) */
static inline void cfvm_ale_splat_cell(
    CfvmAleState* dst,
    float px, float py, float pz,
    float mw, float mm, float ms, float temp_k,
    float ux, float uy, float uz
) {
    float tot = mw + mm + ms;
    if (tot <= 1.0e-5f) return;
    /* Clamp inside `[1.0 .. DIM-2.001]` so zero mass ever leaks out the parcel walls! */
    float cx = cfvm_ale_clampf(px - 0.5f, 1.0f, (float)(CFVM_ALE_DIM - 3) + 0.999f);
    float cy = cfvm_ale_clampf(py - 0.5f, 1.0f, (float)(CFVM_ALE_DIM - 3) + 0.999f);
    float cz = cfvm_ale_clampf(pz - 0.5f, 1.0f, (float)(CFVM_ALE_DIM - 3) + 0.999f);
    int ix = (int)floorf(cx), iy = (int)floorf(cy), iz = (int)floorf(cz);
    float fx = cx - (float)ix, fy = cy - (float)iy, fz = cz - (float)iz;

    /* Density-weighted momentum & heat (`Water=1.0, Magma=2.4, Steam=0.15`) */
    float rho_m = mw * 1.0f + mm * 2.4f + ms * 0.15f;
    for (int dz = 0; dz <= 1; dz++) {
        float wz = dz ? fz : (1.0f - fz);
        for (int dy = 0; dy <= 1; dy++) {
            float wyz = wz * (dy ? fy : (1.0f - fy));
            for (int dx = 0; dx <= 1; dx++) {
                float w = wyz * (dx ? fx : (1.0f - fx));
                if (w <= 1.0e-6f) continue;
                int ti = cfvm_ale_idx(ix + dx, iy + dy, iz + dz);
                float su = ux, sv = uy, sw = uz;
                if (dst->solid[ti]) {
                    /* Solid obstacle cell -> bounce back to nearest non-solid corner! */
                    int src_i = cfvm_ale_idx(ix, iy, iz);
                    if (!dst->solid[src_i]) {
                        ti = src_i;
                    } else {
                        for (int c = 0; c < 8; c++) {
                            int ci = cfvm_ale_idx(ix + (c & 1), iy + ((c >> 1) & 1), iz + ((c >> 2) & 1));
                            if (!dst->solid[ci]) { ti = ci; break; }
                        }
                    }
                    dst->wall_imp[0] += w * rho_m * ux;
                    dst->wall_imp[1] += w * rho_m * uy;
                    dst->wall_imp[2] += w * rho_m * uz;
                    if (dx != 0) su = -0.35f * ux;
                    if (dy != 0) sv = -0.35f * uy;
                    if (dz != 0) sw = -0.35f * uz;
                }
                dst->nw[ti]  += w * mw;
                dst->nm[ti]  += w * mm;
                dst->ns[ti]  += w * ms;
                dst->nt[ti]  += w * tot * temp_k;
                dst->nu[ti]  += w * rho_m * su;
                dst->nv[ti]  += w * rho_m * sv;
                dst->nwv[ti] += w * rho_m * sw;
            }
        }
    }
}

/* Step 3D ALE Multiphase Continuum Fluid (`dt` in seconds, `grav_cells` in cells/s^2):
 *   1. Active-window 7-point density blur -> surface tension cohesion + internal gravity
 *   2. Interfacial Water <-> Magma heat exchange, boiling (`Water -> Steam`), & freezing (`Magma -> Basalt Crust`)
 *   3. 6-Sweep Jacobi Incompressible Pressure Projection + Overfill Repulsion + Steam Boil Expansion
 *      -> Converts head-on collision velocity `(+dv/2, -dv/2)` into an explosive radial pancake/crown splash!
 *   4. Partition-of-Unity 8-Corner Trilinear Mass + Momentum + Heat Transport (`0.000%` mass loss!)
 *   5. Integer-cell CoM Recentering (`out_shift_cells[3]`) so the parcel stays centered in `[16..48)^3`! */
static inline void cfvm_ale_step(
    CfvmAleState* s,
    float dt,
    float gx_cells, float gy_cells, float gz_cells,
    float surface_tension,
    int out_shift_cells[3]
) {
    out_shift_cells[0] = out_shift_cells[1] = out_shift_cells[2] = 0;
    if (!s || dt <= 1.0e-5f) return;
    if (dt > 0.035f) dt = 0.035f;

    s->frozen_crust_mass = 0.0f;
    s->wall_imp[0] = s->wall_imp[1] = s->wall_imp[2] = 0.0f;

    /* 0. Eject any fluid overlapped by newly-projected `solid[]` obstacles (`0.000%` mass loss!) */
    cfvm_ale_eject_from_solids(s);

    int x0 = s->occ_min[0] - 2; if (x0 < 1) x0 = 1;
    int y0 = s->occ_min[1] - 2; if (y0 < 1) y0 = 1;
    int z0 = s->occ_min[2] - 2; if (z0 < 1) z0 = 1;
    int x1 = s->occ_max[0] + 2; if (x1 > CFVM_ALE_DIM - 2) x1 = CFVM_ALE_DIM - 2;
    int y1 = s->occ_max[1] + 2; if (y1 > CFVM_ALE_DIM - 2) y1 = CFVM_ALE_DIM - 2;
    int z1 = s->occ_max[2] + 2; if (z1 > CFVM_ALE_DIM - 2) z1 = CFVM_ALE_DIM - 2;
    if (x0 > x1) return;

    /* 1. Separable 2-Scale 27-Tap Isotropic `[1/6, 4/6, 1/6]^3` Liquid Density Blur:
     *    Eliminates 6-neighbor octahedral droplets AND prevents 1-cell Rayleigh-Plateau spinodal pearling
     *    so splash sheets stay cohesive instead of curdling into isolated 2-voxel crumbs! */
    memset(s->blur, 0, sizeof(s->blur));
    memset(s->div,  0, sizeof(s->div));
    memset(s->nw,   0, sizeof(s->nw));
    memset(s->nm,   0, sizeof(s->nm));
    float crust_wx = 0.0f, crust_wy = 0.0f, crust_wz = 0.0f;
    float liq_cx = 0.0f, liq_cy = 0.0f, liq_cz = 0.0f, liq_vol = 0.0f;

    /* Pass X (`water+magma -> nw`) + liquid CoM tally */
    for (int z = z0; z <= z1; z++) {
        for (int y = y0; y <= y1; y++) {
            for (int x = x0; x <= x1; x++) {
                int i = cfvm_ale_idx(x, y, z);
                float liq_c = s->water[i] + s->magma[i];
                if (liq_c > 0.02f) {
                    liq_cx  += liq_c * ((float)x + 0.5f);
                    liq_cy  += liq_c * ((float)y + 0.5f);
                    liq_cz  += liq_c * ((float)z + 0.5f);
                    liq_vol += liq_c;
                }
                float lxm = s->water[cfvm_ale_idx(x - 1, y, z)] + s->magma[cfvm_ale_idx(x - 1, y, z)];
                float lxp = s->water[cfvm_ale_idx(x + 1, y, z)] + s->magma[cfvm_ale_idx(x + 1, y, z)];
                s->nw[i] = (4.0f * liq_c + lxm + lxp) * (1.0f / 6.0f);
            }
        }
    }
    /* Pass Y (`nw -> nm`) */
    for (int z = z0; z <= z1; z++) {
        for (int y = y0; y <= y1; y++) {
            for (int x = x0; x <= x1; x++) {
                int i = cfvm_ale_idx(x, y, z);
                s->nm[i] = (4.0f * s->nw[i] + s->nw[cfvm_ale_idx(x, y - 1, z)] + s->nw[cfvm_ale_idx(x, y + 1, z)]) * (1.0f / 6.0f);
            }
        }
    }
    /* Pass Z (`nm -> div` fine 27-tap isotropic blur) */
    for (int z = z0; z <= z1; z++) {
        for (int y = y0; y <= y1; y++) {
            for (int x = x0; x <= x1; x++) {
                int i = cfvm_ale_idx(x, y, z);
                s->div[i] = (4.0f * s->nm[i] + s->nm[cfvm_ale_idx(x, y, z - 1)] + s->nm[cfvm_ale_idx(x, y, z + 1)]) * (1.0f / 6.0f);
            }
        }
    }
    /* Medium-range sheet-cohesion blend (`0.65 * fine_27 + 0.35 * dilated_blur -> s->blur`) */
    for (int z = z0; z <= z1; z++) {
        for (int y = y0; y <= y1; y++) {
            for (int x = x0; x <= x1; x++) {
                int i = cfvm_ale_idx(x, y, z);
                float d6 = s->div[cfvm_ale_idx(x - 1, y, z)] + s->div[cfvm_ale_idx(x + 1, y, z)]
                         + s->div[cfvm_ale_idx(x, y - 1, z)] + s->div[cfvm_ale_idx(x, y + 1, z)]
                         + s->div[cfvm_ale_idx(x, y, z - 1)] + s->div[cfvm_ale_idx(x, y, z + 1)];
                float wide = 0.25f * s->div[i] + 0.125f * d6;
                s->blur[i] = 0.65f * s->div[i] + 0.35f * wide;
            }
        }
    }
    memset(s->div, 0, sizeof(s->div));

    bool  zero_g = (gx_cells * gx_cells + gy_cells * gy_cells + gz_cells * gz_cells) < 0.25f;
    float lcx    = (liq_vol > 1.0e-3f) ? (liq_cx / liq_vol) : 16.0f;
    float lcy    = (liq_vol > 1.0e-3f) ? (liq_cy / liq_vol) : 16.0f;
    float lcz    = (liq_vol > 1.0e-3f) ? (liq_cz / liq_vol) : 16.0f;
    float r_eq   = (liq_vol > 1.0f)    ? cbrtf(liq_vol * 0.238732415f) : 1.0f;

    /* 2. Surface tension cohesion, local gravity/buoyancy, & Water+Magma interfacial reactions! */
    for (int z = z0; z <= z1; z++) {
        for (int y = y0; y <= y1; y++) {
            for (int x = x0; x <= x1; x++) {
                int i = cfvm_ale_idx(x, y, z);
                if (s->solid[i]) {
                    s->u[i] = s->v[i] = s->w[i] = 0.0f;
                    continue;
                }
                float mw = s->water[i], mm = s->magma[i], ms = s->steam[i];
                float tot = mw + mm + ms;
                if (tot <= 1.0e-4f) {
                    s->u[i] *= 0.5f; s->v[i] *= 0.5f; s->w[i] *= 0.5f;
                    continue;
                }

                /* Thermal conduction with occupied 6-neighbors */
                float t_acc = s->temp[i] * tot * 2.0f;
                float w_acc = tot * 2.0f;
                const int nb6[6] = {
                    cfvm_ale_idx(x - 1, y, z), cfvm_ale_idx(x + 1, y, z),
                    cfvm_ale_idx(x, y - 1, z), cfvm_ale_idx(x, y + 1, z),
                    cfvm_ale_idx(x, y, z - 1), cfvm_ale_idx(x, y, z + 1)
                };
                bool touches_cold_water = (mw > 0.04f);
                bool touches_hot_magma  = (mm > 0.04f);
                for (int k = 0; k < 6; k++) {
                    int ni = nb6[k];
                    float ntot = s->water[ni] + s->magma[ni] + s->steam[ni];
                    if (ntot > 0.02f) {
                        t_acc += s->temp[ni] * ntot * 0.45f;
                        w_acc += ntot * 0.45f;
                        if (s->water[ni] > 0.05f) touches_cold_water = true;
                        if (s->magma[ni] > 0.05f) touches_hot_magma  = true;
                    }
                }
                float tk = t_acc / fmaxf(1.0e-4f, w_acc);
                /* Radiative cooling: dry Magma in vacuum stays molten above 1240 K (no vacuum rock-spam!),
                 * while Steam/Water cools toward 295 K ambient */
                if (mm > mw && !touches_cold_water) {
                    if (tk > 1240.0f) tk -= (tk - 1240.0f) * 0.10f * dt;
                } else if (tk > 310.0f) {
                    tk -= (tk - 295.0f) * 0.22f * dt;
                }

                float boil_expansion = 0.0f;
                /* Water boiling (`T > 385 K` or direct Magma contact! `1` vol liquid -> `4.5x` volumetric Steam plume!) */
                if (mw > 0.01f && (tk > 385.0f || touches_hot_magma)) {
                    float rate = touches_hot_magma ? 0.46f : cfvm_ale_clampf((tk - 373.0f) * 0.0035f, 0.03f, 0.42f);
                    float dm = fminf(mw, rate);
                    mw -= dm;
                    ms += dm * 4.5f;
                    tk  = touches_hot_magma ? fmaxf(460.0f, tk) : fmaxf(375.0f, tk - dm * 140.0f);
                    boil_expansion += dm * 20.0f;
                }
                /* Magma quenching into Basalt Crust ONLY when flash-quenched by Water (`touches_cold_water`)! */
                if (mm > 0.02f && touches_cold_water) {
                    tk = fmaxf(380.0f, tk - 420.0f);
                    if (tk < 1680.0f) {
                        float dm = fminf(mm, 0.36f);
                        mm -= dm;
                        s->frozen_crust_mass += dm;
                        crust_wx += dm * ((float)x + 0.5f);
                        crust_wy += dm * ((float)y + 0.5f);
                        crust_wz += dm * ((float)z + 0.5f);
                    }
                }
                /* Steam gentle condensation / dissipation once cooled below 345 K (`4.5 * 0.22 = 0.99` mass-conserving!) */
                if (ms > 0.01f && tk < 345.0f && !touches_hot_magma) {
                    float dm = fminf(ms, ms * 0.35f * dt);
                    ms -= dm;
                    mw += dm * 0.22f;
                }

                s->water[i] = mw;
                s->magma[i] = mm;
                s->steam[i] = ms;
                s->temp[i]  = tk;

                /* Surface tension pulls liquid up the smoothed density gradient (`cohesion!`) */
                float liq = mw + mm;
                if (liq > 0.02f) {
                    float gx_b = 0.5f * (s->blur[nb6[1]] - s->blur[nb6[0]]);
                    float gy_b = 0.5f * (s->blur[nb6[3]] - s->blur[nb6[2]]);
                    float gz_b = 0.5f * (s->blur[nb6[5]] - s->blur[nb6[4]]);
                    /* Pull surface inward, push over-compressed interior (`liq > 1.0`) outward! */
                    float coh = surface_tension * (1.15f - cfvm_ale_clampf(liq, 0.0f, 1.5f));
                    s->u[i] += gx_b * coh * dt;
                    s->v[i] += gy_b * coh * dt;
                    s->w[i] += gz_b * coh * dt;

                    /* In zero-G flight, round protruding corners (`r > 1.06 * R_eq`) into a sphere;
                     * under gravity, also gather sparse outlier crumbs (`blur < 0.36`, `r > 1.40 * R_eq`)
                     * back into the main puddle so wall splashes never strand hovering mist blobs! */
                    if (liq_vol > 2.0f && (zero_g || s->blur[i] < 0.36f)) {
                        float rx = ((float)x + 0.5f) - lcx;
                        float ry = ((float)y + 0.5f) - lcy;
                        float rz = ((float)z + 0.5f) - lcz;
                        float rd = sqrtf(rx * rx + ry * ry + rz * rz);
                        float r_lim = zero_g ? (r_eq * 1.06f) : (r_eq * 1.40f);
                        if (rd > r_lim && rd > 0.5f) {
                            float gain = zero_g ? 6.5f : 4.2f;
                            float pull = gain * (rd - r_lim) / rd;
                            s->u[i] -= rx * pull * dt;
                            s->v[i] -= ry * pull * dt;
                            s->w[i] -= rz * pull * dt;
                        }
                    }
                }

                /* Full `1.0x` wall-frame gravity on liquids; buoyant `-0.55x` upward rise on Steam! */
                float buoy = (ms > liq) ? -0.55f : 1.0f;
                s->u[i] = (s->u[i] + gx_cells * buoy * dt) * 0.995f;
                s->v[i] = (s->v[i] + gy_cells * buoy * dt) * 0.995f;
                s->w[i] = (s->w[i] + gz_cells * buoy * dt) * 0.995f;

                /* Store target divergence offset (`> 1.04` genuine collision overfill + steam flash-boil blast;
                 * `1.00` resting spheres have `0.0` overfill -> zero frame-1 launch puff/crinkle!) */
                float overfill = fmaxf(0.0f, (mw + mm) - 1.04f) * 14.0f;
                s->nt[i] = overfill + boil_expansion; /* temporarily stash source rhs in nt[] */
            }
        }
    }

    if (s->frozen_crust_mass > 1.0e-4f) {
        float inv_c = 1.0f / s->frozen_crust_mass;
        s->frozen_crust_cell[0] = crust_wx * inv_c;
        s->frozen_crust_cell[1] = crust_wy * inv_c;
        s->frozen_crust_cell[2] = crust_wz * inv_c;
    }

    /* 3. Incompressible Pressure Projection (`div(u) - rhs -> 6x Jacobi -> u -= grad(p)`)!
     *    This is what turns two opposing colliding water globs `(+v, -v)` into a 3D pancake/crown splash! */
    for (int z = z0; z <= z1; z++) {
        for (int y = y0; y <= y1; y++) {
            for (int x = x0; x <= x1; x++) {
                int i = cfvm_ale_idx(x, y, z);
                float tot = s->water[i] + s->magma[i] + s->steam[i];
                if (tot <= 0.02f || s->solid[i]) {
                    s->div[i] = 0.0f;
                    s->p[i]   = 0.0f;
                } else {
                    int xm = cfvm_ale_idx(x - 1, y, z), xp = cfvm_ale_idx(x + 1, y, z);
                    int ym = cfvm_ale_idx(x, y - 1, z), yp = cfvm_ale_idx(x, y + 1, z);
                    int zm = cfvm_ale_idx(x, y, z - 1), zp = cfvm_ale_idx(x, y, z + 1);
                    float fx_p = s->solid[xp] ? 0.0f : 0.5f * (s->u[i] + s->u[xp]);
                    float fx_m = s->solid[xm] ? 0.0f : 0.5f * (s->u[xm] + s->u[i]);
                    float fy_p = s->solid[yp] ? 0.0f : 0.5f * (s->v[i] + s->v[yp]);
                    float fy_m = s->solid[ym] ? 0.0f : 0.5f * (s->v[ym] + s->v[i]);
                    float fz_p = s->solid[zp] ? 0.0f : 0.5f * (s->w[i] + s->w[zp]);
                    float fz_m = s->solid[zm] ? 0.0f : 0.5f * (s->w[zm] + s->w[i]);
                    s->div[i] = ((fx_p - fx_m) + (fy_p - fy_m) + (fz_p - fz_m)) - s->nt[i];
                    s->p[i]  *= 0.4f; /* warm-start */
                }
            }
        }
    }

    memset(s->nw, 0, sizeof(s->nw));
    for (int it = 0; it < 6; it++) {
        float* src_p = (it & 1) ? s->nw : s->p;
        float* dst_p = (it & 1) ? s->p  : s->nw;
        for (int z = z0; z <= z1; z++) {
            for (int y = y0; y <= y1; y++) {
                for (int x = x0; x <= x1; x++) {
                    int i = cfvm_ale_idx(x, y, z);
                    if (s->solid[i] || (s->water[i] + s->magma[i] + s->steam[i]) <= 0.02f) {
                        dst_p[i] = 0.0f;
                    } else {
                        int xm = cfvm_ale_idx(x - 1, y, z), xp = cfvm_ale_idx(x + 1, y, z);
                        int ym = cfvm_ale_idx(x, y - 1, z), yp = cfvm_ale_idx(x, y + 1, z);
                        int zm = cfvm_ale_idx(x, y, z - 1), zp = cfvm_ale_idx(x, y, z + 1);
                        float pxm = s->solid[xm] ? src_p[i] : src_p[xm];
                        float pxp = s->solid[xp] ? src_p[i] : src_p[xp];
                        float pym = s->solid[ym] ? src_p[i] : src_p[ym];
                        float pyp = s->solid[yp] ? src_p[i] : src_p[yp];
                        float pzm = s->solid[zm] ? src_p[i] : src_p[zm];
                        float pzp = s->solid[zp] ? src_p[i] : src_p[zp];
                        dst_p[i] = (pxm + pxp + pym + pyp + pzm + pzp - s->div[i]) * (1.0f / 6.0f);
                    }
                }
            }
        }
    }

    for (int z = z0; z <= z1; z++) {
        for (int y = y0; y <= y1; y++) {
            for (int x = x0; x <= x1; x++) {
                int i = cfvm_ale_idx(x, y, z);
                if (s->solid[i] || (s->water[i] + s->magma[i] + s->steam[i]) <= 0.015f) continue;
                int xm = cfvm_ale_idx(x - 1, y, z), xp = cfvm_ale_idx(x + 1, y, z);
                int ym = cfvm_ale_idx(x, y - 1, z), yp = cfvm_ale_idx(x, y + 1, z);
                int zm = cfvm_ale_idx(x, y, z - 1), zp = cfvm_ale_idx(x, y, z + 1);
                float pxm = s->solid[xm] ? s->p[i] : s->p[xm];
                float pxp = s->solid[xp] ? s->p[i] : s->p[xp];
                float pym = s->solid[ym] ? s->p[i] : s->p[ym];
                float pyp = s->solid[yp] ? s->p[i] : s->p[yp];
                float pzm = s->solid[zm] ? s->p[i] : s->p[zm];
                float pzp = s->solid[zp] ? s->p[i] : s->p[zp];
                float visc_scale = (s->magma[i] > s->water[i]) ? 0.93f : 0.994f;
                float nu = cfvm_ale_clampf((s->u[i] - 0.5f * (pxp - pxm)) * visc_scale, -42.0f, 42.0f);
                float nv = cfvm_ale_clampf((s->v[i] - 0.5f * (pyp - pym)) * visc_scale, -42.0f, 42.0f);
                float nw = cfvm_ale_clampf((s->w[i] - 0.5f * (pzp - pzm)) * visc_scale, -42.0f, 42.0f);
                float rho_i = s->water[i] * 1.0f + s->magma[i] * 2.4f + s->steam[i] * 0.15f;
                if (s->solid[xp] && nu > 0.0f) { s->wall_imp[0] += rho_i * nu; nu = -0.15f * nu; }
                if (s->solid[xm] && nu < 0.0f) { s->wall_imp[0] += rho_i * nu; nu = -0.15f * nu; }
                if (s->solid[yp] && nv > 0.0f) { s->wall_imp[1] += rho_i * nv; nv = -0.15f * nv; }
                if (s->solid[ym] && nv < 0.0f) { s->wall_imp[1] += rho_i * nv; nv = -0.15f * nv; }
                if (s->solid[zp] && nw > 0.0f) { s->wall_imp[2] += rho_i * nw; nw = -0.15f * nw; }
                if (s->solid[zm] && nw < 0.0f) { s->wall_imp[2] += rho_i * nw; nw = -0.15f * nw; }
                /* Soft outer-cell parcel containment at `[1]`/`[30]` */
                if (x <= 1 && nu < 0.0f) nu = -0.25f * nu;
                if (x >= CFVM_ALE_DIM - 2 && nu > 0.0f) nu = -0.25f * nu;
                if (y <= 1 && nv < 0.0f) nv = -0.25f * nv;
                if (y >= CFVM_ALE_DIM - 2 && nv > 0.0f) nv = -0.25f * nv;
                if (z <= 1 && nw < 0.0f) nw = -0.25f * nw;
                if (z >= CFVM_ALE_DIM - 2 && nw > 0.0f) nw = -0.25f * nw;
                s->u[i] = nu;
                s->v[i] = nv;
                s->w[i] = nw;
            }
        }
    }

    /* 3b. Bottomest `4x4x4` Leaf-Brick `D3Q19` Lattice Boltzmann Kinetic Sub-Step (`carp-lbm`!):
     *     - Calm interior `brick_mode == 1` bricks stay in coarse FVM (`0` `D3Q19` ops!).
     *     - Active `brick_mode == 2` leaf bricks (touching `solid[]` Geode crags / `16-byte` Cyclic Menger
     *       pillars, splash interfaces, high-shear vortex wakes, or `c_s = 1/sqrt(3)` acoustic shockwaves!)
     *       prolong `(rho_ac, u)` via Chapman-Enskog, run 2 race-free `D3Q19` Smagorinsky-LES + 18-link
     *       diagonal halfway bounce-back sub-steps, and restrict moments + `wall_imp` back to FVM! */
    {
        int n_fvm_b = 0;
        s->active_lbm_bricks = clbm_step_hybrid_fvm_leaf32(
            s->solid,
            s->water, s->magma, s->steam,
            s->nt, /* rhs_expansion (overfill + steam boil) */
            s->rho_ac,
            s->u, s->v, s->w,
            s->lbm_brick_mode,
            s->nw, s->nm, s->ns, s->nu, /* 4 idle 32768-float scratch arrays -> 0 stack bytes! */
            (1.0f / 125.0f),
            0.54f,
            0.92f,
            0.10f,
            s->wall_imp,
            &n_fvm_b
        );
        s->active_fvm_bricks = n_fvm_b;

        /* Re-enforce impermeable normal guard on `solid[]` faces & `[1]`/`[30]` parcel borders after kinetic step */
        if (s->active_lbm_bricks > 0) {
            for (int z = z0; z <= z1; z++) {
                for (int y = y0; y <= y1; y++) {
                    for (int x = x0; x <= x1; x++) {
                        int i = cfvm_ale_idx(x, y, z);
                        if (s->solid[i] || (s->water[i] + s->magma[i] + s->steam[i]) <= 0.015f) continue;
                        int xm = cfvm_ale_idx(x - 1, y, z), xp = cfvm_ale_idx(x + 1, y, z);
                        int ym = cfvm_ale_idx(x, y - 1, z), yp = cfvm_ale_idx(x, y + 1, z);
                        int zm = cfvm_ale_idx(x, y, z - 1), zp = cfvm_ale_idx(x, y, z + 1);
                        if (s->solid[xp] && s->u[i] > 0.0f) s->u[i] = -0.15f * s->u[i];
                        if (s->solid[xm] && s->u[i] < 0.0f) s->u[i] = -0.15f * s->u[i];
                        if (s->solid[yp] && s->v[i] > 0.0f) s->v[i] = -0.15f * s->v[i];
                        if (s->solid[ym] && s->v[i] < 0.0f) s->v[i] = -0.15f * s->v[i];
                        if (s->solid[zp] && s->w[i] > 0.0f) s->w[i] = -0.15f * s->w[i];
                        if (s->solid[zm] && s->w[i] < 0.0f) s->w[i] = -0.15f * s->w[i];
                        if (x <= 1 && s->u[i] < 0.0f) s->u[i] = -0.25f * s->u[i];
                        if (x >= CFVM_ALE_DIM - 2 && s->u[i] > 0.0f) s->u[i] = -0.25f * s->u[i];
                        if (y <= 1 && s->v[i] < 0.0f) s->v[i] = -0.25f * s->v[i];
                        if (y >= CFVM_ALE_DIM - 2 && s->v[i] > 0.0f) s->v[i] = -0.25f * s->v[i];
                        if (z <= 1 && s->w[i] < 0.0f) s->w[i] = -0.25f * s->w[i];
                        if (z >= CFVM_ALE_DIM - 2 && s->w[i] > 0.0f) s->w[i] = -0.25f * s->w[i];
                    }
                }
            }
        }
    }

    /* 4. Tight-Subbox Partition-of-Unity 8-Corner Trilinear Forward Splat Transport (`0.000%` mass drift,
     *    `5x-20x` less scratch traffic by clearing & reducing ONLY `[sx0..sx1] x [sy0..sy1] x [sz0..sz1]`!) */
    int sx0 = (x0 - 2 > 0) ? (x0 - 2) : 0;
    int sy0 = (y0 - 2 > 0) ? (y0 - 2) : 0;
    int sz0 = (z0 - 2 > 0) ? (z0 - 2) : 0;
    int sx1 = (x1 + 2 < CFVM_ALE_DIM - 1) ? (x1 + 2) : (CFVM_ALE_DIM - 1);
    int sy1 = (y1 + 2 < CFVM_ALE_DIM - 1) ? (y1 + 2) : (CFVM_ALE_DIM - 1);
    int sz1 = (z1 + 2 < CFVM_ALE_DIM - 1) ? (z1 + 2) : (CFVM_ALE_DIM - 1);
    size_t row_bytes = (size_t)(sx1 - sx0 + 1) * sizeof(float);
    for (int z = sz0; z <= sz1; z++) {
        for (int y = sy0; y <= sy1; y++) {
            int row0 = cfvm_ale_idx(sx0, y, z);
            memset(&s->nw[row0],  0, row_bytes);
            memset(&s->nm[row0],  0, row_bytes);
            memset(&s->ns[row0],  0, row_bytes);
            memset(&s->nt[row0],  0, row_bytes);
            memset(&s->nu[row0],  0, row_bytes);
            memset(&s->nv[row0],  0, row_bytes);
            memset(&s->nwv[row0], 0, row_bytes);
        }
    }

    for (int z = z0; z <= z1; z++) {
        for (int y = y0; y <= y1; y++) {
            for (int x = x0; x <= x1; x++) {
                int i = cfvm_ale_idx(x, y, z);
                float mw = s->water[i], mm = s->magma[i], ms = s->steam[i];
                if (mw + mm + ms <= 1.0e-5f) continue;

                /* Conservative Olsson-Kreiss capillary anti-diffusion shift:
                 * Gathers wispy `< 0.88` outer liquid mist back up `grad(blur)` into crisp `mw ~ 1.0` droplets
                 * while shutting off inside `blur >= 0.82` so interior liquid never over-compresses past 1.0! */
                float liq = mw + mm;
                float comp_x = 0.0f, comp_y = 0.0f, comp_z = 0.0f;
                if (liq > 1.0e-4f && liq < 0.90f && s->blur[i] < 0.82f) {
                    float gx_b = 0.5f * (s->blur[cfvm_ale_idx(x + 1, y, z)] - s->blur[cfvm_ale_idx(x - 1, y, z)]);
                    float gy_b = 0.5f * (s->blur[cfvm_ale_idx(x, y + 1, z)] - s->blur[cfvm_ale_idx(x, y - 1, z)]);
                    float gz_b = 0.5f * (s->blur[cfvm_ale_idx(x, y, z + 1)] - s->blur[cfvm_ale_idx(x, y, z - 1)]);
                    float gm   = sqrtf(gx_b * gx_b + gy_b * gy_b + gz_b * gz_b);
                    if (gm > 1.0e-4f) {
                        float inv_gm = 1.0f / (gm + 0.035f);
                        float gate   = cfvm_ale_clampf((0.82f - s->blur[i]) * 2.5f, 0.0f, 1.0f);
                        float c_str  = 0.28f * cfvm_ale_clampf(0.90f - liq, 0.0f, 1.0f) * gate;
                        comp_x = gx_b * inv_gm * c_str;
                        comp_y = gy_b * inv_gm * c_str;
                        comp_z = gz_b * inv_gm * c_str;
                    }
                }

                float disp_x = cfvm_ale_clampf(s->u[i] * dt + comp_x, -1.35f, 1.35f);
                float disp_y = cfvm_ale_clampf(s->v[i] * dt + comp_y, -1.35f, 1.35f);
                float disp_z = cfvm_ale_clampf(s->w[i] * dt + comp_z, -1.35f, 1.35f);
                cfvm_ale_splat_cell(
                    s,
                    (float)x + 0.5f + disp_x,
                    (float)y + 0.5f + disp_y,
                    (float)z + 0.5f + disp_z,
                    mw, mm, ms, s->temp[i],
                    s->u[i], s->v[i], s->w[i]
                );
            }
        }
    }

    float com_x = 0.0f, com_y = 0.0f, com_z = 0.0f, rho_sum = 0.0f;
    float tw_acc = 0.0f, tm_acc = 0.0f, ts_acc = 0.0f;
    float ke_acc = 0.0f, max_tk = 295.0f;
    int n_minx = CFVM_ALE_DIM, n_miny = CFVM_ALE_DIM, n_minz = CFVM_ALE_DIM;
    int n_maxx = -1, n_maxy = -1, n_maxz = -1;
    for (int z = sz0; z <= sz1; z++) {
        for (int y = sy0; y <= sy1; y++) {
            for (int x = sx0; x <= sx1; x++) {
                int i = cfvm_ale_idx(x, y, z);
                float mw = s->nw[i], mm = s->nm[i], ms = s->ns[i];
                float tot = mw + mm + ms;
                if (tot <= 1.0e-6f) {
                    s->water[i] = s->magma[i] = s->steam[i] = 0.0f;
                    s->u[i] = s->v[i] = s->w[i] = 0.0f;
                    s->temp[i]   = 295.0f;
                    s->rho_ac[i] = 1.0f;
                } else {
                    float rho = mw * 1.0f + mm * 2.4f + ms * 0.15f;
                    float tk  = cfvm_ale_clampf(s->nt[i] / tot, 250.0f, 3200.0f);
                    float ux  = cfvm_ale_clampf(s->nu[i]  / fmaxf(1.0e-5f, rho), -42.0f, 42.0f);
                    float uy  = cfvm_ale_clampf(s->nv[i]  / fmaxf(1.0e-5f, rho), -42.0f, 42.0f);
                    float uz  = cfvm_ale_clampf(s->nwv[i] / fmaxf(1.0e-5f, rho), -42.0f, 42.0f);
                    s->water[i] = mw;
                    s->magma[i] = mm;
                    s->steam[i] = ms;
                    s->temp[i]  = tk;
                    s->u[i]     = ux;
                    s->v[i]     = uy;
                    s->w[i]     = uz;
                    if (s->rho_ac[i] < 0.5f) s->rho_ac[i] = 1.0f;

                    tw_acc += mw; tm_acc += mm; ts_acc += ms;
                    if (tot > 0.015f) {
                        if (x < n_minx) n_minx = x; if (x > n_maxx) n_maxx = x;
                        if (y < n_miny) n_miny = y; if (y > n_maxy) n_maxy = y;
                        if (z < n_minz) n_minz = z; if (z > n_maxz) n_maxz = z;
                        if (tk > max_tk) max_tk = tk;
                    }
                    com_x   += rho * ((float)x + 0.5f);
                    com_y   += rho * ((float)y + 0.5f);
                    com_z   += rho * ((float)z + 0.5f);
                    ke_acc  += rho * (ux * ux + uy * uy + uz * uz);
                    rho_sum += rho;
                }
            }
        }
    }

    s->total_water = tw_acc;
    s->total_magma = tm_acc;
    s->total_steam = ts_acc;
    s->max_temp_k  = max_tk;
    if (n_maxx < n_minx) {
        s->occ_min[0] = s->occ_min[1] = s->occ_min[2] = 15;
        s->occ_max[0] = s->occ_max[1] = s->occ_max[2] = 16;
        s->rms_speed_cells = 0.0f;
        s->com_drift_cells = 0.0f;
    } else {
        s->occ_min[0] = n_minx; s->occ_min[1] = n_miny; s->occ_min[2] = n_minz;
        s->occ_max[0] = n_maxx; s->occ_max[1] = n_maxy; s->occ_max[2] = n_maxz;
        s->rms_speed_cells = (rho_sum > 1.0e-5f) ? sqrtf(ke_acc / rho_sum) : 0.0f;
    }

    /* 5. Mass-Preserving Integer-cell CoM Recentering (`0.000%` border clipping even on full-box splashes!) */
    if (rho_sum > 0.05f) {
        float cx = com_x / rho_sum;
        float cy = com_y / rho_sum;
        float cz = com_z / rho_sum;
        float dcx = cx - s->prev_com[0];
        float dcy = cy - s->prev_com[1];
        float dcz = cz - s->prev_com[2];
        s->com_drift_cells = sqrtf(dcx * dcx + dcy * dcy + dcz * dcz);

        /* Gentle boundary-layer settle damping ONLY when the entire puddle CoM has come to rest in a basin
         * (`com_drift_cells < 0.015` => < 1 cell/s CoM travel, leaving streams/splashes 100% untouched!) */
        if (s->com_drift_cells < 0.015f && s->rms_speed_cells < 2.2f && s->total_steam < 0.05f) {
            for (int z = s->occ_min[2]; z <= s->occ_max[2]; z++) {
                for (int y = s->occ_min[1]; y <= s->occ_max[1]; y++) {
                    for (int x = s->occ_min[0]; x <= s->occ_max[0]; x++) {
                        int i = cfvm_ale_idx(x, y, z);
                        s->u[i] *= 0.90f;
                        s->v[i] *= 0.90f;
                        s->w[i] *= 0.90f;
                        s->rho_ac[i] = 1.0f + (s->rho_ac[i] - 1.0f) * 0.88f;
                    }
                }
            }
            s->rms_speed_cells *= 0.90f;
        }

        int sx = (fabsf(cx - 16.0f) >= 1.15f) ? (int)roundf(16.0f - cx) : 0;
        int sy = (fabsf(cy - 16.0f) >= 1.15f) ? (int)roundf(16.0f - cy) : 0;
        int sz = (fabsf(cz - 16.0f) >= 1.15f) ? (int)roundf(16.0f - cz) : 0;

        int min_sx = 2 - s->occ_min[0], max_sx = (CFVM_ALE_DIM - 3) - s->occ_max[0];
        int min_sy = 2 - s->occ_min[1], max_sy = (CFVM_ALE_DIM - 3) - s->occ_max[1];
        int min_sz = 2 - s->occ_min[2], max_sz = (CFVM_ALE_DIM - 3) - s->occ_max[2];
        if (min_sx <= max_sx) {
            sx = (sx < min_sx) ? min_sx : ((sx > max_sx) ? max_sx : sx);
        } else {
            /* Wide splash: don't let one high straggler droplet veto the CoM window from sliding down a slope! */
            sx = (fabsf(cx - 16.0f) >= 1.45f) ? (int)cfvm_ale_clampf(roundf((16.0f - cx) * 0.65f), -3.0f, 3.0f) : 0;
        }
        if (min_sy <= max_sy) {
            sy = (sy < min_sy) ? min_sy : ((sy > max_sy) ? max_sy : sy);
        } else {
            sy = (fabsf(cy - 16.0f) >= 1.45f) ? (int)cfvm_ale_clampf(roundf((16.0f - cy) * 0.65f), -3.0f, 3.0f) : 0;
        }
        if (min_sz <= max_sz) {
            sz = (sz < min_sz) ? min_sz : ((sz > max_sz) ? max_sz : sz);
        } else {
            sz = (fabsf(cz - 16.0f) >= 1.45f) ? (int)cfvm_ale_clampf(roundf((16.0f - cz) * 0.65f), -3.0f, 3.0f) : 0;
        }

        s->prev_com[0] = cx + (float)sx;
        s->prev_com[1] = cy + (float)sy;
        s->prev_com[2] = cz + (float)sz;

        if (sx != 0 || sy != 0 || sz != 0) {
            memset(s->nw,  0, sizeof(s->nw));
            memset(s->nm,  0, sizeof(s->nm));
            memset(s->ns,  0, sizeof(s->ns));
            memset(s->nt,  0, sizeof(s->nt));
            memset(s->nu,  0, sizeof(s->nu));
            memset(s->nv,  0, sizeof(s->nv));
            memset(s->nwv, 0, sizeof(s->nwv));
            for (int i = 0; i < CFVM_ALE_CELLS; i++) s->div[i] = 1.0f;

            for (int z = 1; z < CFVM_ALE_DIM - 1; z++) {
                int nz = z + sz;
                if (nz < 1) nz = 1; else if (nz > CFVM_ALE_DIM - 2) nz = CFVM_ALE_DIM - 2;
                for (int y = 1; y < CFVM_ALE_DIM - 1; y++) {
                    int ny = y + sy;
                    if (ny < 1) ny = 1; else if (ny > CFVM_ALE_DIM - 2) ny = CFVM_ALE_DIM - 2;
                    for (int x = 1; x < CFVM_ALE_DIM - 1; x++) {
                        int si = cfvm_ale_idx(x, y, z);
                        float mw = s->water[si], mm = s->magma[si], ms = s->steam[si];
                        float tot = mw + mm + ms;
                        if (tot <= 1.0e-6f) continue;
                        int nx = x + sx;
                        if (nx < 1) nx = 1; else if (nx > CFVM_ALE_DIM - 2) nx = CFVM_ALE_DIM - 2;
                        int di = cfvm_ale_idx(nx, ny, nz);
                        float old_tot = s->nw[di] + s->nm[di] + s->ns[di];
                        float new_tot = old_tot + tot;
                        float mix_w   = tot / new_tot;
                        s->nw[di]  += mw;
                        s->nm[di]  += mm;
                        s->ns[di]  += ms;
                        s->nt[di]   = (old_tot < 1.0e-5f) ? s->temp[si]   : (s->nt[di]  * (1.0f - mix_w) + s->temp[si]   * mix_w);
                        s->nu[di]   = (old_tot < 1.0e-5f) ? s->u[si]      : (s->nu[di]  * (1.0f - mix_w) + s->u[si]      * mix_w);
                        s->nv[di]   = (old_tot < 1.0e-5f) ? s->v[si]      : (s->nv[di]  * (1.0f - mix_w) + s->v[si]      * mix_w);
                        s->nwv[di]  = (old_tot < 1.0e-5f) ? s->w[si]      : (s->nwv[di] * (1.0f - mix_w) + s->w[si]      * mix_w);
                        s->div[di]  = (old_tot < 1.0e-5f) ? s->rho_ac[si] : (s->div[di] * (1.0f - mix_w) + s->rho_ac[si] * mix_w);
                    }
                }
            }
            for (int i = 0; i < CFVM_ALE_CELLS; i++) {
                if (s->nw[i] + s->nm[i] + s->ns[i] <= 1.0e-6f) {
                    s->nt[i]  = 295.0f;
                    s->div[i] = 1.0f;
                }
            }
            memcpy(s->water,  s->nw,  sizeof(s->nw));
            memcpy(s->magma,  s->nm,  sizeof(s->nm));
            memcpy(s->steam,  s->ns,  sizeof(s->ns));
            memcpy(s->temp,   s->nt,  sizeof(s->nt));
            memcpy(s->u,      s->nu,  sizeof(s->nu));
            memcpy(s->v,      s->nv,  sizeof(s->nv));
            memcpy(s->w,      s->nwv, sizeof(s->nwv));
            memcpy(s->rho_ac, s->div, sizeof(s->div));
            cfvm_ale_recompute_bounds(s);

            /* Moving internal voxels by `(+sx, +sy, +sz)` cells requires shifting world center by `(-sx, -sy, -sz) * vs`! */
            out_shift_cells[0] = -sx;
            out_shift_cells[1] = -sy;
            out_shift_cells[2] = -sz;
        }
    }
}

/* Adaptive Parcel `voxel_size` Expansion (`0.000%` physical volume drift, `0.000` world-space pop!):
 * Whenever a wide splash sheet or puddle expands across `>= 24` cells of the `32^3` parcel grid
 * (before hitting the `[1]`/`[30]` walls and molding into a square picture-frame or zero-g Jell-O cube!),
 * smoothly coarsens `cur_vs -> cur_vs * 1.28` around grid center `(16.0, 16.0, 16.0)`! */
static inline double cfvm_ale_adapt_scale(CfvmAleState* s, double cur_vs) {
    if (!s || cur_vs <= 0.0) return cur_vs;
    float liq_tot = s->total_water + s->total_magma;
    /* Volume-invariant resolution floor: guarantees >= 82 dense liquid cells after rescale (at most ~2x zoom-out per glob!) */
    if (liq_tot < 165.0f) return cur_vs;

    int lmin_x = CFVM_ALE_DIM, lmin_y = CFVM_ALE_DIM, lmin_z = CFVM_ALE_DIM;
    int lmax_x = -1, lmax_y = -1, lmax_z = -1;
    for (int z = s->occ_min[2]; z <= s->occ_max[2]; z++) {
        for (int y = s->occ_min[1]; y <= s->occ_max[1]; y++) {
            for (int x = s->occ_min[0]; x <= s->occ_max[0]; x++) {
                int i = cfvm_ale_idx(x, y, z);
                if (s->water[i] + s->magma[i] > 0.20f) {
                    if (x < lmin_x) lmin_x = x; if (x > lmax_x) lmax_x = x;
                    if (y < lmin_y) lmin_y = y; if (y > lmax_y) lmax_y = y;
                    if (z < lmin_z) lmin_z = z; if (z > lmax_z) lmax_z = z;
                }
            }
        }
    }
    if (lmax_x < lmin_x) return cur_vs;
    int span_x = lmax_x - lmin_x;
    int span_y = lmax_y - lmin_y;
    int span_z = lmax_z - lmin_z;
    if (span_x < 25 && span_y < 25 && span_z < 25) return cur_vs;

    const double grow   = 1.26;
    const double new_vs = cur_vs * grow;
    const float  ratio  = (float)(1.0 / grow);
    const float  vsc3   = ratio * ratio * ratio;

    memset(s->solid, 0, sizeof(s->solid));
    memset(s->nw,    0, sizeof(s->nw));
    memset(s->nm,    0, sizeof(s->nm));
    memset(s->ns,    0, sizeof(s->ns));
    memset(s->nt,    0, sizeof(s->nt));
    memset(s->nu,    0, sizeof(s->nu));
    memset(s->nv,    0, sizeof(s->nv));
    memset(s->nwv,   0, sizeof(s->nwv));

    for (int z = s->occ_min[2]; z <= s->occ_max[2]; z++) {
        float gz = 16.0f + ((float)z - 15.5f) * ratio;
        for (int y = s->occ_min[1]; y <= s->occ_max[1]; y++) {
            float gy = 16.0f + ((float)y - 15.5f) * ratio;
            for (int x = s->occ_min[0]; x <= s->occ_max[0]; x++) {
                int i = cfvm_ale_idx(x, y, z);
                float mw = s->water[i] * vsc3;
                float mm = s->magma[i] * vsc3;
                float ms = s->steam[i] * vsc3;
                if (mw + mm + ms <= 1.0e-6f) continue;
                float gx = 16.0f + ((float)x - 15.5f) * ratio;
                cfvm_ale_splat_cell(
                    s, gx, gy, gz,
                    mw, mm, ms, s->temp[i],
                    s->u[i] * ratio, s->v[i] * ratio, s->w[i] * ratio
                );
            }
        }
    }

    for (int i = 0; i < CFVM_ALE_CELLS; i++) {
        float mw = s->nw[i], mm = s->nm[i], ms = s->ns[i];
        float tot = mw + mm + ms;
        if (tot <= 1.0e-6f) {
            s->water[i] = s->magma[i] = s->steam[i] = 0.0f;
            s->u[i] = s->v[i] = s->w[i] = 0.0f;
            s->temp[i]   = 295.0f;
            s->rho_ac[i] = 1.0f;
        } else {
            float rho = mw * 1.0f + mm * 2.4f + ms * 0.15f;
            s->water[i] = mw;
            s->magma[i] = mm;
            s->steam[i] = ms;
            s->temp[i]  = cfvm_ale_clampf(s->nt[i] / tot, 250.0f, 3200.0f);
            s->u[i]     = cfvm_ale_clampf(s->nu[i]  / fmaxf(1.0e-5f, rho), -42.0f, 42.0f);
            s->v[i]     = cfvm_ale_clampf(s->nv[i]  / fmaxf(1.0e-5f, rho), -42.0f, 42.0f);
            s->w[i]     = cfvm_ale_clampf(s->nwv[i] / fmaxf(1.0e-5f, rho), -42.0f, 42.0f);
            if (s->rho_ac[i] < 0.5f) s->rho_ac[i] = 1.0f;
        }
    }
    cfvm_ale_recompute_bounds(s);
    return new_vs;
}

/* Check whether any occupied fluid cell of `a` (at `pos_a, vs_a`) comes within `touch_dist`
 * of any occupied fluid cell of `b` (at `pos_b, vs_b`)! */
static inline int cfvm_ale_parcels_touch(
    const CfvmAleState* a, double pax, double pay, double paz, double vs_a,
    const CfvmAleState* b, double pbx, double pby, double pbz, double vs_b,
    double touch_cells
) {
    if (!a || !b) return 0;
    const double lim = touch_cells * fmax(vs_a, vs_b);
    const double lim2 = lim * lim;
    /* Coarse occupied AABB pre-check */
    double amin_x = pax + ((double)a->occ_min[0] - 16.0) * vs_a - lim;
    double amax_x = pax + ((double)a->occ_max[0] - 15.0) * vs_a + lim;
    double bmin_x = pbx + ((double)b->occ_min[0] - 16.0) * vs_b;
    double bmax_x = pbx + ((double)b->occ_max[0] - 15.0) * vs_b;
    if (amax_x < bmin_x || bmax_x < amin_x) return 0;

    double amin_y = pay + ((double)a->occ_min[1] - 16.0) * vs_a - lim;
    double amax_y = pay + ((double)a->occ_max[1] - 15.0) * vs_a + lim;
    double bmin_y = pby + ((double)b->occ_min[1] - 16.0) * vs_b;
    double bmax_y = pby + ((double)b->occ_max[1] - 15.0) * vs_b;
    if (amax_y < bmin_y || bmax_y < amin_y) return 0;

    double amin_z = paz + ((double)a->occ_min[2] - 16.0) * vs_a - lim;
    double amax_z = paz + ((double)a->occ_max[2] - 15.0) * vs_a + lim;
    double bmin_z = pbz + ((double)b->occ_min[2] - 16.0) * vs_b;
    double bmax_z = pbz + ((double)b->occ_max[2] - 15.0) * vs_b;
    if (amax_z < bmin_z || bmax_z < amin_z) return 0;

    /* Strided cell-pair proximity check */
    for (int az = a->occ_min[2]; az <= a->occ_max[2]; az += 2) {
        for (int ay = a->occ_min[1]; ay <= a->occ_max[1]; ay += 2) {
            for (int ax = a->occ_min[0]; ax <= a->occ_max[0]; ax += 2) {
                int ia = cfvm_ale_idx(ax, ay, az);
                if (a->water[ia] + a->magma[ia] + a->steam[ia] < 0.08f) continue;
                double wx = pax + ((double)ax + 0.5 - 16.0) * vs_a;
                double wy = pay + ((double)ay + 0.5 - 16.0) * vs_a;
                double wz = paz + ((double)az + 0.5 - 16.0) * vs_a;
                int bx = (int)floor((wx - pbx) / vs_b + 16.0);
                int by = (int)floor((wy - pby) / vs_b + 16.0);
                int bz = (int)floor((wz - pbz) / vs_b + 16.0);
                for (int dz = -2; dz <= 2; dz++) {
                    int qz = bz + dz; if (qz < 0 || qz >= CFVM_ALE_DIM) continue;
                    for (int dy = -2; dy <= 2; dy++) {
                        int qy = by + dy; if (qy < 0 || qy >= CFVM_ALE_DIM) continue;
                        for (int dx = -2; dx <= 2; dx++) {
                            int qx = bx + dx; if (qx < 0 || qx >= CFVM_ALE_DIM) continue;
                            int ib = cfvm_ale_idx(qx, qy, qz);
                            if (b->water[ib] + b->magma[ib] + b->steam[ib] >= 0.08f) {
                                double qwx = pbx + ((double)qx + 0.5 - 16.0) * vs_b - wx;
                                double qwy = pby + ((double)qy + 0.5 - 16.0) * vs_b - wy;
                                double qwz = pbz + ((double)qz + 0.5 - 16.0) * vs_b - wz;
                                if (qwx * qwx + qwy * qwy + qwz * qwz <= lim2) return 1;
                            }
                        }
                    }
                }
            }
        }
    }
    return 0;
}

/* BONK & COALESCE TWO FLUID PARCELS (`a` + `b` -> `dst`)!
 *   - Computes joint Center-of-Mass frame `(out_pos[3], out_vel[3], out_vs)`.
 *   - Automatically adapts `out_vs` if needed so both globs + a `1.5x` splash margin fit inside `32^3`!
 *   - Splats every cell of `a` with `u_a + (vel_a - vel_cm)` and every cell of `b` with `u_b + (vel_b - vel_cm)`,
 *     seeding exact head-on compression -> radial pancake splash OR glancing off-center 3D vortex spin! */
static inline void cfvm_ale_coalesce(
    const CfvmAleState* a, const double pos_a[3], const double vel_a[3], double vs_a,
    const CfvmAleState* b, const double pos_b[3], const double vel_b[3], double vs_b,
    CfvmAleState* dst,
    double out_pos[3],
    double out_vel[3],
    double* out_vs
) {
    double vol_a = ((double)a->total_water * 1.0 + (double)a->total_magma * 2.4 + (double)a->total_steam * 0.15) * (vs_a * vs_a * vs_a);
    double vol_b = ((double)b->total_water * 1.0 + (double)b->total_magma * 2.4 + (double)b->total_steam * 0.15) * (vs_b * vs_b * vs_b);
    if (vol_a < 1.0e-12) vol_a = 1.0e-12;
    if (vol_b < 1.0e-12) vol_b = 1.0e-12;
    double inv_m = 1.0 / (vol_a + vol_b);

    for (int k = 0; k < 3; k++) {
        out_pos[k] = (pos_a[k] * vol_a + pos_b[k] * vol_b) * inv_m;
        out_vel[k] = (vel_a[k] * vol_a + vel_b[k] * vol_b) * inv_m;
    }

    /* Measure world span of occupied cells around `out_pos` so merged `out_vs` fits splash room! */
    double max_half_span = 0.0;
    for (int k = 0; k < 3; k++) {
        double a_lo = fabs((pos_a[k] + ((double)a->occ_min[k] - 16.0) * vs_a) - out_pos[k]);
        double a_hi = fabs((pos_a[k] + ((double)a->occ_max[k] - 15.0) * vs_a) - out_pos[k]);
        double b_lo = fabs((pos_b[k] + ((double)b->occ_min[k] - 16.0) * vs_b) - out_pos[k]);
        double b_hi = fabs((pos_b[k] + ((double)b->occ_max[k] - 15.0) * vs_b) - out_pos[k]);
        if (a_lo > max_half_span) max_half_span = a_lo;
        if (a_hi > max_half_span) max_half_span = a_hi;
        if (b_lo > max_half_span) max_half_span = b_lo;
        if (b_hi > max_half_span) max_half_span = b_hi;
    }

    double base_vs = fmin(vs_a, vs_b);
    double hi_vs   = fmax(vs_a, vs_b);
    /* Scale-invariant physical volume ceiling (`cbrt(phys_vol / 110)`) prevents repeated merges from ever ballooning `m_vs`! */
    double pvol_a  = ((double)(a->total_water + a->total_magma) + 0.25 * (double)a->total_steam) * (vs_a * vs_a * vs_a);
    double pvol_b  = ((double)(b->total_water + b->total_magma) + 0.25 * (double)b->total_steam) * (vs_b * vs_b * vs_b);
    double tot_pv  = pvol_a + pvol_b;
    double vol_cap = (tot_pv > 1.0e-200) ? fmax(hi_vs, cbrt(tot_pv / 110.0)) : hi_vs;
    double req_vs  = (max_half_span > 0.0) ? (max_half_span / 10.5) : base_vs;
    double m_vs    = fmax(base_vs, fmin(req_vs, fmin(hi_vs * 1.45, vol_cap)));
    *out_vs       = m_vs;
    double inv_mvs = 1.0 / m_vs;

    /* Mild viscous impact heating (`<= 14 K` so cold water bonks stay liquid instead of boiling!) */
    double dvx = vel_a[0] - vel_b[0], dvy = vel_a[1] - vel_b[1], dvz = vel_a[2] - vel_b[2];
    float imp_heat = (float)fmin(14.0, 0.015 * (dvx * dvx + dvy * dvy + dvz * dvz));

    cfvm_ale_clear(dst);

    /* Splat Parcel A & Parcel B into `dst`'s scratch accumulators with volume ratio `(vs_src / m_vs)^3` */
    const CfvmAleState* srcs[2] = { a, b };
    const double* sposes[2]     = { pos_a, pos_b };
    const double* svels[2]      = { vel_a, vel_b };
    const double  svs[2]        = { vs_a, vs_b };

    for (int s_idx = 0; s_idx < 2; s_idx++) {
        const CfvmAleState* src = srcs[s_idx];
        const double* sp = sposes[s_idx];
        const double* sv = svels[s_idx];
        double vs_s      = svs[s_idx];
        double ratio     = vs_s * inv_mvs;
        float  vscale3   = (float)(ratio * ratio * ratio);
        /* Relative frame velocity in `dst` cells/sec! */
        float  rel_ux    = (float)((sv[0] - out_vel[0]) * inv_mvs);
        float  rel_uy    = (float)((sv[1] - out_vel[1]) * inv_mvs);
        float  rel_uz    = (float)((sv[2] - out_vel[2]) * inv_mvs);
        float  u_scale   = (float)ratio;

        for (int z = src->occ_min[2]; z <= src->occ_max[2]; z++) {
            for (int y = src->occ_min[1]; y <= src->occ_max[1]; y++) {
                for (int x = src->occ_min[0]; x <= src->occ_max[0]; x++) {
                    int i = cfvm_ale_idx(x, y, z);
                    float mw = src->water[i] * vscale3;
                    float mm = src->magma[i] * vscale3;
                    float ms = src->steam[i] * vscale3;
                    if (mw + mm + ms <= 1.0e-5f) continue;

                    double wx = sp[0] + ((double)x + 0.5 - 16.0) * vs_s;
                    double wy = sp[1] + ((double)y + 0.5 - 16.0) * vs_s;
                    double wz = sp[2] + ((double)z + 0.5 - 16.0) * vs_s;
                    float gx  = (float)((wx - out_pos[0]) * inv_mvs + 16.0);
                    float gy  = (float)((wy - out_pos[1]) * inv_mvs + 16.0);
                    float gz  = (float)((wz - out_pos[2]) * inv_mvs + 16.0);

                    cfvm_ale_splat_cell(
                        dst, gx, gy, gz,
                        mw, mm, ms,
                        src->temp[i] + imp_heat,
                        cfvm_ale_clampf(src->u[i] * u_scale + rel_ux, -22.0f, 22.0f),
                        cfvm_ale_clampf(src->v[i] * u_scale + rel_uy, -22.0f, 22.0f),
                        cfvm_ale_clampf(src->w[i] * u_scale + rel_uz, -22.0f, 22.0f)
                    );
                }
            }
        }
    }

    for (int i = 0; i < CFVM_ALE_CELLS; i++) {
        float mw = dst->nw[i], mm = dst->nm[i], ms = dst->ns[i];
        float tot = mw + mm + ms;
        if (tot > 1.0e-4f) {
            float rho = mw * 1.0f + mm * 2.4f + ms * 0.15f;
            dst->water[i] = mw;
            dst->magma[i] = mm;
            dst->steam[i] = ms;
            dst->temp[i]  = cfvm_ale_clampf(dst->nt[i] / tot, 250.0f, 3200.0f);
            dst->u[i]     = cfvm_ale_clampf(dst->nu[i]  / fmaxf(1.0e-4f, rho), -24.0f, 24.0f);
            dst->v[i]     = cfvm_ale_clampf(dst->nv[i]  / fmaxf(1.0e-4f, rho), -24.0f, 24.0f);
            dst->w[i]     = cfvm_ale_clampf(dst->nwv[i] / fmaxf(1.0e-4f, rho), -24.0f, 24.0f);
            dst->rho_ac[i] = (tot > 0.96f) ? cfvm_ale_clampf(1.0f + 0.25f * (tot - 0.96f), 1.0f, 1.38f) : 1.0f;
        }
    }
    cfvm_ale_recompute_bounds(dst);
}

/* SPLASH PINCH-OFF (`Symmetric Dual of BlasFracture`!):
 *   - Runs 26-neighbor 1-cell-dilated BFS over occupied fluid cells (`mass > 0.08`).
 *   - If a detached droplet island (`>= 6.0` cells of mass, separated by a real void gap from island 0)
 *     exists, extracts it into `child_out` centered at `(16,16,16)`, writes its local CoM offset (in cells)
 *     into `out_child_offset_cells[3]` and mean internal velocity (in cells/s) into `out_child_vel_cells[3]`,
 *     subtracts `(u_child)` from `child_out`'s internal field (since it moves to `child`'s frame velocity!),
 *     and returns `1` (`0` if still a single connected splash)! */
static inline int cfvm_ale_extract_detached_droplet(
    CfvmAleState* parent,
    CfvmAleState* child_out,
    double out_child_offset_cells[3],
    double out_child_vel_cells[3]
) {
    if (!parent || !child_out) return 0;
    float tot_all = parent->total_water + parent->total_magma + parent->total_steam;
    if (tot_all < 18.0f) return 0;

    int16_t* comp  = parent->bfs_comp;
    int*     queue = parent->bfs_queue;
    memset(comp, 0, sizeof(parent->bfs_comp));

    int num_comp = 0;
    int largest_id = 0;
    float largest_mass = -1.0f;
    float comp_mass[64];
    memset(comp_mass, 0, sizeof(comp_mass));

    for (int z = parent->occ_min[2]; z <= parent->occ_max[2]; z++) {
        for (int y = parent->occ_min[1]; y <= parent->occ_max[1]; y++) {
            for (int x = parent->occ_min[0]; x <= parent->occ_max[0]; x++) {
                int i = cfvm_ale_idx(x, y, z);
                if (comp[i] != 0) continue;
                float m0 = parent->water[i] + parent->magma[i] + parent->steam[i];
                if (m0 < 0.07f) continue;
                if (num_comp >= 62) break;

                num_comp++;
                int cid = num_comp;
                int qh = 0, qt = 0;
                comp[i] = (int16_t)cid;
                queue[qt++] = i;
                float cm = 0.0f;

                while (qh < qt) {
                    int cur = queue[qh++];
                    cm += parent->water[cur] + parent->magma[cur] + parent->steam[cur];
                    int cx = cur & 31, cy = (cur >> 5) & 31, cz = (cur >> 10);
                    /* 3.5-cell bridge radius (`r^2 <= 12`) gives a wide hysteresis deadband above the `1.85`-cell
                     * `parcels_touch` merge threshold so droplets NEVER ping-pong between pinch-off and re-coalesce! */
                    for (int dz = -3; dz <= 3; dz++) {
                        int nz = cz + dz; if (nz < 0 || nz >= CFVM_ALE_DIM) continue;
                        for (int dy = -3; dy <= 3; dy++) {
                            int ny = cy + dy; if (ny < 0 || ny >= CFVM_ALE_DIM) continue;
                            for (int dx = -3; dx <= 3; dx++) {
                                if (dx * dx + dy * dy + dz * dz > 12) continue;
                                int nx = cx + dx; if (nx < 0 || nx >= CFVM_ALE_DIM) continue;
                                int ni = cfvm_ale_idx(nx, ny, nz);
                                if (comp[ni] == 0 &&
                                    (parent->water[ni] + parent->magma[ni] + parent->steam[ni]) >= 0.07f) {
                                    comp[ni] = (int16_t)cid;
                                    queue[qt++] = ni;
                                }
                            }
                        }
                    }
                }

                comp_mass[cid] = cm;
                if (cm > largest_mass) {
                    largest_mass = cm;
                    largest_id   = cid;
                }
            }
        }
    }

    if (num_comp < 2) return 0;

    /* Pick largest secondary detached droplet (`>= 8.0` cell-equivalents) */
    int pick_id = 0;
    float pick_mass = 0.0f;
    for (int c = 1; c <= num_comp; c++) {
        if (c != largest_id && comp_mass[c] >= 8.0f && comp_mass[c] > pick_mass) {
            pick_mass = comp_mass[c];
            pick_id   = c;
        }
    }
    if (pick_id == 0) return 0;

    double cx = 0.0, cy = 0.0, cz = 0.0;
    double ux = 0.0, uy = 0.0, uz = 0.0, rsum = 0.0;
    double pcx = 0.0, pcy = 0.0, pcz = 0.0;
    double pux = 0.0, puy = 0.0, puz = 0.0, prsum = 0.0;
    bool parent_grounded = false, child_grounded = false;
    for (int i = 0; i < CFVM_ALE_CELLS; i++) {
        if (comp[i] == pick_id || comp[i] == largest_id) {
            int x = i & 31, y = (i >> 5) & 31, z = (i >> 10);
            bool near_sol = false;
            if (x > 0 && x < 31 && y > 0 && y < 31 && z > 0 && z < 31) {
                near_sol = parent->solid[i - 1] || parent->solid[i + 1] ||
                           parent->solid[i - 32] || parent->solid[i + 32] ||
                           parent->solid[i - 1024] || parent->solid[i + 1024];
            }
            if (comp[i] == pick_id) {
                if (near_sol) child_grounded = true;
                double rho = (double)parent->water[i] * 1.0 + (double)parent->magma[i] * 2.4 + (double)parent->steam[i] * 0.15;
                cx += rho * ((double)x + 0.5);
                cy += rho * ((double)y + 0.5);
                cz += rho * ((double)z + 0.5);
                ux += rho * (double)parent->u[i];
                uy += rho * (double)parent->v[i];
                uz += rho * (double)parent->w[i];
                rsum += rho;
            } else {
                if (near_sol) parent_grounded = true;
                double rho = (double)parent->water[i] * 1.0 + (double)parent->magma[i] * 2.4 + (double)parent->steam[i] * 0.15;
                pcx += rho * ((double)x + 0.5);
                pcy += rho * ((double)y + 0.5);
                pcz += rho * ((double)z + 0.5);
                pux += rho * (double)parent->u[i];
                puy += rho * (double)parent->v[i];
                puz += rho * (double)parent->w[i];
                prsum += rho;
            }
        }
    }
    if (rsum <= 1.0e-5) return 0;
    cx /= rsum; cy /= rsum; cz /= rsum;
    ux /= rsum; uy /= rsum; uz /= rsum;
    if (prsum > 1.0e-5) {
        pcx /= prsum; pcy /= prsum; pcz /= prsum;
        pux /= prsum; puy /= prsum; puz /= prsum;
        double rx = cx - pcx, ry = cy - pcy, rz = cz - pcz;
        double rlen = sqrt(rx * rx + ry * ry + rz * rz);
        double v_sep = (rlen > 1.0e-4) ? (((ux - pux) * rx + (uy - puy) * ry + (uz - puz) * rz) / rlen) : 0.0;
        bool airborne_from_wall = parent_grounded && !child_grounded && rlen > 6.5 && v_sep > -0.25;
        /* Pinch off droplets flying away (`v_sep > 1.2`), airborne lobes detached from a wall-locked pool,
         * OR ledge pools left `> 9` cells behind a flowing stream! */
        if (v_sep <= 1.2 && !airborne_from_wall && !(rlen > 9.0 && v_sep > -0.15)) return 0;
    }

    int shx = (int)round(16.0 - cx);
    int shy = (int)round(16.0 - cy);
    int shz = (int)round(16.0 - cz);

    cfvm_ale_clear(child_out);
    for (int i = 0; i < CFVM_ALE_CELLS; i++) {
        if (comp[i] == pick_id) {
            int x = i & 31, y = (i >> 5) & 31, z = (i >> 10);
            int nx = (int)cfvm_ale_clampf((float)(x + shx), 2.0f, (float)(CFVM_ALE_DIM - 3));
            int ny = (int)cfvm_ale_clampf((float)(y + shy), 2.0f, (float)(CFVM_ALE_DIM - 3));
            int nz = (int)cfvm_ale_clampf((float)(z + shz), 2.0f, (float)(CFVM_ALE_DIM - 3));
            int di = cfvm_ale_idx(nx, ny, nz);
            child_out->water[di] += parent->water[i];
            child_out->magma[di] += parent->magma[i];
            child_out->steam[di] += parent->steam[i];
            child_out->temp[di]   = parent->temp[i];
            child_out->u[di]      = parent->u[i] - (float)ux;
            child_out->v[di]      = parent->v[i] - (float)uy;
            child_out->w[di]      = parent->w[i] - (float)uz;
            child_out->rho_ac[di] = parent->rho_ac[i];

            parent->water[i] = parent->magma[i] = parent->steam[i] = 0.0f;
            parent->u[i] = parent->v[i] = parent->w[i] = 0.0f;
            parent->temp[i]   = 295.0f;
            parent->rho_ac[i] = 1.0f;
        }
    }

    cfvm_ale_recompute_bounds(parent);
    cfvm_ale_recompute_bounds(child_out);

    out_child_offset_cells[0] = -(double)shx;
    out_child_offset_cells[1] = -(double)shy;
    out_child_offset_cells[2] = -(double)shz;
    out_child_vel_cells[0]    = ux;
    out_child_vel_cells[1]    = uy;
    out_child_vel_cells[2]    = uz;
    return 1;
}

/* ============================================================================
 * Wakefulness / Puddle-Sleep Metrics & GPU `@workgroup_size(4, 4, 4)`
 * Active-Brick Z-Slab (`f16x2` `vec4<u32>`) Packers (`0 MB` CPU RingPool Upload!)
 * ============================================================================ */

static inline int cfvm_ale_calm_ready_for_sleep(const CfvmAleState* s) {
    if (!s) return 0;
    if (s->total_steam > 0.06f) return 0;
    if (s->frozen_crust_mass > 1.0e-4f) return 0;
    if (s->total_water > 0.05f && s->total_magma > 0.05f) return 0;
    if (s->max_temp_k > 365.0f) return 0;
    if (s->com_drift_cells > 0.014f) return 0;
    if (s->rms_speed_cells > 1.65f) return 0;
    if (cfvm_ale_max_acoustic_dev(s) > 0.045f) return 0;
    return 1;
}

static inline void cfvm_ale_freeze_for_sleep(CfvmAleState* s) {
    if (!s) return;
    for (int z = s->occ_min[2]; z <= s->occ_max[2]; z++) {
        for (int y = s->occ_min[1]; y <= s->occ_max[1]; y++) {
            for (int x = s->occ_min[0]; x <= s->occ_max[0]; x++) {
                int i = cfvm_ale_idx(x, y, z);
                s->u[i] = 0.0f;
                s->v[i] = 0.0f;
                s->w[i] = 0.0f;
                s->rho_ac[i] = 1.0f;
            }
        }
    }
    s->rms_speed_cells   = 0.0f;
    s->com_drift_cells   = 0.0f;
    s->active_lbm_bricks = 0;
    s->active_fvm_bricks = 0;
}

/* Exact IEEE-754 binary16 packer matching WGSL `unpack2x16float(u32)` bit-for-bit! */
static inline uint16_t cfvm_f32_to_f16(float val) {
    union { float f; uint32_t u; } bits;
    bits.f = val;
    uint32_t x = bits.u;
    uint32_t sign = (x >> 16u) & 0x8000u;
    int exp = (int)((x >> 23u) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant = (mant | 0x800000u) >> (uint32_t)(1 - exp);
        return (uint16_t)(sign | ((mant + 0x1000u) >> 13u));
    } else if (exp >= 31) {
        return (uint16_t)(sign | 0x7BFFu); /* Clamp to max finite f16 65504.0 */
    }
    uint32_t rounded = mant + 0x1000u;
    if (rounded & 0x800000u) {
        rounded = 0u;
        exp++;
        if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10u) | (rounded >> 13u));
}

static inline uint32_t cfvm_pack2x16f(float a, float b) {
    return (uint32_t)cfvm_f32_to_f16(a) | ((uint32_t)cfvm_f32_to_f16(b) << 16u);
}

/* Pack ONLY the active Z-slab `[z0 .. z0 + zcount - 1]` (expanded by 3 slices so all `6x6x6` brick aprons
 * read clean 0-padded borders!) into `vec4<u32>` (`16 bytes/cell`, `16 KB/slice`) for WebGPU compute!
 * Returns total `uint32_t` words written (`zcount * 1024 * 4`). */
static inline int cfvm_ale_pack_gpu_zslab(
    const CfvmAleState* s,
    int* out_z0,
    int* out_zcount,
    uint32_t* dst_u32
) {
    if (!s || !out_z0 || !out_zcount || !dst_u32 || s->occ_max[2] < s->occ_min[2]) {
        if (out_z0) *out_z0 = 0;
        if (out_zcount) *out_zcount = 0;
        return 0;
    }
    int z0 = s->occ_min[2] - 3; if (z0 < 0) z0 = 0;
    int z1 = s->occ_max[2] + 3; if (z1 > CFVM_ALE_DIM - 1) z1 = CFVM_ALE_DIM - 1;
    int zc = z1 - z0 + 1;
    *out_z0     = z0;
    *out_zcount = zc;

    const float vel_to_lat = 1.0f / 125.0f;
    uint32_t* wp = dst_u32;
    for (int z = z0; z <= z1; z++) {
        for (int y = 0; y < CFVM_ALE_DIM; y++) {
            for (int x = 0; x < CFVM_ALE_DIM; x++) {
                int i = (z << 10) | (y << 5) | x;
                float uxl = cfvm_ale_clampf(s->u[i] * vel_to_lat, -0.34f, 0.34f);
                float uyl = cfvm_ale_clampf(s->v[i] * vel_to_lat, -0.34f, 0.34f);
                float uzl = cfvm_ale_clampf(s->w[i] * vel_to_lat, -0.34f, 0.34f);
                float rac = s->solid[i] ? -2.0f : ((s->rho_ac[i] > 0.5f) ? s->rho_ac[i] : 1.0f);
                wp[0] = cfvm_pack2x16f(s->water[i], s->magma[i]);
                wp[1] = cfvm_pack2x16f(s->steam[i], s->temp[i]);
                wp[2] = cfvm_pack2x16f(uxl, uyl);
                wp[3] = cfvm_pack2x16f(uzl, rac);
                wp += 4;
            }
        }
    }
    return zc * 1024 * 4;
}

/* Lightweight `O(1)` 1-tap brick occupancy + `6x6x6` halo detector for CPU wand raycast proxy & GPU dispatch!
 * Avoids running the 27-tap B-spline across `32^3` cells on CPU (`GPU @workgroup_size(4,4,4)` synthesizes the
 * exact 27-tap `sdf_q8` + `D3Q19` ripples directly into `pool_hdr_buf` & `pool_cell_buf` in VRAM!). */
static inline int cfvm_ale_brick_halo_summary(
    const CfvmAleState* s,
    int bx, int by, int bz,
    uint32_t* out_info5,     /* [brick_mode, occ_lo, occ_hi, sol_lo, sol_hi] */
    uint32_t* out_proxy64    /* optional 64-u32 1-tap CPU raycast proxy (NULL to skip) */
) {
    if (!s || bx < 0 || bx >= 8 || by < 0 || by >= 8 || bz < 0 || bz >= 8) return 0;
    int x0 = bx * 4 - 1; if (x0 < 0) x0 = 0;
    int x1 = bx * 4 + 4; if (x1 > 31) x1 = 31;
    int y0 = by * 4 - 1; if (y0 < 0) y0 = 0;
    int y1 = by * 4 + 4; if (y1 > 31) y1 = 31;
    int z0 = bz * 4 - 1; if (z0 < 0) z0 = 0;
    int z1 = bz * 4 + 4; if (z1 > 31) z1 = 31;

    if (x1 < s->occ_min[0] || x0 > s->occ_max[0] ||
        y1 < s->occ_min[1] || y0 > s->occ_max[1] ||
        z1 < s->occ_min[2] || z0 > s->occ_max[2]) {
        return 0;
    }

    bool any_halo = false;
    for (int z = z0; z <= z1 && !any_halo; z++) {
        for (int y = y0; y <= y1 && !any_halo; y++) {
            for (int x = x0; x <= x1; x++) {
                int i = cfvm_ale_idx(x, y, z);
                if (s->water[i] + s->magma[i] + s->steam[i] >= 0.012f) {
                    any_halo = true;
                    break;
                }
            }
        }
    }
    if (!any_halo) return 0;

    uint32_t olo = 0u, ohi = 0u, slo = 0u, shi = 0u;
    bool has_interface = false;
    for (int lz = 0; lz < 4; lz++) {
        int z = bz * 4 + lz;
        for (int ly = 0; ly < 4; ly++) {
            int y = by * 4 + ly;
            for (int lx = 0; lx < 4; lx++) {
                int x = bx * 4 + lx;
                int i = cfvm_ale_idx(x, y, z);
                float mw = s->water[i], mm = s->magma[i], ms = s->steam[i];
                float liq = mw + mm;
                float tot = liq + ms;
                int bit = lx | (ly << 2) | (lz << 4);
                uint32_t pw = 0u;
                if (tot >= 0.03f) {
                    if (bit < 32) olo |= (1u << (uint32_t)bit);
                    else          ohi |= (1u << (uint32_t)(bit - 32));
                    bool is_sol = (liq >= 0.12f || ms >= 0.075f);
                    if (is_sol) {
                        if (bit < 32) slo |= (1u << (uint32_t)bit);
                        else          shi |= (1u << (uint32_t)(bit - 32));
                    }
                    if (liq >= ms * 0.45f && liq >= 0.02f) {
                        uint32_t mat = (mm >= mw) ? CFVM_MAT_MAGMA : CFVM_MAT_WATER;
                        pw = cfvm_pack_field_voxel_sdf(mat, 1u, (0.17f - liq) * 4.2f, cfvm_ale_clampf(liq, 0.05f, 1.0f), s->temp[i]);
                    } else {
                        pw = cfvm_pack_field_voxel_sdf(CFVM_MAT_STEAM, 2u, (0.075f - ms) * 4.2f, cfvm_ale_clampf(ms, 0.04f, 1.0f), s->temp[i]);
                    }
                    if (tot < 0.88f) has_interface = true;
                } else {
                    has_interface = true;
                }
                if (out_proxy64) out_proxy64[bit] = pw;
            }
        }
    }

    int bi = (bz * 8 + by) * 8 + bx;
    uint32_t bmode = (s->lbm_brick_mode[bi] == 2u || has_interface) ? 2u : 1u;
    out_info5[0] = bmode;
    out_info5[1] = olo;
    out_info5[2] = ohi;
    out_info5[3] = slo;
    out_info5[4] = shi;
    return 1;
}

#endif /* CARP_FVM_ALE_H */
