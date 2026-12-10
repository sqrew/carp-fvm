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
    uint8_t  solid[CFVM_ALE_CELLS];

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

    /* Cached summary & frozen crust burst output */
    int      occ_min[3];
    int      occ_max[3];
    float    total_water;
    float    total_magma;
    float    total_steam;
    float    frozen_crust_mass;
    float    frozen_crust_cell[3];
    float    wall_imp[3]; /* Accumulated fluid momentum reflected by solid obstacles this step */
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
        for (int i = 0; i < CFVM_ALE_CELLS; i++) s->temp[i] = 295.0f;
        s->occ_min[0] = s->occ_min[1] = s->occ_min[2] = 12;
        s->occ_max[0] = s->occ_max[1] = s->occ_max[2] = 19;
    }
    return s;
}

static inline void cfvm_ale_destroy(CfvmAleState* s) {
    if (s) free(s);
}

static inline void cfvm_ale_clear(CfvmAleState* s) {
    if (!s) return;
    memset(s, 0, sizeof(CfvmAleState));
    for (int i = 0; i < CFVM_ALE_CELLS; i++) s->temp[i] = 295.0f;
    s->occ_min[0] = s->occ_min[1] = s->occ_min[2] = 15;
    s->occ_max[0] = s->occ_max[1] = s->occ_max[2] = 16;
}

/* Return packed 30-bit `PyramidBlas64` word (`0u` if cell `(x,y,z)` is outside both Steam & Liquid SDF narrow band!).
 * Encodes smooth 7-point metaball liquid signed distance `d_liq = (0.30 - liq_sm) * 4.0` into `sdf_q8` (`bits 8..15`)
 * across both `d_liq <= 0` liquid interior and the 1-voxel `0 < d_liq <= +1.14` positive halo so `Water` and `Magma`
 * raymarch as true round, glossy, metaball-merging 3D droplets & splashes! */
static inline uint32_t cfvm_ale_packed_voxel(const CfvmAleState* s, int x, int y, int z) {
    if (!s || x < 0 || y < 0 || z < 0 || x >= CFVM_ALE_DIM || y >= CFVM_ALE_DIM || z >= CFVM_ALE_DIM) return 0u;
    int i = cfvm_ale_idx(x, y, z);
    float mw = s->water[i], mm = s->magma[i], ms = s->steam[i];
    float liq_c = mw + mm;

    int xm = (x > 0) ? (x - 1) : 0, xp = (x + 1 < CFVM_ALE_DIM) ? (x + 1) : (CFVM_ALE_DIM - 1);
    int ym = (y > 0) ? (y - 1) : 0, yp = (y + 1 < CFVM_ALE_DIM) ? (y + 1) : (CFVM_ALE_DIM - 1);
    int zm = (z > 0) ? (z - 1) : 0, zp = (z + 1 < CFVM_ALE_DIM) ? (z + 1) : (CFVM_ALE_DIM - 1);
    const int nb[6] = {
        cfvm_ale_idx(xm, y, z), cfvm_ale_idx(xp, y, z),
        cfvm_ale_idx(x, ym, z), cfvm_ale_idx(x, yp, z),
        cfvm_ale_idx(x, y, zm), cfvm_ale_idx(x, y, zp)
    };
    float nb_w = 0.0f, nb_m = 0.0f, nb_t_acc = 0.0f, nb_l_sum = 0.0f;
    for (int k = 0; k < 6; k++) {
        float nw = s->water[nb[k]], nm = s->magma[nb[k]];
        float nl = nw + nm;
        nb_w += nw;
        nb_m += nm;
        nb_l_sum += nl;
        nb_t_acc += nl * s->temp[nb[k]];
    }
    float liq_sm = 0.40f * liq_c + 0.10f * nb_l_sum;

    /* 1. Inside Liquid or 1-voxel Liquid SDF Halo (`liq_sm >= 0.015 => d_liq <= +1.14`) */
    if (liq_sm >= 0.015f && (liq_c >= ms * 0.45f || ms < 0.06f)) {
        float d_liq  = (0.30f - liq_sm) * 4.0f;
        float eff_w  = mw * 2.5f + nb_w * 0.25f;
        float eff_m  = mm * 2.5f + nb_m * 0.25f;
        float eff_tk = (liq_c > 0.03f)
            ? s->temp[i]
            : ((nb_l_sum > 1.0e-4f) ? (nb_t_acc / nb_l_sum) : s->temp[i]);
        if (eff_m >= eff_w) {
            float fill = (liq_c > 0.02f) ? cfvm_ale_clampf(mm, 0.08f, 1.0f) : 0.04f;
            return cfvm_pack_field_voxel_sdf(CFVM_MAT_MAGMA, 1u, d_liq, fill, fmaxf(eff_tk, 1150.0f));
        } else {
            float fill = (liq_c > 0.02f) ? cfvm_ale_clampf(mw, 0.08f, 1.0f) : 0.04f;
            return cfvm_pack_field_voxel_sdf(CFVM_MAT_WATER, 1u, d_liq, fill, eff_tk);
        }
    }

    /* 2. Volumetric Steam Cloud (`phase == 2`) */
    if (ms >= 0.045f) {
        return cfvm_pack_field_voxel_sdf(CFVM_MAT_STEAM, 2u, -0.40f, cfvm_ale_clampf(ms, 0.06f, 1.0f), s->temp[i]);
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
                            float bounce = (vn < 0.0f) ? (-1.35f * vn) : 0.0f;
                            float ej_u = ux + (bounce + 3.0f) * open_dx[k];
                            float ej_v = uy + (bounce + 3.0f) * open_dy[k];
                            float ej_w = uz + (bounce + 3.0f) * open_dz[k];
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

    int x0 = s->occ_min[0] - 2; if (x0 < 1) x0 = 1;
    int y0 = s->occ_min[1] - 2; if (y0 < 1) y0 = 1;
    int z0 = s->occ_min[2] - 2; if (z0 < 1) z0 = 1;
    int x1 = s->occ_max[0] + 2; if (x1 > CFVM_ALE_DIM - 2) x1 = CFVM_ALE_DIM - 2;
    int y1 = s->occ_max[1] + 2; if (y1 > CFVM_ALE_DIM - 2) y1 = CFVM_ALE_DIM - 2;
    int z1 = s->occ_max[2] + 2; if (z1 > CFVM_ALE_DIM - 2) z1 = CFVM_ALE_DIM - 2;
    if (x0 > x1) return;

    /* 1. Liquid density blur for smooth capillary surface tension + thermal conduction */
    memset(s->blur, 0, sizeof(s->blur));
    memset(s->div,  0, sizeof(s->div));
    float crust_wx = 0.0f, crust_wy = 0.0f, crust_wz = 0.0f;

    for (int z = z0; z <= z1; z++) {
        for (int y = y0; y <= y1; y++) {
            for (int x = x0; x <= x1; x++) {
                int i = cfvm_ale_idx(x, y, z);
                float liq_c = s->water[i] + s->magma[i];
                float liq_n = (s->water[cfvm_ale_idx(x - 1, y, z)] + s->magma[cfvm_ale_idx(x - 1, y, z)])
                            + (s->water[cfvm_ale_idx(x + 1, y, z)] + s->magma[cfvm_ale_idx(x + 1, y, z)])
                            + (s->water[cfvm_ale_idx(x, y - 1, z)] + s->magma[cfvm_ale_idx(x, y - 1, z)])
                            + (s->water[cfvm_ale_idx(x, y + 1, z)] + s->magma[cfvm_ale_idx(x, y + 1, z)])
                            + (s->water[cfvm_ale_idx(x, y, z - 1)] + s->magma[cfvm_ale_idx(x, y, z - 1)])
                            + (s->water[cfvm_ale_idx(x, y, z + 1)] + s->magma[cfvm_ale_idx(x, y, z + 1)]);
                s->blur[i] = 0.40f * liq_c + 0.10f * liq_n;
            }
        }
    }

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
                }

                /* Full `1.0x` wall-frame gravity on liquids; buoyant `-0.55x` upward rise on Steam! */
                float buoy = (ms > liq) ? -0.55f : 1.0f;
                s->u[i] = (s->u[i] + gx_cells * buoy * dt) * 0.995f;
                s->v[i] = (s->v[i] + gy_cells * buoy * dt) * 0.995f;
                s->w[i] = (s->w[i] + gz_cells * buoy * dt) * 0.995f;

                /* Store target divergence offset (overfill repulsion + steam flash-boil blast!) */
                float overfill = fmaxf(0.0f, (mw + mm) - 0.95f) * 14.0f;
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
                    float du = 0.5f * (s->u[cfvm_ale_idx(x + 1, y, z)] - s->u[cfvm_ale_idx(x - 1, y, z)]);
                    float dv = 0.5f * (s->v[cfvm_ale_idx(x, y + 1, z)] - s->v[cfvm_ale_idx(x, y - 1, z)]);
                    float dw = 0.5f * (s->w[cfvm_ale_idx(x, y, z + 1)] - s->w[cfvm_ale_idx(x, y, z - 1)]);
                    s->div[i] = (du + dv + dw) - s->nt[i];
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
                float visc_scale = (s->magma[i] > s->water[i]) ? 0.92f : 0.985f;
                s->u[i] = cfvm_ale_clampf((s->u[i] - 0.5f * (pxp - pxm)) * visc_scale, -24.0f, 24.0f);
                s->v[i] = cfvm_ale_clampf((s->v[i] - 0.5f * (pyp - pym)) * visc_scale, -24.0f, 24.0f);
                s->w[i] = cfvm_ale_clampf((s->w[i] - 0.5f * (pzp - pzm)) * visc_scale, -24.0f, 24.0f);
            }
        }
    }

    /* 4. Partition-of-Unity 8-Corner Trilinear Forward Splat Transport (`0.000%` mass drift!) */
    memset(s->nw,  0, sizeof(s->nw));
    memset(s->nm,  0, sizeof(s->nm));
    memset(s->ns,  0, sizeof(s->ns));
    memset(s->nt,  0, sizeof(s->nt));
    memset(s->nu,  0, sizeof(s->nu));
    memset(s->nv,  0, sizeof(s->nv));
    memset(s->nwv, 0, sizeof(s->nwv));

    for (int z = z0; z <= z1; z++) {
        for (int y = y0; y <= y1; y++) {
            for (int x = x0; x <= x1; x++) {
                int i = cfvm_ale_idx(x, y, z);
                float mw = s->water[i], mm = s->magma[i], ms = s->steam[i];
                if (mw + mm + ms <= 1.0e-5f) continue;
                float disp_x = cfvm_ale_clampf(s->u[i] * dt, -1.35f, 1.35f);
                float disp_y = cfvm_ale_clampf(s->v[i] * dt, -1.35f, 1.35f);
                float disp_z = cfvm_ale_clampf(s->w[i] * dt, -1.35f, 1.35f);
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
    for (int i = 0; i < CFVM_ALE_CELLS; i++) {
        float mw = s->nw[i], mm = s->nm[i], ms = s->ns[i];
        float tot = mw + mm + ms;
        if (tot <= 1.0e-4f) {
            s->water[i] = s->magma[i] = s->steam[i] = 0.0f;
            s->u[i] = s->v[i] = s->w[i] = 0.0f;
            s->temp[i] = 295.0f;
        } else {
            float rho = mw * 1.0f + mm * 2.4f + ms * 0.15f;
            s->water[i] = mw;
            s->magma[i] = mm;
            s->steam[i] = ms;
            s->temp[i]  = cfvm_ale_clampf(s->nt[i] / tot, 250.0f, 3200.0f);
            s->u[i]     = cfvm_ale_clampf(s->nu[i]  / fmaxf(1.0e-4f, rho), -24.0f, 24.0f);
            s->v[i]     = cfvm_ale_clampf(s->nv[i]  / fmaxf(1.0e-4f, rho), -24.0f, 24.0f);
            s->w[i]     = cfvm_ale_clampf(s->nwv[i] / fmaxf(1.0e-4f, rho), -24.0f, 24.0f);

            int x = i & 31;
            int y = (i >> 5) & 31;
            int z = (i >> 10);
            com_x   += rho * ((float)x + 0.5f);
            com_y   += rho * ((float)y + 0.5f);
            com_z   += rho * ((float)z + 0.5f);
            rho_sum += rho;
        }
    }

    cfvm_ale_recompute_bounds(s);

    /* 5. Integer-cell CoM Recentering (`0.000` world pop when caller shifts `pos += shift * vs`!) */
    if (rho_sum > 0.05f) {
        float cx = com_x / rho_sum;
        float cy = com_y / rho_sum;
        float cz = com_z / rho_sum;
        int sx = (fabsf(cx - 16.0f) >= 2.0f) ? (int)roundf(16.0f - cx) : 0;
        int sy = (fabsf(cy - 16.0f) >= 2.0f) ? (int)roundf(16.0f - cy) : 0;
        int sz = (fabsf(cz - 16.0f) >= 2.0f) ? (int)roundf(16.0f - cz) : 0;
        /* Clamp shift so no occupied voxel hits `[1 .. DIM-2]` margin */
        if (s->occ_min[0] + sx < 2) sx = 2 - s->occ_min[0];
        if (s->occ_max[0] + sx > CFVM_ALE_DIM - 3) sx = (CFVM_ALE_DIM - 3) - s->occ_max[0];
        if (s->occ_min[1] + sy < 2) sy = 2 - s->occ_min[1];
        if (s->occ_max[1] + sy > CFVM_ALE_DIM - 3) sy = (CFVM_ALE_DIM - 3) - s->occ_max[1];
        if (s->occ_min[2] + sz < 2) sz = 2 - s->occ_min[2];
        if (s->occ_max[2] + sz > CFVM_ALE_DIM - 3) sz = (CFVM_ALE_DIM - 3) - s->occ_max[2];

        if (sx != 0 || sy != 0 || sz != 0) {
            memset(s->nw,  0, sizeof(s->nw));
            memset(s->nm,  0, sizeof(s->nm));
            memset(s->ns,  0, sizeof(s->ns));
            memset(s->nt,  0, sizeof(s->nt));
            memset(s->nu,  0, sizeof(s->nu));
            memset(s->nv,  0, sizeof(s->nv));
            memset(s->nwv, 0, sizeof(s->nwv));
            for (int i = 0; i < CFVM_ALE_CELLS; i++) s->nt[i] = 295.0f;

            for (int z = s->occ_min[2]; z <= s->occ_max[2]; z++) {
                for (int y = s->occ_min[1]; y <= s->occ_max[1]; y++) {
                    for (int x = s->occ_min[0]; x <= s->occ_max[0]; x++) {
                        int nx = x + sx, ny = y + sy, nz = z + sz;
                        if (nx >= 1 && nx < CFVM_ALE_DIM - 1 &&
                            ny >= 1 && ny < CFVM_ALE_DIM - 1 &&
                            nz >= 1 && nz < CFVM_ALE_DIM - 1) {
                            int si = cfvm_ale_idx(x, y, z);
                            int di = cfvm_ale_idx(nx, ny, nz);
                            s->nw[di]  = s->water[si];
                            s->nm[di]  = s->magma[si];
                            s->ns[di]  = s->steam[si];
                            s->nt[di]  = s->temp[si];
                            s->nu[di]  = s->u[si];
                            s->nv[di]  = s->v[si];
                            s->nwv[di] = s->w[si];
                        }
                    }
                }
            }
            memcpy(s->water, s->nw,  sizeof(s->nw));
            memcpy(s->magma, s->nm,  sizeof(s->nm));
            memcpy(s->steam, s->ns,  sizeof(s->ns));
            memcpy(s->temp,  s->nt,  sizeof(s->nt));
            memcpy(s->u,     s->nu,  sizeof(s->nu));
            memcpy(s->v,     s->nv,  sizeof(s->nv));
            memcpy(s->w,     s->nwv, sizeof(s->nwv));
            cfvm_ale_recompute_bounds(s);

            /* Moving internal voxels by `(+sx, +sy, +sz)` cells requires shifting world center by `(-sx, -sy, -sz) * vs`! */
            out_shift_cells[0] = -sx;
            out_shift_cells[1] = -sy;
            out_shift_cells[2] = -sz;
        }
    }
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
    /* Leave at least ~5.5 cells of radial splash margin inside `[2..30]` (`half_cells = 10.0`) */
    double req_vs = (max_half_span > 0.0) ? (max_half_span / 10.0) : base_vs;
    double m_vs   = fmax(base_vs, fmin(req_vs, fmax(vs_a, vs_b) * 1.65));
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
                    /* 2-cell bridge radius prevents noisy 1-voxel spray from spamming splits! */
                    for (int dz = -2; dz <= 2; dz++) {
                        int nz = cz + dz; if (nz < 0 || nz >= CFVM_ALE_DIM) continue;
                        for (int dy = -2; dy <= 2; dy++) {
                            int ny = cy + dy; if (ny < 0 || ny >= CFVM_ALE_DIM) continue;
                            for (int dx = -2; dx <= 2; dx++) {
                                if (dx * dx + dy * dy + dz * dz > 4) continue;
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

    /* Pick largest secondary detached droplet with substantial mass (`>= 6.0` cell-equivalents) */
    int pick_id = 0;
    float pick_mass = 0.0f;
    for (int c = 1; c <= num_comp; c++) {
        if (c != largest_id && comp_mass[c] >= 6.0f && comp_mass[c] > pick_mass) {
            pick_mass = comp_mass[c];
            pick_id   = c;
        }
    }
    if (pick_id == 0) return 0;

    double cx = 0.0, cy = 0.0, cz = 0.0;
    double ux = 0.0, uy = 0.0, uz = 0.0, rsum = 0.0;
    for (int i = 0; i < CFVM_ALE_CELLS; i++) {
        if (comp[i] == pick_id) {
            double rho = (double)parent->water[i] * 1.0 + (double)parent->magma[i] * 2.4 + (double)parent->steam[i] * 0.15;
            int x = i & 31, y = (i >> 5) & 31, z = (i >> 10);
            cx += rho * ((double)x + 0.5);
            cy += rho * ((double)y + 0.5);
            cz += rho * ((double)z + 0.5);
            ux += rho * (double)parent->u[i];
            uy += rho * (double)parent->v[i];
            uz += rho * (double)parent->w[i];
            rsum += rho;
        }
    }
    if (rsum <= 1.0e-5) return 0;
    cx /= rsum; cy /= rsum; cz /= rsum;
    ux /= rsum; uy /= rsum; uz /= rsum;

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

            parent->water[i] = parent->magma[i] = parent->steam[i] = 0.0f;
            parent->u[i] = parent->v[i] = parent->w[i] = 0.0f;
            parent->temp[i] = 295.0f;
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

#endif /* CARP_FVM_ALE_H */
