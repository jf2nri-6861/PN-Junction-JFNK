/* JFNK5_precond_sor.c - [patch128] split of JFNK5.c (original lines 1151..1622) */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <fenv.h>
#pragma STDC FENV_ACCESS ON
#include <OMP.h>
#include "exp.h"
#include "sub.h"
#include "JFNK.h"
#include "JFNK5_internal.h"


void CarrierLine121(double * RES v, double * RES w, double * RES U, AppData *data, int dir)
{
    const double cy = 1.0/(data->dy*data->dy);
    const double cz = 1.0/(data->dz*data->dz);
    const size_t stride = (dir == 1) ? NX : (NX * NY);
    const size_t nlen   = (dir == 1) ? NY : NZ;
    const size_t lines  = (dir == 1) ? (NX * NZ) : (NX * NY);
    const double coff   = (dir == 1) ? cy : cz;
    if (nlen > (size_t)NX_MAX_PRECOND) return;
    if (line_w121 == 0.0) return;
#ifdef OMP
    #pragma omp parallel for schedule(static,4)
#endif
    for (size_t line = 0; line < lines; line++) {
        size_t ii = line % NX, kk = line / NX;
        size_t base = (dir == 1) ? (ii + kk * (NX * NY)) : (ii + kk * NX);
        double dgn[NX_MAX_PRECOND], lon[NX_MAX_PRECOND], upn[NX_MAX_PRECOND], rgn[NX_MAX_PRECOND];
        double dgp[NX_MAX_PRECOND], lop[NX_MAX_PRECOND], upp[NX_MAX_PRECOND], rgp[NX_MAX_PRECOND];
        double soll[NX_MAX_PRECOND], solp[NX_MAX_PRECOND];
        int    idx12[NX_MAX_PRECOND];
        int cnt = 0, m;
        for (size_t p = 0; p < nlen; p++) {
            size_t id = base + p * stride;
            if (data->is_boundary[id]) continue;
            double Vi = U[id], fni = U[id + N3], fpi = U[id + 2*N3];
            double ns = fmax(1e-15, fmin(safe_exp(Vi - fni), 1e12));
            double ps = fmax(1e-15, fmin(safe_exp(fpi - Vi),  1e12));
            size_t xix = (ii < NX - 1) ? ii : (NX - 2);
            size_t xmx = (xix > 0) ? (xix - 1) : 0;
            double cxp = 1.0/(data->hx[xix] * data->vol[xix]);
            double cxm = 1.0/(data->hx[xmx] * data->vol[xix]);
            double Vn[6];                                   /* the six face potentials, walls mirrored */
            Vn[0] = U[(ii + 1 < NX) ? id + 1 : id];
            Vn[1] = U[(ii > 0)      ? id - 1 : id];
            if (dir == 1) {
                Vn[2] = U[(p + 1 < nlen) ? id + stride  : id];
                Vn[3] = U[(p > 0)        ? id - stride  : id];
                Vn[4] = U[(kk + 1 < NZ)  ? id + NX*NY   : id];
                Vn[5] = U[(kk > 0)       ? id - NX*NY   : id];
            } else {
                /* [patch121c] dir=2 sweeps run along z, so id +/- NX steps in y and the wall guard
                 * must use the y index (kk = line/NX), NOT ii.  With kk==0 and ii>0 the old form
                 * computed id - NX on size_t and underflowed to a huge index = SIGSEGV. */
                Vn[2] = U[(kk + 1 < NY)  ? id + NX      : id];
                Vn[3] = U[(kk > 0)       ? id - NX      : id];
                Vn[4] = U[(p + 1 < nlen) ? id + stride  : id];
                Vn[5] = U[(p > 0)        ? id - stride  : id];
            }
            double cc[6] = {cxp, cxm, cy, cy, cz, cz};
            double Sn = 0.0, Sp = 0.0;
            for (int q = 0; q < 6; q++) {
                double dV = Vi - Vn[q];
                Sn += cc[q] * Bernoulli( dV);
                Sp += cc[q] * Bernoulli(-dV);
            }
            if (!(fabs(Sn) > 0.0)) Sn = cxp + cxm + 2.0*(cy + cz);
            if (!(fabs(Sp) > 0.0)) Sp = cxp + cxm + 2.0*(cy + cz);
            double srh = ns * ps / TauSRH;
            if (srh_sign73) srh = -srh;
            m = cnt++; idx12[m] = (int)p;
            dgn[m] = -ns * Sn + srh;
            dgp[m] =  ps * Sp - srh;
            if (d_ratio85 != 1.0) dgp[m] = ps * Sp * d_ratio85 - srh;
            lon[m] = upn[m] = lop[m] = upp[m] = 0.0;
            if (p + 1 < nlen) {
                size_t jp = id + stride;
                double dV = Vi - U[jp];
                double nj = fmax(1e-15, fmin(safe_exp(U[jp] - U[jp + N3]), 1e12));
                double pj = fmax(1e-15, fmin(safe_exp(U[jp + 2*N3] - U[jp]), 1e12));
                upn[m] =  coff * Bernoulli(-dV) * nj;
                upp[m] = -coff * Bernoulli( dV) * pj;
                if (d_ratio85 != 1.0) upp[m] = -coff * Bernoulli( dV) * pj * d_ratio85;
            }
            if (p > 0) {
                size_t jm = id - stride;
                double dV = Vi - U[jm];
                double nj = fmax(1e-15, fmin(safe_exp(U[jm] - U[jm + N3]), 1e12));
                double pj = fmax(1e-15, fmin(safe_exp(U[jm + 2*N3] - U[jm]), 1e12));
                lon[m] =  coff * Bernoulli(-dV) * nj;
                lop[m] = -coff * Bernoulli( dV) * pj;
                if (d_ratio85 != 1.0) lop[m] = -coff * Bernoulli( dV) * pj * d_ratio85;
            }
            rgn[m] = w[id + N3];
            rgp[m] = w[id + 2*N3];
        }
        if (cnt == 0) continue;
        for (int q = 1; q < cnt; q++) {                       /* Thomas, electron row */
            if (fabs(dgn[q-1]) < 1e-300) { lon[q] = 0.0; continue; }
            double t = lon[q] / dgn[q-1];
            dgn[q] -= t * upn[q-1];  rgn[q] -= t * rgn[q-1];
        }
        soll[cnt-1] = (fabs(dgn[cnt-1]) > 1e-300) ? rgn[cnt-1] / dgn[cnt-1] : 0.0;
        for (int q = cnt - 2; q >= 0; q--)
            soll[q] = (fabs(dgn[q]) > 1e-300) ? (rgn[q] - upn[q] * soll[q+1]) / dgn[q] : 0.0;
        for (int q = 1; q < cnt; q++) {                       /* Thomas, hole row */
            if (fabs(dgp[q-1]) < 1e-300) { lop[q] = 0.0; continue; }
            double t = lop[q] / dgp[q-1];
            dgp[q] -= t * upp[q-1];  rgp[q] -= t * rgp[q-1];
        }
        solp[cnt-1] = (fabs(dgp[cnt-1]) > 1e-300) ? rgp[cnt-1] / dgp[cnt-1] : 0.0;
        for (int q = cnt - 2; q >= 0; q--)
            solp[q] = (fabs(dgp[q]) > 1e-300) ? (rgp[q] - upp[q] * solp[q+1]) / dgp[q] : 0.0;
        for (int q = 0; q < cnt; q++) {
            size_t id = base + (size_t)idx12[q] * stride;
            double an = line_w121 * soll[q], ap = line_w121 * solp[q];
            if (!isfinite(an)) an = 0.0;
            if (!isfinite(ap)) ap = 0.0;
            v[id + N3]     += an;                             /* ADDITIVE, as in patch98 mode 5 */
            v[id + 2 * N3] += ap;
        }
    }
}

/* =====================================================================
 * [patch121b/d]  軽く回す point block SOR over the FULL 7-point 3x3 stencil.
 *
 * SOR_SWEEPS (0..8, default 0 = off):   z <- z + omega * Aii^-1 ( w - A z )
 *   A is the full local block matrix, i.e. it KEEPS the y/z off-diagonal blocks that the line
 *   preconditioner lumps into the diagonal (72% of the row in the coarse bulk, measured), and
 *   the line solve supplies the warm start.  Measured on the graded mainline (0->1.00 Vt,
 *   GMRES_M=600, TOL_KRYLOV=1e-5, NTHREADS=3): mean Krylov 218.1 -> 116.5 with ONE sweep
 *   (wall 169.9 s -> 62.1 s); k=2 gives 98.5 (72.6 s) and k=4 gives 89.3 (87.7 s), so the
 *   marginal gain saturates while the sweep cost grows linearly.
 *
 * [patch121d] two changes that make a sweep cheaper, so k can grow where it still pays:
 *   (1) the coefficients and the 3x3 block inverses depend only on U, and U is FROZEN inside
 *       one JFNK_GMRES_20 call -> build them ONCE per call (SOR_Cache121) and reuse them for
 *       every Krylov vector and every sweep.  Cache = 36 doubles per node (10 MB at NX=140),
 *       freed at exit with free() (patch120 allocator rule).
 *   (2) SOR_ORDER selects the sweep ordering:
 *         0 = red-black on (ii+jj+kk) parity      - race-free, strided access, half skipped
 *         1 = wavefront: colour = (jj+kk) parity, x lexicographic IN PLACE.  y/z neighbours
 *             always belong to the opposite colour (read-only while this colour is updated)
 *             and each x-row is handled by a single thread, so this is race-free too, touches
 *             memory contiguously and relaxes along x like Gauss-Seidel.
 * ===================================================================== */

/* built once per JFNK_GMRES_20 call (U is frozen for the whole Arnoldi loop) */
void SOR_Cache121(double * RES U, AppData *data)
{
    if (sor_sweeps121 <= 0) return;
    if (sor_n121 < N3) {
        free(sor_c121); free(sor_a121); free(sor_ai121);
        sor_c121  = (double *)malloc(N3 * 30 * sizeof(double));
        sor_a121  = (double *)malloc(N3 *  9 * sizeof(double));
        sor_ai121 = (double *)malloc(N3 *  9 * sizeof(double));
        sor_n121  = (sor_c121 && sor_a121 && sor_ai121) ? N3 : 0;
        if (sor_n121 == 0) {
            printf(" [patch121d] could not allocate the SOR coefficient cache for %d nodes -> SOR disabled\n", (int)N3);
            sor_sweeps121 = 0;
            return;
        }
    }
    const double cy = 1.0/(data->dy*data->dy);
    const double cz = 1.0/(data->dz*data->dz);
    const double gam = data->gamma;
#ifdef OMP
    #pragma omp parallel for schedule(static,512)
#endif
    for (long long nn = 0; nn < (long long)N3; nn++) {
        size_t id = (size_t)nn;
        double *c  = sor_c121  + id * 30;
        double *a  = sor_a121  + id *  9;
        double *ai = sor_ai121 + id *  9;
        if (data->is_boundary[id]) {                        /* contact rows: identity, no coupling */
            for (int q = 0; q < 30; q++) c[q] = 0.0;
            for (int q = 0; q < 9; q++) { a[q] = 0.0; ai[q] = ((q % 4) == 0) ? 1.0 : 0.0; }
            continue;
        }
        size_t ii = id % NX, jj = (id / NX) % NY, kk = id / (NX * NY);
        double Vi = U[id], fni = U[id + N3], fpi = U[id + 2*N3];
        double ns = fmax(1e-15, fmin(safe_exp(Vi - fni), 1e12));
        double ps = fmax(1e-15, fmin(safe_exp(fpi - Vi),  1e12));
        double cxp = 1.0/(data->hx[ii]   * data->vol[ii]);   /* graded: same faces as the residual */
        double cxm = 1.0/(data->hx[ii-1] * data->vol[ii]);
        double cc[6] = {cxp, cxm, cy, cy, cz, cz};
        size_t nb[6]; int ok[6];
        nb[0] = id + 1;     ok[0] = (ii + 1 < NX);
        nb[1] = id - 1;     ok[1] = (ii > 0);
        nb[2] = id + NX;    ok[2] = (jj + 1 < NY);
        nb[3] = id - NX;    ok[3] = (jj > 0);
        nb[4] = id + NX*NY; ok[4] = (kk + 1 < NZ);
        nb[5] = id - NX*NY; ok[5] = (kk > 0);
        double Sn = 0.0, Sp = 0.0;
        for (int q = 0; q < 6; q++) {
            double dV = Vi - (ok[q] ? U[nb[q]] : Vi);        /* wall = self = zero flux, as in the residual */
            Sn += cc[q] * Bernoulli( dV);
            Sp += cc[q] * Bernoulli(-dV);
        }
        if (!(fabs(Sn) > 0.0)) Sn = cxp + cxm + 2.0*(cy + cz);
        if (!(fabs(Sp) > 0.0)) Sp = cxp + cxm + 2.0*(cy + cz);
        double srh = ns * ps / TauSRH;
        if (srh_sign73) srh = -srh;
        double Aii[3][3], Ai[3][3];
        for (int x = 0; x < 3; x++) for (int y = 0; y < 3; y++) Aii[x][y] = 0.0;
        Aii[0][0] = (-(cxp + cxm) - 2.0*(cy + cz)) - gam*(ns + ps);
        Aii[0][1] =  gam * ns;
        Aii[0][2] =  gam * ps;
        Aii[1][1] = -ns * Sn + srh;
        Aii[1][2] = -srh;
        Aii[2][1] =  srh;
        Aii[2][2] =  ps * Sp - srh;
        if (d_ratio85 != 1.0) Aii[2][2] = ps * Sp * d_ratio85 - srh;
        for (int x = 0; x < 3; x++) for (int y = 0; y < 3; y++) a[x*3 + y] = Aii[x][y];
        for (int q = 0; q < 6; q++) {                        /* off-diagonal MATRIX entries (the sweep subtracts them) */
            if (!ok[q]) { c[q*5] = 0.0; c[q*5+1] = 0.0; c[q*5+2] = 0.0; c[q*5+3] = 0.0; c[q*5+4] = 0.0; continue; }
            size_t jd = nb[q];
            double dV = Vi - U[jd];
            double nj = fmax(1e-15, fmin(safe_exp(U[jd] - U[jd + N3]), 1e12));
            double pj = fmax(1e-15, fmin(safe_exp(U[jd + 2*N3] - U[jd]), 1e12));
            if (d_ratio85 != 1.0) pj *= d_ratio85;
            c[q*5    ] =  cc[q];
            c[q*5 + 1] =  cc[q] * Bernoulli(-dV) * nj;
            c[q*5 + 2] = -cc[q] * Bernoulli( dV) * pj;
            /* [patch122a] the potential column of the carrier rows, gauge form (Basis B) - exactly
             * the entries patch57 writes as Bb/Cc[m][1][0], [2][0] for the x-neighbours (1395-1398),
             * with cc[q] in place of cxp/cxm so y/z faces are covered too.  PREC_OFFDIAG left these
             * out of M entirely; SOR_FULLBLOCK=1 uses them, which makes the sweep a true block GS. */
            c[q*5 + 3] =  cc[q] * ( -ns * dBernoulli( dV) - nj * dBernoulli(-dV) );
            c[q*5 + 4] =  cc[q] * (  ps * dBernoulli(-dV) + pj * dBernoulli( dV) );
        }
        if (!Inv3x3_local(Aii, Ai)) {
            for (int x = 0; x < 3; x++) Aii[x][x] += (fabs(Aii[x][x]) > 1.0) ? Aii[x][x] : 1.0;
            if (!Inv3x3_local(Aii, Ai)) {
                for (int x = 0; x < 3; x++) for (int y = 0; y < 3; y++) Ai[x][y] = (x == y) ? 1.0 : 0.0;
            }
        }
        for (int x = 0; x < 3; x++) for (int y = 0; y < 3; y++) ai[x*3 + y] = Ai[x][y];
    }
}

/* one node update of  z <- z + omega * Aii^-1 ( w - A z )  using the frozen cache */
#define SOR_NODE121(idn) do {                                                        \
        const double *c_  = sor_c121  + (size_t)(idn) * 30;                           \
        const double *a_  = sor_a121  + (size_t)(idn) *  9;                           \
        const double *ai_ = sor_ai121 + (size_t)(idn) *  9;                           \
        size_t ii_ = ((size_t)(idn)) % NX, jj_ = (((size_t)(idn)) / NX) % NY, kk_ = ((size_t)(idn)) / (NX * NY); \
        double z0 = v[(idn)], z1 = v[(idn) + N3], z2 = v[(idn) + 2*N3];                \
        double r0 = w[(idn)]         - (a_[0]*z0 + a_[1]*z1 + a_[2]*z2);                \
        double r1 = w[(idn) + N3]    - (a_[3]*z0 + a_[4]*z1 + a_[5]*z2);                \
        double r2 = w[(idn) + 2*N3]  - (a_[6]*z0 + a_[7]*z1 + a_[8]*z2);                \
        if (ii_ + 1 < NX) { size_t j_ = (size_t)(idn) + 1;                              \
            r0 -= c_[0]*v[j_];            r1 -= c_[1]*v[j_ + N3];   r2 -= c_[2]*v[j_ + 2*N3]; \
            if (fb121) { r1 -= c_[3]*v[j_]; r2 -= c_[4]*v[j_]; } }                       \
        if (ii_ > 0)      { size_t j_ = (size_t)(idn) - 1;                              \
            r0 -= c_[5]*v[j_];            r1 -= c_[6]*v[j_ + N3];   r2 -= c_[7]*v[j_ + 2*N3]; \
            if (fb121) { r1 -= c_[8]*v[j_]; r2 -= c_[9]*v[j_]; } }                        \
        if (jj_ + 1 < NY) { size_t j_ = (size_t)(idn) + NX;                             \
            r0 -= c_[10]*v[j_];           r1 -= c_[11]*v[j_ + N3];  r2 -= c_[12]*v[j_ + 2*N3]; \
            if (fb121) { r1 -= c_[13]*v[j_]; r2 -= c_[14]*v[j_]; } }                      \
        if (jj_ > 0)      { size_t j_ = (size_t)(idn) - NX;                             \
            r0 -= c_[15]*v[j_];           r1 -= c_[16]*v[j_ + N3];  r2 -= c_[17]*v[j_ + 2*N3]; \
            if (fb121) { r1 -= c_[18]*v[j_]; r2 -= c_[19]*v[j_]; } }                       \
        if (kk_ + 1 < NZ) { size_t j_ = (size_t)(idn) + NX*NY;                          \
            r0 -= c_[20]*v[j_];           r1 -= c_[21]*v[j_ + N3];  r2 -= c_[22]*v[j_ + 2*N3]; \
            if (fb121) { r1 -= c_[23]*v[j_]; r2 -= c_[24]*v[j_]; } }                      \
        if (kk_ > 0)      { size_t j_ = (size_t)(idn) - NX*NY;                          \
            r0 -= c_[25]*v[j_];           r1 -= c_[26]*v[j_ + N3];  r2 -= c_[27]*v[j_ + 2*N3]; \
            if (fb121) { r1 -= c_[28]*v[j_]; r2 -= c_[29]*v[j_]; } }                      \
        double u0 = om121 * (ai_[0]*r0 + ai_[1]*r1 + ai_[2]*r2);                        \
        double u1 = om121 * (ai_[3]*r0 + ai_[4]*r1 + ai_[5]*r2);                        \
        double u2 = om121 * (ai_[6]*r0 + ai_[7]*r1 + ai_[8]*r2);                        \
        if (!isfinite(u0)) u0 = 0.0;                                                    \
        if (!isfinite(u1)) u1 = 0.0;                                                    \
        if (!isfinite(u2)) u2 = 0.0;                                                    \
        v[(idn)]         += u0;                                                          \
        v[(idn) + N3]    += u1;                                                          \
        v[(idn) + 2*N3]  += u2;                                                          \
    } while (0)

void BlockSOR121(double * RES w, double *v, double * RES U, AppData *data)
{
    const double om121 = sor_omega121;
    const int fb121 = sor_fullblock121;
    (void)U;
    if (sor_sweeps121 <= 0 || sor_c121 == NULL) return;
    for (int sweep = 0; sweep < sor_sweeps121; sweep++) {
        if (sor_order121 == 0) {                                   /* red-black */
            for (int colour = 0; colour < 2; colour++) {
#ifdef OMP
                #pragma omp parallel for schedule(static,512)
#endif
                for (long long nn = 0; nn < (long long)N3; nn++) {
                    size_t id = (size_t)nn;
                    if (data->is_boundary[id]) continue;
                    size_t ii = id % NX, jj = (id / NX) % NY, kk = id / (NX * NY);
                    if ((int)((ii + jj + kk) & 1) != colour) continue;
                    SOR_NODE121(id);
                }
            }
        } else {                                                    /* wavefront: GS along x */
            for (int colour = 0; colour < 2; colour++) {
#ifdef OMP
                #pragma omp parallel for schedule(static,1)
#endif
                for (long long row = 0; row < (long long)(NY * NZ); row++) {
                    size_t jj = (size_t)row % NY, kk = (size_t)row / NY;
                    if ((int)((jj + kk) & 1) != colour) continue;
                    size_t base = kk * (NX * NY) + jj * NX;
                    for (size_t ii = 1; ii + 1 < NX; ii++) SOR_NODE121(base + ii);
                }
            }
        }
    }
}
#undef SOR_NODE121

/* =====================================================================
 * [patch122b] 案A: 「ポアソン先行・ガメル 1 ステップ」= block Gauss-Seidel / Schur 補完近似。
 *
 *   delta V  : 前処理が既に作り出した v[id]（x-line 解 + patch98/121 のライン補正の後）を使う。
 *   rhs 補正 : 各キャリア行の右辺から、6 面の A[1][0] / A[2][0]（ゲージ形 Basis B、
 *              patch57 が Bb/Cc[m][1][0],[2][0] に書く項と同じ微分、cy/cz 版も同形式）を
 *              delta V で引く。
 *   再求解   : キャリア行だけを、x-line と同一の 3 対角（対角 Aa[1][1]、上 Bb[1][1]、下 Cc[1][1]）
 *              で Thomas 求解し、gs_weight122（env GS_WEIGHT）で減衰して v に加える。
 *
 * A_NV は右辺にしか現れない（inverse されるブロックは現状のまま）ので、同じ項を対角ブロック内へ
 * 入れた PREC_OFFDIAG=2（measured worse）と違い、対角優位を崩さない。コストは x-line 1 回分の
 * スカラー Thomas が増えるだけ（作業配列はスレッド内スタック、TOTAL_DIM 確保なし）。
 * ===================================================================== */
void GummelSchur122(double * RES w, double *v, double * RES U, AppData *data)
{
    const double cy = 1.0/(data->dy*data->dy);
    const double cz = 1.0/(data->dz*data->dz);
    const size_t lines = NY * NZ;
    if (gs_weight122 == 0.0) return;
    if (NX > (size_t)NX_MAX_PRECOND) return;
#ifdef OMP
    #pragma omp parallel for schedule(static,4)
#endif
    for (size_t line = 0; line < lines; line++) {
        size_t jj = line % NY, kk = line / NY;
        size_t base = jj * NX + kk * (NX * NY);
        double dgn[NX_MAX_PRECOND], lon[NX_MAX_PRECOND], upn[NX_MAX_PRECOND], rgn[NX_MAX_PRECOND];
        double dgp[NX_MAX_PRECOND], lop[NX_MAX_PRECOND], upp[NX_MAX_PRECOND], rgp[NX_MAX_PRECOND];
        double soln[NX_MAX_PRECOND], solp[NX_MAX_PRECOND];
        int    idx12[NX_MAX_PRECOND];
        int cnt = 0, m;
        for (size_t i = 1; i + 1 < NX; i++) {
            size_t id = base + i;
            if (data->is_boundary[id]) continue;
            double Vi = U[id], fni = U[id + N3], fpi = U[id + 2*N3];
            double ns = fmax(1e-15, fmin(safe_exp(Vi - fni), 1e12));
            double ps = fmax(1e-15, fmin(safe_exp(fpi - Vi),  1e12));
            double cxp = 1.0/(data->hx[i]   * data->vol[i]);
            double cxm = 1.0/(data->hx[i-1] * data->vol[i]);
            double cc[6] = {cxp, cxm, cy, cy, cz, cz};
            size_t nb[6]; int ok[6];
            nb[0] = id + 1;     ok[0] = 1;
            nb[1] = id - 1;     ok[1] = 1;
            nb[2] = id + NX;    ok[2] = (jj + 1 < NY);
            nb[3] = id - NX;    ok[3] = (jj > 0);
            nb[4] = id + NX*NY; ok[4] = (kk + 1 < NZ);
            nb[5] = id - NX*NY; ok[5] = (kk > 0);
            double Sn = 0.0, Sp = 0.0;
            for (int q = 0; q < 6; q++) {
                double dV = Vi - (ok[q] ? U[nb[q]] : Vi);
                Sn += cc[q] * Bernoulli( dV);
                Sp += cc[q] * Bernoulli(-dV);
            }
            if (!(fabs(Sn) > 0.0)) Sn = cxp + cxm + 2.0*(cy + cz);
            if (!(fabs(Sp) > 0.0)) Sp = cxp + cxm + 2.0*(cy + cz);
            double srh = ns * ps / TauSRH;
            if (srh_sign73) srh = -srh;
            m = cnt++; idx12[m] = (int)i;
            dgn[m] = -ns * Sn + srh;
            dgp[m] =  ps * Sp - srh;
            if (d_ratio85 != 1.0) dgp[m] = ps * Sp * d_ratio85 - srh;
            lon[m] = upn[m] = lop[m] = upp[m] = 0.0;
            if (i > 1) {
                double dV = Vi - U[id - 1];
                double nj = fmax(1e-15, fmin(safe_exp(U[id-1] - U[id-1 + N3]), 1e12));
                double pj = fmax(1e-15, fmin(safe_exp(U[id-1 + 2*N3] - U[id-1]), 1e12));
                lon[m] =  cxm * Bernoulli(-dV) * nj;
                lop[m] = -cxm * Bernoulli( dV) * pj;
                if (d_ratio85 != 1.0) lop[m] = -cxm * Bernoulli( dV) * pj * d_ratio85;
            }
            if (i + 2 < NX) {
                double dV = Vi - U[id + 1];
                double nj = fmax(1e-15, fmin(safe_exp(U[id+1] - U[id+1 + N3]), 1e12));
                double pj = fmax(1e-15, fmin(safe_exp(U[id+1 + 2*N3] - U[id+1]), 1e12));
                upn[m] =  cxp * Bernoulli(-dV) * nj;
                upp[m] = -cxp * Bernoulli( dV) * pj;
                if (d_ratio85 != 1.0) upp[m] = -cxp * Bernoulli( dV) * pj * d_ratio85;
            }
            /* rhs = w - A_NV deltaV   (deltaV = the Poisson component the preconditioner already produced) */
            double rn = w[id + N3], rp = w[id + 2*N3];
            for (int q = 0; q < 6; q++) {
                if (!ok[q]) continue;
                size_t jd = nb[q];
                double dV = Vi - U[jd];
                double nj = fmax(1e-15, fmin(safe_exp(U[jd] - U[jd + N3]), 1e12));
                double pj = fmax(1e-15, fmin(safe_exp(U[jd + 2*N3] - U[jd]), 1e12));
                rn -= cc[q] * ( -ns * dBernoulli( dV) - nj * dBernoulli(-dV) ) * v[jd];
                rp -= cc[q] * (  ps * dBernoulli(-dV) + pj * dBernoulli( dV) ) * v[jd];
            }
            rgn[m] = rn; rgp[m] = rp;
        }
        if (cnt == 0) continue;
        for (int q = 1; q < cnt; q++) {
            if (fabs(dgn[q-1]) < 1e-300) { lon[q] = 0.0; continue; }
            double t = lon[q] / dgn[q-1];
            dgn[q] -= t * upn[q-1];  rgn[q] -= t * rgn[q-1];
        }
        soln[cnt-1] = (fabs(dgn[cnt-1]) > 1e-300) ? rgn[cnt-1] / dgn[cnt-1] : 0.0;
        for (int q = cnt - 2; q >= 0; q--)
            soln[q] = (fabs(dgn[q]) > 1e-300) ? (rgn[q] - upn[q] * soln[q+1]) / dgn[q] : 0.0;
        for (int q = 1; q < cnt; q++) {
            if (fabs(dgp[q-1]) < 1e-300) { lop[q] = 0.0; continue; }
            double t = lop[q] / dgp[q-1];
            dgp[q] -= t * upp[q-1];  rgp[q] -= t * rgp[q-1];
        }
        solp[cnt-1] = (fabs(dgp[cnt-1]) > 1e-300) ? rgp[cnt-1] / dgp[cnt-1] : 0.0;
        for (int q = cnt - 2; q >= 0; q--)
            solp[q] = (fabs(dgp[q]) > 1e-300) ? (rgp[q] - upp[q] * solp[q+1]) / dgp[q] : 0.0;
        for (int q = 0; q < cnt; q++) {
            size_t id = base + (size_t)idx12[q];
            double an = gs_weight122 * soln[q], ap = gs_weight122 * solp[q];
            if (!isfinite(an)) an = 0.0;
            if (!isfinite(ap)) ap = 0.0;
            v[id + N3]     += an;
            v[id + 2 * N3] += ap;
        }
    }
}

/* ===================================================================== *
 * [patch123a] x-line 因子の呼出単位キャッシュ
 *
 * 調査で確認した事実(JFNK5.c 現行、行番号は patch122 適用後):
 *   ・ApplyBlockDiagonalPreconditioner は Krylov ベクトル 1 本ごとに呼ばれる(1816 / 2050 近傍)。
 *   ・係数構築(1469-1576)と前方消去の係数部分(1579-1605)は U とメッシュにしか依存しない。
 *     右辺 dd(=w の写像)と dd[m] -= E_m dd[m-1]、後退代入だけが w に依存する。
 *   ・U は GMRES 呼出内で書き換えられない(摂動は U_perturbed 2071、残差評価もそこへ対するもの 2083)。
 *   ・したがってノードあたりの safe_exp 2 回 + Bernoulli 12 回(sub.c:153 は通常領域で exp を使う)
 *     + Inv3x3_local + 3x3 積が、呼出あたり (actual_m - 1) 回重複している。
 *     実測(g50_sor): GMRES 呼出 1455 回、平均 actual_m 152.4 -> 重複係数 ~152。
 *
 * 方式: 因子 (Ai = 消去済み対角ブロックの逆, Bb = 消去で変更されない上ブロック,
 *       E_m = Cc[m]·Ai[m-1] = 右辺の前方スイープの乗数) をノード・スロットに保存し、
 *       適用相では dd と後退代入だけを走る。演算順序は既存コードと同一なので
 *       結果は逐bit一致するはずで、それは actual_m 系列の一致と IV SHA の一致で検証する。
 *
 * env XLINE_CACHE = 0 (既定, 既存パスそのまま) / 1 (GMRES 呼出ごとに再構築) / 2 (U の指紋比較で
 * 呼出をまたいで再利用)。row_eq51 (patch51/52) は右側にもスケーリングを掛けるため、
 * 有効時は既存パスへ退避する(既定 off)。JAC_DIAG(patch50) の診断は既存パスでのみ出力。
 * ===================================================================== */

