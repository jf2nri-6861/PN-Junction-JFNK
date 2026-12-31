/* JFNK5_precond_lines.c - [patch128] split of JFNK5.c (original lines 784..1150) */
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

void PrecondLineYZ92(double * RES w, double *v, double * RES U, AppData *data, int dir, int po94)
{
    const double cx = 1.0/(data->dx*data->dx);
    const double cy = 1.0/(data->dy*data->dy);
    const double cz = 1.0/(data->dz*data->dz);
    const double gam = data->gamma;
    const size_t stride = (dir == 1) ? NX : (NX * NY);
    const size_t nlen   = (dir == 1) ? NY : NZ;
    const size_t lines  = (dir == 1) ? (NX * NZ) : (NX * NY);
    const double coff   = (dir == 1) ? cy : cz;
    if (nlen > (size_t)NX_MAX_PRECOND) return;      /* scratch ceiling guard */
#ifdef OMP
    #pragma omp parallel for schedule(static,4)
#endif
    for (size_t line = 0; line < lines; line++) {
        size_t ii = line % NX, kk = line / NX;
        size_t base = (dir == 1) ? (ii + kk * (NX * NY)) : (ii + kk * NX);   /* patch98b: dir=2 (z-lines) USED to be ii + kk*(NX*NY) - OUT OF BOUNDS for NY>1.  [patch119c] both sites (779 and 911) now carry the corrected form above: dir=1 -> lines=NX*NZ, kk<NZ; dir=2 -> lines=NX*NY, kk<NY, stride=NX*NY, so id = ii + kk*NX + p*NX*NY <= N3-1.  The shipped YZ=2/4 measurements (patch92/94: collapse/SIGFPE) were taken with the corrupt index and remain INVALID as numerical evidence; modes 1..4 stay default-off and now warn (patch119b). */
        double Aa[NX_MAX_PRECOND][3][3], Bb[NX_MAX_PRECOND][3][3], Cc[NX_MAX_PRECOND][3][3], Ai[NX_MAX_PRECOND][3][3];
        double E_[3][3], xr[NX_MAX_PRECOND][3];
        double dd[NX_MAX_PRECOND][3];
        int    idx_[NX_MAX_PRECOND];
        int cnt = 0, m;
        /* pinned (contact) entries: identity */
        for (size_t p = 0; p < nlen; p++) {
            size_t id = base + p * stride;
            if (!data->is_boundary[id]) continue;
            v[id] = w[id]; v[id + N3] = w[id + N3]; v[id + 2 * N3] = w[id + 2 * N3];
        }
        for (size_t p = 0; p < nlen; p++) {
            size_t id = base + p * stride;
            if (data->is_boundary[id]) continue;
            double Vi = U[id], fni = U[id + N3], fpi = U[id + 2 * N3];
            double ns = fmax(1e-15, fmin(safe_exp(Vi - fni), 1e12));
            double ps = fmax(1e-15, fmin(safe_exp(fpi - Vi),  1e12));
            size_t ip = (dir == 1) ? (((p + 1 < nlen) ? id + stride : id)) : (((p + 1 < nlen) ? id + stride : id));
            size_t im = ((p > 0) ? id - stride : id);
            double Vn[6];
            Vn[0] = U[(id + 1 < N3) ? id + 1 : id];  Vn[1] = U[(id > 0) ? id - 1 : id];
            if (dir == 1) { Vn[2] = U[ip]; Vn[3] = U[im]; Vn[4] = U[(kk + 1 < NZ) ? id + NX*NY : id]; Vn[5] = U[(kk > 0) ? id - NX*NY : id]; }
            else          { Vn[2] = U[(kk + 1 < NY) ? id + NX : id]; Vn[3] = U[(kk > 0) ? id - NX : id]; Vn[4] = U[ip]; Vn[5] = U[im]; }   /* [patch121c] dir=2: id +/- NX is the y step and kk is the y index; guarding it by ii underflowed (id - NX with kk==0) = the SIGSEGV measured for PREC_YZ=2/4 */
            /* the x interval belongs to the node's x index (ii), not to the running index of the line */
            size_t xix = (ii < NX - 1) ? ii : (NX - 2);
            size_t xmx = (xix > 0) ? (xix - 1) : 0;   /* patch92fix: hx and vol are NX-length, indexed by the x index (JFNK4.c:1496-1497) */
            double cxp = 1.0/(data->hx[xix] * data->vol[xix]);
            double cxm = 1.0/(data->hx[xmx] * data->vol[xix]);
            double cc[6] = {cxp, cxm, cy, cy, cz, cz};
            double Sn = 0.0, Sp = 0.0;
            for (int q = 0; q < 6; q++) {
                double dV = Vi - Vn[q];
                Sn += cc[q] * Bernoulli( dV);
                Sp += cc[q] * Bernoulli(-dV);
            }
            if (!(fabs(Sn) > 0.0)) Sn = cx + cy + cz;
            if (!(fabs(Sp) > 0.0)) Sp = cx + cy + cz;
            double srh = ns * ps / TauSRH;
            if (srh_sign73) srh = -srh;
            m = cnt++;  idx_[m] = (int)p;
            for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++) { Aa[m][r][c] = 0.0; Bb[m][r][c] = 0.0; Cc[m][r][c] = 0.0; }
            Aa[m][0][0] = (-(cxp + cxm) - 2.0*((dir == 1) ? (cz + coff) : (cy + coff))) - gam * (ns + ps);
            Aa[m][0][1] =  gam * ns;
            Aa[m][0][2] =  gam * ps;
            Aa[m][1][1] = -ns * Sn + srh;
            Aa[m][1][2] = -srh;
            Aa[m][2][1] =  srh;
            Aa[m][2][2] =  ps * Sp - srh;
            if (d_ratio85 != 1.0) Aa[m][2][2] = ps * Sp * d_ratio85 - srh;
            dd[m][0] = w[id];  dd[m][1] = w[id + N3];  dd[m][2] = w[id + 2 * N3];
            if (p + 1 < nlen) {                       /* upper block in the sweep direction */
                size_t jp = id + stride;
                double dV = Vi - U[jp];
                double nj = fmax(1e-15, fmin(safe_exp(U[jp] - U[jp + N3]), 1e12));
                double pj = fmax(1e-15, fmin(safe_exp(U[jp + 2*N3] - U[jp]), 1e12));
                Bb[m][0][0] =  coff;
                if (!po94) {                            /* patch94: PREC_YZ=3/4 -> zero the carrier off-diagonal rows */
                    Bb[m][1][1] =  coff * Bernoulli(-dV) * nj;
                    Bb[m][2][2] = -coff * Bernoulli( dV) * pj;
                    if (d_ratio85 != 1.0) Bb[m][2][2] = -coff * Bernoulli( dV) * pj * d_ratio85;
                }
            }
            if (p > 0) {                              /* lower block in the sweep direction */
                size_t jm = id - stride;
                double dV = Vi - U[jm];
                double nj = fmax(1e-15, fmin(safe_exp(U[jm] - U[jm + N3]), 1e12));
                double pj = fmax(1e-15, fmin(safe_exp(U[jm + 2*N3] - U[jm]), 1e12));
                Cc[m][0][0] =  coff;
                if (!po94) {                            /* patch94: carrier rows keep diagonal-only coupling */
                    Cc[m][1][1] =  coff * Bernoulli(-dV) * nj;
                    Cc[m][2][2] = -coff * Bernoulli( dV) * pj;
                    if (d_ratio85 != 1.0) Cc[m][2][2] = -coff * Bernoulli( dV) * pj * d_ratio85;
                }
            }
        }
        if (cnt == 0) continue;
        for (m = 0; m < cnt; m++) {
            if (m > 0) {
                for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++) {
                    double s = 0.0; for (int t = 0; t < 3; t++) s += Cc[m][r][t] * Ai[m-1][t][c]; E_[r][c] = s;
                }
                for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++) {
                    double s = 0.0; for (int t = 0; t < 3; t++) s += E_[r][t] * Bb[m-1][t][c]; Aa[m][r][c] -= s;
                }
                for (int r = 0; r < 3; r++) {
                    double s = 0.0; for (int t = 0; t < 3; t++) s += E_[r][t] * dd[m-1][t]; dd[m][r] -= s;
                }
            }
            if (!Inv3x3_local(Aa[m], Ai[m])) {
                for (int r = 0; r < 3; r++) Aa[m][r][r] += (fabs(Aa[m][r][r]) > 1.0) ? Aa[m][r][r] : 1.0;
                if (!Inv3x3_local(Aa[m], Ai[m])) {
                    for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++) Ai[m][r][c] = (r == c) ? 1.0 : 0.0;
                }
            }
        }
        for (m = cnt - 1; m >= 0; m--) {
            for (int r = 0; r < 3; r++) {
                double s = dd[m][r];
                if (m + 1 < cnt) for (int c = 0; c < 3; c++) s -= Bb[m][r][c] * xr[m+1][c];
                xr[m][r] = s;
            }
            for (int r = 0; r < 3; r++) {
                double s = 0.0; for (int c = 0; c < 3; c++) s += Ai[m][r][c] * xr[m][c];
                if (!isfinite(s)) s = 0.0;
                xr[m][r] = s;
            }
            size_t id = base + (size_t)idx_[m] * stride;
            v[id] = xr[m][0]; v[id + N3] = xr[m][1]; v[id + 2 * N3] = xr[m][2];
        }
    }
}
/* patch98: PREC_YZ=5 - ADDITIVE scalar Poisson-row line correction after the x-line block
 * solve: M^-1 = Mx^-1 + Pv Ty^-1 Pv^T (y) + Pv Tz^-1 Pv^T (z).  Only the V (Poisson) row is
 * touched; carrier rows keep the shipped x-line operator, so the near-null shifts measured
 * for the 3x3 y/z products (section 76) are not amplified.  No 3x3 inverses along y/z -
 * the patch94 SIGFPE (Inv3x3_local) cannot occur here. */

void YLine_Apply123(double * RES v, double * RES w, AppData *data, int dir);   /* [patch123b] */

void ScalarVLine98(double * RES v, double * RES w, double * RES U, AppData *data, int dir)
{
    const double cy = 1.0/(data->dy*data->dy);
    const double cz = 1.0/(data->dz*data->dz);
    const double gam = data->gamma;
    const size_t stride = (dir == 1) ? NX : (NX * NY);
    const size_t nlen   = (dir == 1) ? NY : NZ;
    const size_t lines  = (dir == 1) ? (NX * NZ) : (NX * NY);
    const double coff   = (dir == 1) ? cy : cz;
    if (nlen > (size_t)NX_MAX_PRECOND) return;
    /* [patch123b] factors built once per GMRES call -> apply the rhs only */
    if (yline_cache123 && yl_valid123[(dir == 1) ? 0 : 1]) { YLine_Apply123(v, w, data, dir); return; }
#ifdef OMP
    #pragma omp parallel for schedule(static,4)
#endif
    for (size_t line = 0; line < lines; line++) {
        size_t ii = line % NX, kk = line / NX;
        size_t base = (dir == 1) ? (ii + kk * (NX * NY)) : (ii + kk * NX);   /* patch98fix: z-lines are indexed by y (kk<NY) with stride NX*NY.  [patch119c] the old NOTE here claimed "PrecondLineYZ92 keeps the wrong dir=2 form" - that is no longer true: PrecondLineYZ92 (line 779) uses this same corrected expression, and both were checked against the index ranges (dir=2: lines=NX*NY, p<NZ, id<=N3-1).  YZ=2/4 remain unvalidated/rejected; see patch119b for the startup warning. */
        double dg[NX_MAX_PRECOND], lo[NX_MAX_PRECOND], up[NX_MAX_PRECOND], rg[NX_MAX_PRECOND];
        int idx98[NX_MAX_PRECOND];
        int cnt = 0;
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
            int m = cnt++; idx98[m] = (int)p;
            lo[m] = (p > 0) ? coff : 0.0;
            up[m] = (p + 1 < nlen) ? coff : 0.0;
            dg[m] = (-(cxp + cxm) - 2.0*((dir == 1) ? (cz + coff) : (cy + coff))) - gam * (ns + ps);
            rg[m] = w[id];
        }
        if (cnt == 0) continue;
        for (int m = 1; m < cnt; m++) {
            if (fabs(dg[m-1]) < 1e-300) { lo[m] = 0.0; continue; }
            double t = lo[m] / dg[m-1];
            dg[m] -= t * up[m-1];
            rg[m] -= t * rg[m-1];
        }
        double sol98[NX_MAX_PRECOND];
        sol98[cnt-1] = (fabs(dg[cnt-1]) > 1e-300) ? rg[cnt-1] / dg[cnt-1] : 0.0;
        for (int m = cnt - 2; m >= 0; m--)
            sol98[m] = (fabs(dg[m]) > 1e-300) ? (rg[m] - up[m] * sol98[m+1]) / dg[m] : 0.0;
        for (int m = 0; m < cnt; m++)
            v[base + (size_t)idx98[m] * stride] += sol98[m];
    }
}

/* =====================================================================
 * [patch123b] y/z ライン(ScalarVLine98)の因子キャッシュ。
 *
 * 123a と同じ根拠: dg / lo / up は U とメッシュにしか依存せず、右辺 rg(=w の Poisson 行)だけが
 * Krylov ベクトルごとに変わる。Thomas の前方スイープでできる dg'(m) = dg[m] - t_m*up[m-1] と
 * 乗数 t_m = lo[m]/dg[m-1] を保存しておけば、ベクトルごとに必要なのは
 *   rg[m] -= t_m*rg[m-1]  と 後退代入 だけ。演算順序は既存と同一なので結果は逐bit一致する。
 * |dg[m-1]| < 1e-300 の分岐は lo[m]=0 として continue するだけなので t_m=0 として保存すれば
 * 完全に同一の挙動になる。env YLINE_CACHE=1 で有効(既定 0 = 既存パス)。
 * ===================================================================== */
void YLine_Free123(void)
{
    for (int d = 0; d < 2; d++) {
        free(yl_dg123[d]); yl_dg123[d] = NULL;
        free(yl_up123[d]); yl_up123[d] = NULL;
        free(yl_t123[d]);  yl_t123[d]  = NULL;
        free(yl_idx123[d]); yl_idx123[d] = NULL;
        free(yl_cnt123[d]); yl_cnt123[d] = NULL;
        yl_valid123[d] = 0; yl_lines123[d] = 0; yl_len123[d] = 0;
    }
}

int YLine_Alloc123(void)
{
    if (yl_lines123[0] == (size_t)(NX * NZ) && yl_lines123[1] == (size_t)(NX * NY)) return 1;
    YLine_Free123();
    size_t nl[2] = { (size_t)(NX * NZ), (size_t)(NX * NY) };
    size_t ln[2] = { NY, NZ };
    for (int d = 0; d < 2; d++) {
        if (ln[d] > (size_t)NX_MAX_PRECOND) { yline_cache123 = 0; return 0; }
        yl_dg123[d]  = (double *)malloc(N3 * sizeof(double));
        yl_up123[d]  = (double *)malloc(N3 * sizeof(double));
        yl_t123[d]   = (double *)malloc(N3 * sizeof(double));
        yl_idx123[d] = (int *)   malloc(nl[d] * ln[d] * sizeof(int));
        yl_cnt123[d] = (int *)   malloc(nl[d] * sizeof(int));
        yl_lines123[d] = nl[d]; yl_len123[d] = ln[d];
        if (!yl_dg123[d] || !yl_up123[d] || !yl_t123[d] || !yl_idx123[d] || !yl_cnt123[d]) {
            printf(" [patch123b] y/z line cache could not be allocated -> y/z cache disabled\n");
            YLine_Free123(); yline_cache123 = 0; return 0;
        }
    }
    return 1;
}

void YLine_Factors123(double * RES U, AppData *data, int dir)
{
    int d = (dir == 1) ? 0 : 1;
    const double cy = 1.0/(data->dy*data->dy);
    const double cz = 1.0/(data->dz*data->dz);
    const double gam = data->gamma;
    const size_t stride = (dir == 1) ? NX : (NX * NY);
    const size_t nlen   = (dir == 1) ? NY : NZ;
    const size_t lines  = (dir == 1) ? (NX * NZ) : (NX * NY);
    const double coff   = (dir == 1) ? cy : cz;
    const double yzself = (dir == 1) ? (cz + coff) : (cy + coff);
    if (nlen > (size_t)NX_MAX_PRECOND) { yl_valid123[d] = 0; return; }
#ifdef OMP
    #pragma omp parallel for schedule(static,4)
#endif
    for (size_t line = 0; line < lines; line++) {
        size_t ii = line % NX, kk = line / NX;
        size_t base = (dir == 1) ? (ii + kk * (NX * NY)) : (ii + kk * NX);
        double dg[NX_MAX_PRECOND], lo[NX_MAX_PRECOND], up[NX_MAX_PRECOND];
        int idx98[NX_MAX_PRECOND];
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
            m = cnt++; idx98[m] = (int)p;
            lo[m] = (p > 0) ? coff : 0.0;
            up[m] = (p + 1 < nlen) ? coff : 0.0;
            dg[m] = (-(cxp + cxm) - 2.0*yzself) - gam * (ns + ps);
        }
        yl_cnt123[d][line] = cnt;
        for (int q = 0; q < cnt; q++) yl_idx123[d][line * nlen + q] = idx98[q];
        if (cnt == 0) continue;
        for (m = 0; m < cnt; m++) {
            size_t id = base + (size_t)idx98[m] * stride;
            double tm = 0.0;
            if (m > 0) {
                size_t idp = base + (size_t)idx98[m-1] * stride;
                if (fabs(yl_dg123[d][idp]) < 1e-300) {
                    tm = 0.0;                                   /* shipped code: lo[m]=0; continue */
                    yl_dg123[d][id] = dg[m];                    /* keep dg[m] un-eliminated - do NOT leave the slot stale */
                } else {
                    tm = lo[m] / yl_dg123[d][idp];
                    yl_dg123[d][id] = dg[m] - tm * up[m-1];
                }
            }
            if (m == 0) yl_dg123[d][id] = dg[0];
            yl_up123[d][id] = up[m];
            yl_t123[d][id]  = tm;
        }
    }
    yl_valid123[d] = 1;
    yl_builds123++;
}

void YLine_Apply123(double * RES v, double * RES w, AppData *data, int dir)
{
    int d = (dir == 1) ? 0 : 1;
    const size_t stride = (dir == 1) ? NX : (NX * NY);
    const size_t nlen   = (dir == 1) ? NY : NZ;
    const size_t lines  = (dir == 1) ? (NX * NZ) : (NX * NY);
#ifdef OMP
    #pragma omp parallel for schedule(static,4)
#endif
    for (size_t line = 0; line < lines; line++) {
        size_t ii = line % NX, kk = line / NX;
        size_t base = (dir == 1) ? (ii + kk * (NX * NY)) : (ii + kk * NX);
        double rg[NX_MAX_PRECOND], sol98[NX_MAX_PRECOND];
        int cnt = yl_cnt123[d][line];
        if (cnt == 0) continue;
        for (int m = 0; m < cnt; m++) {
            size_t id = base + (size_t)yl_idx123[d][line * nlen + m] * stride;
            rg[m] = w[id];
        }
        for (int m = 1; m < cnt; m++) {
            size_t id  = base + (size_t)yl_idx123[d][line * nlen + m] * stride;
            size_t idp = base + (size_t)yl_idx123[d][line * nlen + m - 1] * stride;
            double tm = yl_t123[d][id];
            if (tm != 0.0) rg[m] -= tm * rg[m-1];
            (void)idp;
        }
        size_t idl = base + (size_t)yl_idx123[d][line * nlen + cnt - 1] * stride;
        sol98[cnt-1] = (fabs(yl_dg123[d][idl]) > 1e-300) ? rg[cnt-1] / yl_dg123[d][idl] : 0.0;
        for (int m = cnt - 2; m >= 0; m--) {
            size_t id = base + (size_t)yl_idx123[d][line * nlen + m] * stride;
            sol98[m] = (fabs(yl_dg123[d][id]) > 1e-300) ? (rg[m] - yl_up123[d][id] * sol98[m+1]) / yl_dg123[d][id] : 0.0;
        }
        for (int m = 0; m < cnt; m++) {
            size_t id = base + (size_t)yl_idx123[d][line * nlen + m] * stride;
            v[id] += sol98[m];
        }
    }
    yl_applies123++;
}

/* =====================================================================
 * [patch121a]  PREC_YZ = 6 : carrier-row (electron / hole) ADDITIVE y and z line solves.
 *
 * Why: the shipped x-line preconditioner lumps the y/z coupling into the diagonal, and on the
 * graded mesh that lump is the MAJORITY of the row in the coarse bulk - measured from mesh.dat
 * (NX=140, GRADED_X=2): coarse faces hx=0.114456 give cxp+cxm = 152.7 against 2(cy+cz) = 400
 * (72% of the Poisson diagonal), and 117 of the 138 interior x-nodes are in that regime; only
 * the refined junction/contact faces (hx=0.025, cxp+cxm = 3200) are x-dominated (11%).
 *
 * Why additive: the chained (multiplicative) block-line form of PREC_YZ=1..4 was measured today
 * on the graded mainline and failed completely - PREC_YZ=1 and 3 exhausted the m=600 basis in
 * 44/44 and 32/32 GMRES calls and accepted no bias point, and 2 and 4 faulted (SIGSEGV inside
 * PrecondLineYZ92, nondeterministic = memory corruption).  The reason is that each line operator
 * carries the FULL diagonal (x part included), so the product double-counts it (no partition of
 * unity) and M^-1 J is amplified rather than smoothed.  patch98's mode 5 works because it ADDS
 * the line correction to the untouched x-line result, and this function follows the same rule.
 *
 * Coefficients are the same SG differentials the x-line blocks use (1045-1052, 1066-1067), with
 * coff = cy or cz in place of cxp/cxm.  Wall neighbours are mirrored (zero flux) exactly as in
 * the x-line.  line_w121 (env LINE_W, default 1.0) damps the added correction, because mode 6
 * sums several line solves on the same right-hand side.
 * ===================================================================== */
