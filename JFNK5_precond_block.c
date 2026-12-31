/* JFNK5_precond_block.c - [patch128] split of JFNK5.c (original lines 1623..2237) */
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

void XLine_Free123(void)
{
    free(xc_ai123); xc_ai123 = NULL;
    free(xc_bb123); xc_bb123 = NULL;
    free(xc_e123);  xc_e123  = NULL;
    free(xc_idx123); xc_idx123 = NULL;
    free(xc_cnt123); xc_cnt123 = NULL;
    free(xc_u123);   xc_u123   = NULL;
    xc_n123 = 0; xc_valid123 = 0;
}

int XLine_Alloc123(void)
{
    if (xc_n123 == N3) return 1;
    XLine_Free123();
    xc_ai123  = (double *)malloc(N3 * 9 * sizeof(double));
    xc_bb123  = (double *)malloc(N3 * 9 * sizeof(double));
    xc_e123   = (double *)malloc(N3 * 9 * sizeof(double));
    xc_idx123 = (int *)   malloc(N3 * sizeof(int));
    xc_cnt123 = (int *)   malloc(NY * NZ * sizeof(int));
    xc_u123   = (double *)malloc(TOTAL_DIM * sizeof(double));
    if (!xc_ai123 || !xc_bb123 || !xc_e123 || !xc_idx123 || !xc_cnt123 || !xc_u123) {
        printf(" [patch123a] x-line factor cache could not be allocated -> falling back to the shipped path\n");
        XLine_Free123();
        xline_cache123 = 0;
        return 0;
    }
    xc_n123 = N3;
    return 1;
}

/* build + eliminate once; stores Ai / Bb / E per node and the node list per x-line */
void XLine_Factors123(double * RES U, AppData *data)
{
    const double cx = 1.0/(data->dx*data->dx);
    const double cy = 1.0/(data->dy*data->dy);
    const double cz = 1.0/(data->dz*data->dz);
    const double gam = data->gamma;
    if ((int)NX > NX_MAX_PRECOND) { xline_cache123 = 0; xc_valid123 = 0; return; }
    if (!XLine_Alloc123()) return;
#ifdef OMP
    #pragma omp parallel for schedule(static,4)
#endif
    for (size_t line = 0; line < (NY*NZ); line++) {
        size_t jj = line % NY, kk = line / NY;
        size_t base = jj*NX + kk*NX*NY;
        double Aa[NX_MAX_PRECOND][3][3], Cc[NX_MAX_PRECOND][3][3], Ai[NX_MAX_PRECOND][3][3];
        double Bb[NX_MAX_PRECOND][3][3], E_[3][3];
        int idx_[NX_MAX_PRECOND];
        int cnt = 0, m;
        for (size_t i = 1; i + 1 < NX; i++) {
            size_t id = base + i;
            if (data->is_boundary[id]) continue;
            double Vi  = U[id], fni = U[id + N3], fpi = U[id + 2 * N3];
            double ns  = fmax(1e-15, fmin(safe_exp(Vi - fni), 1e12));
            double ps  = fmax(1e-15, fmin(safe_exp(fpi - Vi),  1e12));
            double Vn[6];
            Vn[0] = U[id + 1];      Vn[1] = U[id - 1];
            Vn[2] = (jj + 1 < NY) ? U[id + NX] : Vi;
            Vn[3] = (jj > 0)       ? U[id - NX] : Vi;
            Vn[4] = (kk + 1 < NZ) ? U[id + NX*NY] : Vi;
            Vn[5] = (kk > 0)       ? U[id - NX*NY] : Vi;
            double cxp = 1.0 / (data->hx[i] * data->vol[i]);
            double cxm = 1.0 / (data->hx[i-1] * data->vol[i]);
            double cc[6] = {cxp, cxm, cy, cy, cz, cz};
            double Sn = 0.0, Sp = 0.0;
            double Dn54 = 0.0, Dp54 = 0.0;
            for (int q = 0; q < 6; q++) {
                double dV = Vi - Vn[q];
                Sn += cc[q] * Bernoulli( dV);
                Sp += cc[q] * Bernoulli(-dV);
                if (prec_offdiag54 == 2) {
                    Dn54 += cc[q] * ( dBernoulli( dV) + Bernoulli( dV));
                    Dp54 += cc[q] * (-dBernoulli(-dV) - Bernoulli(-dV));
                }
            }
            if (!(fabs(Sn) > 0.0)) Sn = cx + cy + cz;
            if (!(fabs(Sp) > 0.0)) Sp = cx + cy + cz;
            double srh = ns * ps / TauSRH;
            if (srh_sign73) srh = -srh;
            m = cnt++;
            idx_[m] = (int)i;
            for (int r = 0; r < 3; r++)
                for (int c = 0; c < 3; c++) { Aa[m][r][c] = 0.0; Bb[m][r][c] = 0.0; Cc[m][r][c] = 0.0; }
            Aa[m][0][0] = (-(cxp + cxm) - 2.0*(cy + cz)) - gam * (ns + ps);
            Aa[m][0][1] =  gam * ns;
            Aa[m][0][2] =  gam * ps;
            Aa[m][1][1] = -ns * Sn + srh;
            Aa[m][1][2] = -srh;
            Aa[m][2][1] =  srh;
            Aa[m][2][2] =  ps * Sp - srh;
            if (d_ratio85 != 1.0) Aa[m][2][2] = ps * Sp * d_ratio85 - srh;
            if (prec_offdiag54 == 2) {
                Aa[m][1][0] = ns * Dn54;
                Aa[m][2][0] = ps * Dp54;
            }
            if (i + 2 < NX) {
                size_t jp = id + 1;
                double dV = Vi - U[jp];
                double nj = fmax(1e-15, fmin(safe_exp(U[jp] - U[jp + N3]), 1e12));
                double pj = fmax(1e-15, fmin(safe_exp(U[jp + 2*N3] - U[jp]), 1e12));
                Bb[m][0][0] =  cxp;
                Bb[m][1][1] =  cxp * Bernoulli(-dV) * nj;
                Bb[m][2][2] = -cxp * Bernoulli( dV) * pj;
                if (d_ratio85 != 1.0) Bb[m][2][2] = -cxp * Bernoulli( dV) * pj * d_ratio85;
                if (prec_offdiag54 == 1) {
                    Bb[m][1][0] = cxp * ( -ns * dBernoulli( dV) - nj * dBernoulli(-dV) );
                    Bb[m][2][0] = cxp * (  ps * dBernoulli(-dV) + pj * dBernoulli( dV) );
                } else if (prec_offdiag54 == 2) {
                    Bb[m][1][0] = cxp * ( -ns * dBernoulli( dV) - nj * dBernoulli(-dV) - Bernoulli(-dV) * nj );
                    Bb[m][2][0] = cxp * (  ps * dBernoulli(-dV) + pj * dBernoulli( dV) + Bernoulli( dV) * pj );
                }
            }
            if (i > 1) {
                size_t jm = id - 1;
                double dV = Vi - U[jm];
                double nj = fmax(1e-15, fmin(safe_exp(U[jm] - U[jm + N3]), 1e12));
                double pj = fmax(1e-15, fmin(safe_exp(U[jm + 2*N3] - U[jm]), 1e12));
                Cc[m][0][0] =  cxm;
                Cc[m][1][1] =  cxm * Bernoulli(-dV) * nj;
                Cc[m][2][2] = -cxm * Bernoulli( dV) * pj;
                if (d_ratio85 != 1.0) Cc[m][2][2] = -cxm * Bernoulli( dV) * pj * d_ratio85;
                if (prec_offdiag54 == 1) {
                    Cc[m][1][0] = cxm * ( -ns * dBernoulli( dV) - nj * dBernoulli(-dV) );
                    Cc[m][2][0] = cxm * (  ps * dBernoulli(-dV) + pj * dBernoulli( dV) );
                } else if (prec_offdiag54 == 2) {
                    Cc[m][1][0] = cxm * ( -ns * dBernoulli( dV) - nj * dBernoulli(-dV) - Bernoulli(-dV) * nj );
                    Cc[m][2][0] = cxm * (  ps * dBernoulli(-dV) + pj * dBernoulli( dV) + Bernoulli( dV) * pj );
                }
            }
        }
        xc_cnt123[line] = cnt;
        for (int q = 0; q < cnt; q++) xc_idx123[line * NX + q] = idx_[q];
        for (m = 0; m < cnt; m++) {
            size_t id = base + (size_t)idx_[m];
            double *ai = xc_ai123 + id * 9, *bb = xc_bb123 + id * 9, *ee = xc_e123 + id * 9;
            for (int q = 0; q < 9; q++) ee[q] = 0.0;
            if (m > 0) {
                size_t idm = base + (size_t)idx_[m-1];
                const double *aim1 = xc_ai123 + idm * 9;
                for (int r = 0; r < 3; r++)
                    for (int c = 0; c < 3; c++) {
                        double s = 0.0;
                        for (int t = 0; t < 3; t++) s += Cc[m][r][t] * aim1[t*3 + c];
                        E_[r][c] = s;
                    }
                for (int r = 0; r < 3; r++)
                    for (int c = 0; c < 3; c++) {
                        double s = 0.0;
                        for (int t = 0; t < 3; t++) s += E_[r][t] * xc_bb123[idm*9 + t*3 + c];   /* Bb[m-1] */
                        Aa[m][r][c] -= s;
                    }
                for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++) ee[r*3 + c] = E_[r][c];
            }
            if (!Inv3x3_local(Aa[m], Ai[m])) {
                for (int r = 0; r < 3; r++) Aa[m][r][r] += (fabs(Aa[m][r][r]) > 1.0) ? Aa[m][r][r] : 1.0;
                if (!Inv3x3_local(Aa[m], Ai[m])) {
                    for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++) Ai[m][r][c] = (r == c) ? 1.0 : 0.0;
                }
            }
            for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++) { ai[r*3 + c] = Ai[m][r][c]; bb[r*3 + c] = Bb[m][r][c]; }
        }
    }
    xc_valid123 = 1;
    xc_rebuilds123++;
}

/* right-hand side only: dd = w, dd[m] -= E_m dd[m-1], then the same back substitution */
void XLine_Apply123(double * RES w, double *v, AppData *data)
{
#ifdef OMP
    #pragma omp parallel for schedule(static,4)
#endif
    for (size_t line = 0; line < (NY*NZ); line++) {
        size_t jj = line % NY, kk = line / NY;
        size_t base = jj*NX + kk*NX*NY;
        double dd[NX_MAX_PRECOND][3], xr[NX_MAX_PRECOND][3];
        int cnt = xc_cnt123[line];
        for (size_t i = 0; i < NX; i++) {
            size_t id = base + i;
            if (!data->is_boundary[id]) continue;
            v[id] = w[id]; v[id + N3] = w[id + N3]; v[id + 2 * N3] = w[id + 2 * N3];
        }
        for (int m = 0; m < cnt; m++) {
            size_t id = base + (size_t)xc_idx123[line * NX + m];
            dd[m][0] = w[id]; dd[m][1] = w[id + N3]; dd[m][2] = w[id + 2 * N3];
        }
        for (int m = 1; m < cnt; m++) {
            size_t id = base + (size_t)xc_idx123[line * NX + m];
            size_t idm = base + (size_t)xc_idx123[line * NX + m - 1];
            const double *ee = xc_e123 + id * 9;
            for (int r = 0; r < 3; r++) {
                double s = 0.0;
                for (int c = 0; c < 3; c++) s += ee[r*3 + c] * dd[m-1][c];
                dd[m][r] -= s;
            }
            (void)idm;
        }
        for (int m = cnt - 1; m >= 0; m--) {
            size_t id = base + (size_t)xc_idx123[line * NX + m];
            const double *bb = xc_bb123 + id * 9;
            for (int r = 0; r < 3; r++) {
                double s = dd[m][r];
                if (m + 1 < cnt)
                    for (int c = 0; c < 3; c++) s -= bb[r*3 + c] * xr[m+1][c];
                xr[m][r] = s;
            }
            const double *ai = xc_ai123 + id * 9;
            for (int r = 0; r < 3; r++) {
                double s = 0.0;
                for (int c = 0; c < 3; c++) s += ai[r*3 + c] * xr[m][c];
                if (!isfinite(s)) s = 0.0;
                xr[m][r] = s;
            }
            v[id] = xr[m][0]; v[id + N3] = xr[m][1]; v[id + 2 * N3] = xr[m][2];
        }
    }
    xc_applies123++;
}

void ApplyBlockDiagonalPreconditioner
(double * RES w, double *v, double * RES U, AppData *data)
{
/* =====================================================================
 * patch16  (A-KEI, revised)  :  x-line block tridiagonal (Thomas) preconditioner
 *
 * (1) The 3x3 blocks are now the FINITE-DIFFERENCE Jacobian of
 *     ComputeResidual_SG (verified numerically, 0 V equilibrium, |N|=1e3):
 *        dF_V/ dV   = -2(cx+cy+cz) - gamma*(n+p)      (= -1300 at n+p=1e3)
 *        dF_V/ dfn  = +gamma*n                        dF_V/ dfp = +gamma*p
 *        dF_n/ dfn  = -n*Sn + n*p/tau                 dF_n/ dfp = -n*p/tau
 *        dF_p/ dfn  = +n*p/tau                        dF_p/ dfp = +p*Sp - n*p/tau
 *        dF_n/ dV   = 0  (Scharfetter-Gummel gauge)   dF_p/ dV  = 0
 *     with Sn = sum_6 c*B(V_i-V_j), Sp = sum_6 c*B(V_j-V_i)  (B=Bernoulli>0).
 *     Before this patch M[2][2] was -(1+p*Sp) - n*p/tau : the dominant hole
 *     diagonal had the WRONG SIGN (measured +6.0e5 at p=1e3) and M[1][1]
 *     carried a spurious -1; the x part -2*cx of the Poisson diagonal was
 *     also dropped in the A-KEI block.
 * (2) Neighbour blocks are coupled EXACTLY along x by a Thomas sweep that
 *     keeps the SUB-DIAGONAL block C_m as well (A_m x_m + B_m x_{m+1} + C_m x_{m-1}).
 *     The previous version left C_m out and formed A_{m+1} - (A_m^-1 B_m) A_{m+1},
 *     which is not an elimination: measured M^-1(-F) reached 3.2e120 and GMRES
 *     saturated at actual_m = 36 with max|dU| = 7.2e18.
 *     y/z neighbour couplings are folded into the diagonal block only.
 * (3) Dirichlet (contact) rows stay identity, so their unknowns are zero and
 *     the x-lines correctly terminate at the contacts.
 * ===================================================================== */
    const double cx = 1.0/(data->dx*data->dx);
    const double cy = 1.0/(data->dy*data->dy);
    const double cz = 1.0/(data->dz*data->dz);
    /* patch48a: the Poisson row diagonal is built per node from cxp+cxm */
    const double gam   = data->gamma;

    if ((int)NX > NX_MAX_PRECOND) {   /* patch53: scratch guard - no preconditioning above the ceiling */
        static int warn48c = 0;
        if (!warn48c) { warn48c = 1; printf(" [patch53] WARNING NX=%d > %d: block preconditioner DISABLED (scratch is [%d])\n", (int)NX, NX_MAX_PRECOND, NX_MAX_PRECOND); }
        for (size_t i = 0; i < TOTAL_DIM; i++) v[i] = w[i];
        return;
    }
    /* [patch123a] the factors (Ai / Bb / E) are U-dependent only and are built once per
     * JFNK_GMRES_20 call, so the Krylov loop pays just the rhs sweep + back substitution.
     * row_eq51 (patch51/52) also scales dd, so those modes keep the shipped path. */
    if (xline_cache123 && xc_valid123 && row_eq51 == 0) { XLine_Apply123(w, v, data); return; }

#ifdef OMP
    #pragma omp parallel for schedule(static,4)
#endif
    for (size_t line = 0; line < (NY*NZ); line++) {
        size_t jj = line % NY, kk = line / NY;
        size_t base = jj*NX + kk*NX*NY;
        double Aa[NX_MAX_PRECOND][3][3], Bb[NX_MAX_PRECOND][3][3], Cc[NX_MAX_PRECOND][3][3], Ai[NX_MAX_PRECOND][3][3];   /* patch53 */
        double E_[3][3], T_[3][3], xr[NX_MAX_PRECOND][3];
        double dd[NX_MAX_PRECOND][3];
        int    idx_[NX_MAX_PRECOND];
        int cnt = 0, m;

        /* contact rows: identity (dU is pinned to zero there) */
        for (size_t i = 0; i < NX; i++) {
            size_t id = base + i;
            if (!data->is_boundary[id]) continue;
            v[id]          = w[id];
            v[id + N3]     = w[id + N3];
            v[id + 2 * N3] = w[id + 2 * N3];
        }

        /* ---- build the block tridiagonal system of this x-line ---- */
        for (size_t i = 1; i + 1 < NX; i++) {
            size_t id = base + i;
            if (data->is_boundary[id]) continue;
            double Vi  = U[id], fni = U[id + N3], fpi = U[id + 2 * N3];
            double ns  = fmax(1e-15, fmin(safe_exp(Vi - fni), 1e12));
            double ps  = fmax(1e-15, fmin(safe_exp(fpi - Vi),  1e12));

            /* potential of the 6 neighbours (out-of-range wall = self, as in the residual) */
            double Vn[6];
            Vn[0] = U[id + 1];      Vn[1] = U[id - 1];
            Vn[2] = (jj + 1 < NY) ? U[id + NX] : Vi;
            Vn[3] = (jj > 0)       ? U[id - NX] : Vi;
            Vn[4] = (kk + 1 < NZ) ? U[id + NX*NY] : Vi;
            Vn[5] = (kk > 0)       ? U[id - NX*NY] : Vi;
            double cxp = 1.0 / (data->hx[i] * data->vol[i]);            /* patch48a */
            double cxm = 1.0 / (data->hx[i-1] * data->vol[i]);   /* patch49: the loop starts at i=1, so no uniform fallback */
            double cc[6] = {cxp, cxm, cy, cy, cz, cz};
            double Sn = 0.0, Sp = 0.0;
            double Dn54 = 0.0, Dp54 = 0.0;   /* patch54: sum_j c [dB(dV)+B(dV)] and its hole counterpart */
            for (int q = 0; q < 6; q++) {
                double dV = Vi - Vn[q];
                Sn += cc[q] * Bernoulli( dV);
                Sp += cc[q] * Bernoulli(-dV);
                if (prec_offdiag54 == 2) {   /* patch57: only the full (Basis A) mode needs these */
                    Dn54 += cc[q] * ( dBernoulli( dV) + Bernoulli( dV));
                    Dp54 += cc[q] * (-dBernoulli(-dV) - Bernoulli(-dV));
                }
            }
            if (!(fabs(Sn) > 0.0)) Sn = cx + cy + cz;
            if (!(fabs(Sp) > 0.0)) Sp = cx + cy + cz;
            double srh = ns * ps / TauSRH;
                if (srh_sign73) srh = -srh;   /* patch73: keep the preconditioner consistent with the corrected sign */

            m = cnt++;
            idx_[m] = (int)i;
            for (int r = 0; r < 3; r++)
                for (int c = 0; c < 3; c++) { Aa[m][r][c] = 0.0; Bb[m][r][c] = 0.0; Cc[m][r][c] = 0.0; }
            Aa[m][0][0] = (-(cxp + cxm) - 2.0*(cy + cz)) - gam * (ns + ps);   /* patch48a */
            Aa[m][0][1] =  gam * ns;
            Aa[m][0][2] =  gam * ps;
            Aa[m][1][1] = -ns * Sn + srh;
            Aa[m][1][2] = -srh;
            Aa[m][2][1] =  srh;
            Aa[m][2][2] =  ps * Sp - srh;
            if (d_ratio85 != 1.0) Aa[m][2][2] = ps * Sp * d_ratio85 - srh;   /* patch85: hole row must follow the same ratio */
            if (prec_offdiag54 == 2) {   /* patch57: full derivative - kept for comparison, it measured worse */
                Aa[m][1][0] = ns * Dn54;
                Aa[m][2][0] = ps * Dp54;
            }
            dd[m][0] = w[id];  dd[m][1] = w[id + N3];  dd[m][2] = w[id + 2 * N3];

            /* upper block : dF(i)/dU(i+1)  (diagonal 3x3 blocks, flux part only) */
            if (i + 2 < NX) {
                size_t jp = id + 1;
                double dV = Vi - U[jp];
                double nj = fmax(1e-15, fmin(safe_exp(U[jp] - U[jp + N3]), 1e12));
                double pj = fmax(1e-15, fmin(safe_exp(U[jp + 2*N3] - U[jp]), 1e12));
                Bb[m][0][0] =  cxp;   /* patch48a */
                Bb[m][1][1] =  cxp * Bernoulli(-dV) * nj;
                Bb[m][2][2] = -cxp * Bernoulli( dV) * pj;
                if (d_ratio85 != 1.0) Bb[m][2][2] = -cxp * Bernoulli( dV) * pj * d_ratio85;   /* patch85 */
                if (prec_offdiag54 == 1) {   /* patch57: gauge (Basis B), the density part stays in the fn/fp column */
                    Bb[m][1][0] = cxp * ( -ns * dBernoulli( dV) - nj * dBernoulli(-dV) );
                    Bb[m][2][0] = cxp * (  ps * dBernoulli(-dV) + pj * dBernoulli( dV) );
                } else if (prec_offdiag54 == 2) {   /* patch54 as first written: full Slotboom derivative */
                    Bb[m][1][0] = cxp * ( -ns * dBernoulli( dV) - nj * dBernoulli(-dV) - Bernoulli(-dV) * nj );
                    Bb[m][2][0] = cxp * (  ps * dBernoulli(-dV) + pj * dBernoulli( dV) + Bernoulli( dV) * pj );
                }
            }
            /* lower block : dF(i)/dU(i-1) */
            if (i > 1) {
                size_t jm = id - 1;
                double dV = Vi - U[jm];
                double nj = fmax(1e-15, fmin(safe_exp(U[jm] - U[jm + N3]), 1e12));
                double pj = fmax(1e-15, fmin(safe_exp(U[jm + 2*N3] - U[jm]), 1e12));
                Cc[m][0][0] =  cxm;   /* patch48a */
                Cc[m][1][1] =  cxm * Bernoulli(-dV) * nj;
                Cc[m][2][2] = -cxm * Bernoulli( dV) * pj;
                if (d_ratio85 != 1.0) Cc[m][2][2] = -cxm * Bernoulli( dV) * pj * d_ratio85;   /* patch85 */
                if (prec_offdiag54 == 1) {   /* patch57: gauge (Basis B) */
                    Cc[m][1][0] = cxm * ( -ns * dBernoulli( dV) - nj * dBernoulli(-dV) );
                    Cc[m][2][0] = cxm * (  ps * dBernoulli(-dV) + pj * dBernoulli( dV) );
                } else if (prec_offdiag54 == 2) {   /* full Slotboom derivative (measured worse) */
                    Cc[m][1][0] = cxm * ( -ns * dBernoulli( dV) - nj * dBernoulli(-dV) - Bernoulli(-dV) * nj );
                    Cc[m][2][0] = cxm * (  ps * dBernoulli(-dV) + pj * dBernoulli( dV) + Bernoulli( dV) * pj );
                }
            }
            if (row_eq51 == 1) {   /* patch51: carrier rows (mode 1) */
                int c51;
                double se51 = 1.0 + ns, sh51 = 1.0 + ps;
                for (c51 = 0; c51 < 3; c51++) {
                    Aa[m][1][c51] /= se51;   Aa[m][2][c51] /= sh51;
                    Bb[m][1][c51] /= se51;   Bb[m][2][c51] /= sh51;
                    Cc[m][1][c51] /= se51;   Cc[m][2][c51] /= sh51;
                }
                dd[m][1] /= se51;   dd[m][2] /= sh51;
            } else if (row_eq51 == 2) {   /* patch52: the same Poisson-row scaling */
                int c52;
                double sp52 = gam * (1.0 + fabs(data->doping[id]));
                double sd52 = 1.0 / (data->dx * data->dx);
                if (sd52 > sp52) sp52 = sd52;
                for (c52 = 0; c52 < 3; c52++) {
                    Aa[m][0][c52] /= sp52;   Bb[m][0][c52] /= sp52;   Cc[m][0][c52] /= sp52;
                }
                dd[m][0] /= sp52;
            }
        }
        if (cnt == 0) continue;

        /* ---- forward elimination (with the sub-diagonal block kept) ---- */
        for (m = 0; m < cnt; m++) {
            if (m > 0) {
                /* E = Cc[m] * Ai[m-1] */
                for (int r = 0; r < 3; r++)
                    for (int c = 0; c < 3; c++) {
                        double s = 0.0;
                        for (int t = 0; t < 3; t++) s += Cc[m][r][t] * Ai[m-1][t][c];
                        E_[r][c] = s;
                    }
                /* A_m -= E * B_{m-1} */
                for (int r = 0; r < 3; r++)
                    for (int c = 0; c < 3; c++) {
                        double s = 0.0;
                        for (int t = 0; t < 3; t++) s += E_[r][t] * Bb[m-1][t][c];
                        Aa[m][r][c] -= s;
                    }
                /* d_m -= E * d_{m-1} */
                for (int r = 0; r < 3; r++) {
                    double s = 0.0;
                    for (int t = 0; t < 3; t++) s += E_[r][t] * dd[m-1][t];
                    dd[m][r] -= s;
                }
            }
            if (!Inv3x3_local(Aa[m], Ai[m])) {           /* regularise, then retry */
                for (int r = 0; r < 3; r++) Aa[m][r][r] += (fabs(Aa[m][r][r]) > 1.0) ? Aa[m][r][r] : 1.0;
                if (!Inv3x3_local(Aa[m], Ai[m])) {
                    for (int r = 0; r < 3; r++)
                        for (int c = 0; c < 3; c++) Ai[m][r][c] = (r == c) ? 1.0 : 0.0;
                }
            }
        }
        /* ---- back substitution ---- */
        for (m = cnt - 1; m >= 0; m--) {
            for (int r = 0; r < 3; r++) {
                double s = dd[m][r];
                if (m + 1 < cnt)
                    for (int c = 0; c < 3; c++) s -= Bb[m][r][c] * xr[m+1][c];
                xr[m][r] = s;
            }
            for (int r = 0; r < 3; r++) {
                double s = 0.0;
                for (int c = 0; c < 3; c++) s += Ai[m][r][c] * xr[m][c];
                if (!isfinite(s)) s = 0.0;
                xr[m][r] = s;
            }
            size_t id = base + (size_t)idx_[m];
            v[id]          = xr[m][0];
            v[id + N3]     = xr[m][1];
            v[id + 2 * N3] = xr[m][2];
        }
    }
}

/* ================================================================= *
 * 1. 【数学的修正版】厳密なSG微分に基づく3x3ブロック対角前処理
 * ================================================================= */
 /*17:57 2026年10月11日

1. 前処理行列（BlockDiagonal）の厳密な微分（数学的修正）

【数学的解説：何が正しい微分なのか】

各ノード \(i\) における残差方程式 \(F = [F_V, F_n, F_p]^T\) を、
そのノード自身の物理量 \(U = [V, \phi_n, \phi_p]^T\) で偏微分します。

1. ポアソン方程式の微分 (\(M[0][\cdot]\))
    ? \(\partial F_V / \partial V = c_{total} - \gamma (n_i + p_i)\)
     （※電位 \(V\) が上がると、穴 \(p\) は減り、電子 \(n\) は増えるため、両方マイナス符号で
       ラプラシアンに加算されます）
    ? \(\partial F_V / \partial \phi_n = \gamma n_i\)
     （擬フェルミ準位 \(\phi _{n}\) が上がると電子 \(n\) は減るためプラス）
    ? \(\partial F_V / \partial \phi_p = \gamma p_i\) （
      擬フェルミ準位 \(\phi _{p}\) が上がると穴 \(p\) は増えるためプラス）

2. 電子連続方程式の微分 (\(M[1][\cdot]\))
    ? 本来は隣接ノードとのベルヌーイ関数の微分が絡みますが、ブロック対角近似における最も堅牢な対角優位微分は、
    流入・流出するフラックスの全係数の和になります。
    ? \(\partial F_n / \partial \phi_n = - \sum (coeffs \cdot B_p)\) : \(\phi _{n}\) が上がると、自身の電子密度が下がるため、流出電流が減る（＝残差はマイナス方向に動く）。
    ? \(\partial F_n / \partial V = \text{対角項への主要寄与として } +n_i\) または簡易的に電位変化に伴うキャリア移動を模擬。

3. 正孔連続方程式の微分 (\(M[2][\cdot]\))
    ? \(\partial F_p / \partial \phi_p = - \sum (coeffs \cdot B_m)\) : \(\phi _{p}\) が上がると、自身の正孔密度が上がるため、流出電流が増える（＝残差はマイナス方向に動く）。

*/
void ApplyBlockDiagonalPreconditioner0(double * RES w, double *v, double * RES U, AppData *data)
{
    /* 全方向のラプラシアン係数の和 (周辺6ノードへの結合係数の総和) */
    double c_total = -2.0 * (1.0/(data->dx*data->dx) + 1.0/(data->dy*data->dy) + 1.0/(data->dz*data->dz));
    double c_sum_abs = fabs(c_total); // 正の値としての結合強度

#ifdef OMP
    #pragma omp parallel for schedule(static,64)
#endif
    for (size_t i = 0; i < N3; i++) {
        if (data->is_boundary[i]) {
            v[i]          = w[i];
            v[i + N3]     = w[i + N3];
            v[i + 2 * N3] = w[i + 2 * N3];
            continue;
        }

        double V_i  = U[i];
        double fn_i = U[i + N3];
        double fp_i = U[i + 2 * N3];

        double n_i  = safe_exp(V_i - fn_i);
        double p_i  = safe_exp(fp_i - V_i);

        /* ゼロ割り・数値特異化を防ぐセーフガード */
        double n_safe = fmax(1e-15, fmin(n_i, 1e+12));
        double p_safe = fmax(1e-15, fmin(p_i, 1e+12));

        double M[3][3] = {0};

        /* ----------------------------------------------------------- *
         * 行 0: ポアソン方程式の厳密微分
         * ----------------------------------------------------------- */
        M[0][0] = c_total - data->gamma * (p_safe + n_safe);
        M[0][1] = data->gamma * n_safe;
        M[0][2] = data->gamma * p_safe;

        /* ----------------------------------------------------------- *
         * 行 1: 電子連続方程式の厳密微分 (Scharfetter-Gummel対角優位)
         * ----------------------------------------------------------- */
        /* ∂Fn / ∂V : 電位変化に伴う流出入。中心ノードの電子密度に比例 */
        M[1][0] = n_safe * c_sum_abs * 0.5;
        /* ∂Fn / ∂φn : 擬フェルミ準位の上昇は、ノード自身の電子密度を指数関数的に減少させる */
        M[1][1] = -n_safe * c_sum_abs;
        M[1][2] = 0.0;

        /* ----------------------------------------------------------- *
         * 行 2: 正孔連続方程式の厳密微分 (Scharfetter-Gummel対角優位)
         * ----------------------------------------------------------- */
        /* ∂Fp / ∂V : 電位変化に伴う流出入。中心ノードの正孔密度に比例 */
        M[2][0] = -p_safe * c_sum_abs * 0.5;
        M[2][1] = 0.0;
        /* ∂Fp / ∂φp : 擬フェルミ準位の上昇は、ノード自身の正孔密度を指数関数的に増大させる */
        M[2][2] = -p_safe * c_sum_abs;

        double w_block[3] = { w[i], w[i + N3], w[i + 2 * N3] };
        double v_block[3];

        /* クラメルの公式で3x3を厳密に解く */
        Solve3x3(M, w_block, v_block);

        v[i]          = v_block[0];
        v[i + N3]     = v_block[1];
        v[i + 2 * N3] = v_block[2];
    }
}
// --- 3x3ブロック対角（ヤコビ）前処理の適用 ---
//#include <math.h> // fmax, fmin を使用するため

void ApplyBlockDiagonalPreconditioner00(double * RES w, double *v, double * RES U, AppData *data)
 {
    double c_total = -2.0 * (1.0/(data->dx*data->dx) + 1.0/(data->dy*data->dy) + 1.0/(data->dz*data->dz));
#ifdef OMP
    #pragma omp parallel for  \
    schedule(static,64)
#endif
    for (size_t i = 0; i < N3; i++) {
        if (data->is_boundary[i]) {
            v[i]          = w[i];
            v[i + N3]     = w[i + N3];
            v[i + 2 * N3] = w[i + 2 * N3];
            continue;
        }

        double V_i  = U[i];
        double fn_i = U[i + N3];
        double fp_i = U[i + 2 * N3];

        double n_i  = safe_exp(V_i - fn_i);
        double p_i  = safe_exp(fp_i - V_i);

        // =======================================================
        // 【重要】前処理用のキャリア密度にセーフガードを設ける
        // 下限: 1e-12 (ゼロ割りを防ぐ)
        // 上限: 1e+6  (巨大化による行列の特異化を防ぐ)
        // =======================================================
        double n_safe = fmax(1e-12, fmin(n_i, 1e+6));
        double p_safe = fmax(1e-12, fmin(p_i, 1e+6));

        double M[3][3] = {0};

        // ポアソン微分: alpha_poisson は 1.0（本来の値）に戻す。
        // キャリア密度に上限(1e+6)を設けたため、20.0で割らなくても発散しません。
        double alpha_poisson = 1.0;

        M[0][0] = c_total - data->gamma * (p_safe + n_safe) / alpha_poisson;
        M[0][1] = data->gamma * n_safe;
        M[0][2] = data->gamma * p_safe;

        // 電子連続方程式の微分
        M[1][0] = +n_safe;          // ∂F_n / ∂φ 0.0;  was0.0
 //       M[1][1] = c_total * n_safe; // n_safe は最低 1e-12 なのでゼロ割りしない
        M[1][1] = -n_safe + 0.5 * c_total * n_safe;
        M[1][2] = 0.0;

        // 正孔連続方程式の微分
        M[2][0] = -p_safe;          // ∂F_p / ∂φ was 0.0;
        M[2][1] = 0.0;
//        M[2][2] = -c_total * p_safe; // p_safe も同様
        M[2][2] = +p_safe - 0.5 * c_total * p_safe;

        double w_block[3] = { w[i], w[i + N3], w[i + 2 * N3] };
        double v_block[3];

        // Mの対角がゼロにならないことが保証されたため、安全に解ける
        Solve3x3(M, w_block, v_block);

        v[i]          = v_block[0];
        v[i + N3]     = v_block[1];
        v[i + 2 * N3] = v_block[2];

    }
}

    // 1. メモリの一括確保（ループの外側で行う）
