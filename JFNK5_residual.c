/* JFNK5_residual.c - [patch128] split of JFNK5.c (original lines 430..783) */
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

void ComputeResidual_SG(double * RES U, double *F, AppData * RES data) {
    /* patch48a: the x coefficients are per-node now (cxp / cxm below) */
    double c_y = 1.0 / (data->dy * data->dy);
    double c_z = 1.0 / (data->dz * data->dz);

#ifdef OMP
#pragma omp parallel for collapse(3) schedule(static,64)
//reduction(max:max_dpsi) reduction(max:max_dn) reduction(max:max_dp)
#endif
    for (size_t k = 0; k < NZ; k++) {
        for (size_t j = 0; j < NY; j++) {
            for (size_t i = 0; i < NX; i++) {
                size_t idx = get_idx(i, j, k);

                // --- 修正前 ---
                // if (data->is_boundary[idx]) {
                //     F[idx]          = 0.0;
                //     F[idx + N3]     = 0.0;
                //     F[idx + 2 * N3] = 0.0;
                //     continue;
                // }

                // --- 修正後：恒等式によるディリクレ境界条件の完全定式化 ---
                if (data->is_boundary[idx]) {
                    // 現在の値と、設定されるべき固定値との「差」の方程式を埋め込む
                    F[idx]          = U[idx]          - data->V_fixed[idx];
                    F[idx + N3]     = U[idx + N3]     - data->fn_fixed[idx];
                    F[idx + 2 * N3] = U[idx + 2 * N3] - data->fp_fixed[idx];
                    continue;
                }

                double V_i  = U[idx];
                double fn_i = U[idx + N3];
                double fp_i = U[idx + 2 * N3];

                double n_i = safe_exp(V_i - fn_i);
                double p_i = safe_exp(fp_i - V_i);

                // --- 1. ポアソン方程式のラプラシアン ---
                double laplacian = 0.0;
                size_t neighbors[6][3] = {
                    {i+1,j,k}, {i-1,j,k}, {i,j+1,k},
                    {i,j-1,k}, {i,j,k+1}, {i,j,k-1}};

                size_t im48 = (i > 0) ? i - 1 : 0;                     /* patch48a: interval below i */
                double cxp  = 1.0 / (data->hx[i]    * data->vol[i]);   /* patch48a: FV; uniform == c_x */
                double cxm  = 1.0 / (data->hx[im48] * data->vol[i]);
                double coeffs[6] = {cxp, cxm, c_y, c_y, c_z, c_z};

                for (size_t nb = 0; nb < 6; nb++) {
                    size_t n_idx = get_idx(neighbors[nb][0], neighbors[nb][1], neighbors[nb][2]);
                    if (n_idx != (size_t)-1) laplacian += coeffs[nb] * (U[n_idx] - V_i);
                }

                /* [patch113] graded-mesh correction of the two x faces of this control volume,
                 * conservative single-valued face form:
                 *   q_f -> q_f - (hx[f]^2/12)( V'''_node(f) + V'''_node(f+1) )
                 * so F_i = (q_{i+1/2} - q_{i-1/2})/vol[i] removes the shipped (hx[i]-hx[i-1])V'''/3
                 * term exactly (verified: build112/hxcorr_test.c, error 4.84e-02 -> 1.16e-10 on x^3)
                 * while keeping the telescoping sum.  Only interior nodes reach here, so both face
                 * indices i and i-1 are valid.  On a uniform mesh the row was already 2nd order and
                 * this only changes the truncation constant, hence HX_CORR defaults to off. */
                if (hx_corr113) {
                    double t3c113 = T3node113(i,     U, j, k);
                    double t3l113 = T3node113(i - 1, U, j, k);
                    double t3r113 = T3node113(i + 1, U, j, k);
                    laplacian += ( fc_c113[i-1]*(t3l113 + t3c113) - fc_c113[i]*(t3c113 + t3r113) ) / data->vol[i];
                }

                F[idx] = laplacian + data->gamma * (p_i - n_i + data->doping[idx]);

                // --- 2. 電子・正孔連続方程式の電流発散 ---
                double net_Jn = 0.0;
                double net_Jp = 0.0;

                for (size_t nb = 0; nb < 6; nb++) {
                    size_t n_idx = get_idx(neighbors[nb][0], neighbors[nb][1], neighbors[nb][2]);
                    double V_j = V_i, fn_j = fn_i, fp_j = fp_i; // 絶縁外壁なら自分と同じ値
                    if (n_idx != (size_t)-1) {
                        V_j  = U[n_idx];
                        fn_j = U[n_idx + N3];
                        fp_j = U[n_idx + 2 * N3];
                    }

                    // 電子電流（オリジナル形式）
                    double dV_n = V_i - V_j;
                    double dfn = fn_i - fn_j;
                    double avg_fn = 0.5 * (fn_i + fn_j);

                    double Bp = Bernoulli( dV_n);
                    double Bm = Bernoulli(-dV_n);

                /*
                double Bp, Bm;
                    B_pair( dV_n, &Bp, &Bm);
                    double Jn_ij = coeffs[nb] * exp(V_i - avg_fn) * (
                        Bp * exp( 0.5 * dfn) - Bm * exp(-0.5 * dfn)
                    );
                */

                    /* ★修正(patch13): 電子SGフラックスの密度対応を是正。Bernoulli(x)=x/(e^x-1) では
                       B(x)e^{-x} = B(-x) なので、平衡(fn 平坦)で Jn=0 となる対応は
                       B(dV)n_i - B(-dV)n_j（正孔行 B(-dV)p_i - B(dV)p_j と同一方針）。
                       旧形 exp(V_i-avg_fn)(Bp e^{+h_dfn} - Bm e^{-h_dfn}) は Bp に n_j、Bm に n_i を
                       対応させており、平衡の接合面で -1.557e+02 / +2.152e+02 の人工源を立てていた。 */
                    double n_j  = safe_exp(V_j - fn_j);
                    double Jn_ij = coeffs[nb] * ( Bp * n_i - Bm * n_j );
                    net_Jn += Jn_ij;

                    // 正孔電流（オリジナル形式）
                    double dfp = fp_i - fp_j;
                    double avg_fp = 0.5 * (fp_i + fp_j);
                /*
                    double Jp_ij = coeffs[nb] * exp(avg_fp - V_i) * (
                       Bm * exp(0.5 * dfp) - Bp * exp(-0.5 * dfp)
                    );
                */

                    /* ★修正: 正孔SGフラックスの対応を是正。fn,fp 平坦では B(-dV)p_i = B(dV)p_j が
                       成立し Jp は恒等的に 0。旧形は exp(avg_fp-V_i) を掛けたため B(dV)(p_j-p_i) が残った。 */
                    double p_j  = safe_exp(fp_j - V_j);
                    double Jp_ij = coeffs[nb] * ( Bernoulli(-dV_n) * p_i - Bernoulli(dV_n) * p_j );
                    if (d_ratio85 != 1.0) Jp_ij *= d_ratio85;   /* patch85: hole diffusion/mobility ratio */

                    net_Jp += Jp_ij;
                }
                /* 作戦1: 正味組立 R = (np - ni^2)/tau (ni=1)。枯渇域では R=-1/tau の熱生成になり、
                   キャリアが行き場を持たずに特異化することを防ぐ。 */
                double R_sr = (n_i * p_i - 1.0) / TauSRH;
                F[idx + N3]     = net_Jn - R_sr;
                F[idx + 2 * N3] = net_Jp - R_sr;
                if (srh_sign73) {                                   /* patch73: div Phi = -R  =>  F = net_J + R */
                    F[idx + N3]     += 2.0 * R_sr;
                    F[idx + 2 * N3] += 2.0 * R_sr;
                }
                if (row_eq51 == 1) {              /* patch51: carrier rows (mode 1) */
                    F[idx + N3]     /= (1.0 + n_i);
                    F[idx + 2 * N3] /= (1.0 + p_i);
                } else if (row_eq51 == 2) {     /* patch52: Poisson row only (mode 2) */
                    double sp52 = data->gamma * (1.0 + fabs(data->doping[idx]));
                    double sd52 = 1.0 / (data->dx * data->dx);
                    if (sd52 > sp52) sp52 = sd52;
                    F[idx] /= sp52;
                }
            }
        }
    }
}

/* SGフラックスの局所対角近似 19:36 2026年10月14日*/

// --- 3x3ブロック対角（ヤコビ）前処理の適用 ---
//#include <math.h> // fmax, fmin を使用するため

/* --------- patch16 helper : 3x3 inverse, returns 0 when singular --------- */
int Inv3x3_local(double m[3][3], double inv[3][3])
{
    double det = m[0][0]*(m[1][1]*m[2][2] - m[1][2]*m[2][1])
               - m[0][1]*(m[1][0]*m[2][2] - m[1][2]*m[2][0])
               + m[0][2]*(m[1][0]*m[2][1] - m[1][1]*m[2][0]);
    if (!(fabs(det) > 1e-300)) return 0;
    inv[0][0] = (m[1][1]*m[2][2] - m[1][2]*m[2][1]) / det;
    inv[0][1] = (m[0][2]*m[2][1] - m[0][1]*m[2][2]) / det;
    inv[0][2] = (m[0][1]*m[1][2] - m[0][2]*m[1][1]) / det;
    inv[1][0] = (m[1][2]*m[2][0] - m[1][0]*m[2][2]) / det;
    inv[1][1] = (m[0][0]*m[2][2] - m[0][2]*m[2][0]) / det;
    inv[1][2] = (m[0][2]*m[1][0] - m[0][0]*m[1][2]) / det;
    inv[2][0] = (m[1][0]*m[2][1] - m[1][1]*m[2][0]) / det;
    inv[2][1] = (m[0][1]*m[2][0] - m[0][0]*m[2][1]) / det;
    inv[2][2] = (m[0][0]*m[1][1] - m[0][1]*m[1][0]) / det;
    return 1;
}

/* patch54: derivative of the Bernoulli function B(x) = x/(exp(x)-1).
   B'(x) = [ (exp(x)-1) - x exp(x) ] / (exp(x)-1)^2 ;  near x=0 use the Taylor series
   -1/2 + x/6 - x^3/360 (no cancellation), and for |x| > 50 the analytic asymptotics
   (B' -> -x e^-x for x -> +inf, B' -> -1 for x -> -inf) so that exp() never overflows. */
double dBernoulli(double x)
{
    double ex, d;
    if (fabs(x) < 1e-4) return -0.5 + x / 6.0 - x * x * x / 360.0;
    if (x >  50.0)      return -x * exp(-x);
    if (x < -50.0)      return -1.0;
    ex = exp(x);
    d  = ex - 1.0;
    return (d - x * ex) / (d * d);
}


/* =====================================================================
 * [patch101] RES_NORM - mesh-independent OUTER acceptance norm.
 *   max|F| is dominated by rows whose discrete coefficients scale as 1/(hx*vol):
 *   H_FINE=0.005 gives 1/(hx*vol) = 4.0e4 where H_FINE=0.025 gives 1.6e3, so the SAME
 *   physical accuracy reports a much larger absolute residual.  Measured 12/23:
 *   res_accepted = 9.2e-6..1.8e-5 at H_FINE=0.025 (12 fine faces, 20.00 Vt complete),
 *   1.3e-4..2.8e-4 at H_FINE=0.005 with a 12-face window (20 Vt complete at RES_TGT=30),
 *   and an unreachable 9.734e-03 at H_FINE=0.005 with a 56-face window (gave up at
 *   0.33 Vt although the state was physically converged).  The absolute target
 *   1e-5*RES_TGT (patch32/patch80) is therefore what breaks fine meshes, not the equations.
 *   RES_NORM=1 divides every interior row by the coefficient sum of its own node,
 *       s = 1/(hx[i]*vol[i]) + 1/(hx[i-1]*vol[i]) + 2/dy^2 + 2/dz^2 ,
 *   before taking the max, so res_target means the same thing on every mesh.  Applied
 *   consistently to the iteration norm, the line-search merit and the patch81 accepted-state
 *   diagnostic.  Deliberately NOT applied inside GMRES (the Krylov perturbation epsilon and
 *   patch87 track the raw F).  Default 0 = the shipped norm, bit-identical.
 * ===================================================================== */
/* [patch111] mesh grading strength actually built:
 *   mesh_hratio111 = max(hx)/min(hx) over the x profile (1.0 = uniform), mesh_sref111 = the row-sum of
 *   patch101 evaluated at the COARSEST face, used only to report what the normalised target means in
 *   absolute (legacy) units.  Both are written by init_data() after the GRADED_X profile is chosen, so a
 *   refused GRADED_X request (which silently keeps the uniform mesh) is measured, not assumed. */
double RowScale101(size_t i, AppData *data)
{
    size_t ip = (i + 1 < NX) ? i : (NX - 2);   /* hx[0..NX-2] are the intervals */
    size_t im = (ip > 0) ? ip - 1 : 0;
    double s = 1.0/(data->hx[ip] * data->vol[ip]) + 1.0/(data->hx[im] * data->vol[ip])
             + 2.0/(data->dy * data->dy) + 2.0/(data->dz * data->dz);
    return (s > 1e-300) ? s : 1.0;
}

/* =====================================================================
 * [patch113] HX_CORR - second-order (mesh-conservative) correction of the x-Poisson
 *   face flux on a GRADED, i.e. variable-length, mesh.
 *
 *   The shipped row (patch48a) IS the conservative finite-volume face form
 *       F_i = ( q_{i+1/2} - q_{i-1/2} ) / vol[i],  q_{i+1/2} = (V_{i+1}-V_i)/hx[i],
 *       cxp = 1/(hx[i] vol[i]), cxm = 1/(hx[i-1] vol[i]).
 *   On a UNIFORM mesh that is the usual second-order Laplacian.  On a graded mesh it
 *   carries a FIRST-order term.  Exact check with V(x)=x^3, h_p=hx[i], h_m=hx[i-1]:
 *       D2 = 2[ h_m V_{i+1} - (h_m+h_p) V_i + h_p V_{i-1} ] / (h_p h_m (h_p+h_m))
 *          = 6x + 2(h_p - h_m) = V'' + (h_p - h_m) V'''/3
 *   (verified numerically 12/31 06:2x: h_m=0.1,h_p=0.135 -> err +0.070 = 0.035*6/3;
 *    h_m=0.05,h_p=0.02 -> err -0.060;  h_m=h_p -> 0).  Every geometric ramp
 *   (hx[i]/hx[i-1] = RATIO, 1.30..1.35 in the presets) therefore holds the Poisson
 *   equation at FIRST order, and a mesh-refinement study would be measuring the mesh,
 *   not the device.
 *
 *   Fix (chosen after measuring three candidates, build112/hxcorr_test.c, 12/31 06:4x,
 *   patch108-style profile H_FINE 0.0208 lu, RATIO 1.35, bulk cap 0.125, L fixed):
 *     ship  max|D2 - V''| = 4.84e-02 (x^3) at NX=140, and it only halves when NX doubles
 *            -> FIRST order, exactly the (h_p-h_m)V'''/3 term.
 *     B  correct each face gradient to V'(face):  q = g - h^2 V'''_face/24
 *            -> 3.63e-02 (25% better, still first order; the two faces of a control
 *               volume are not symmetric about the node when h_p != h_m).
 *     C  node-form removal of the leading term:  D2 - (h_p-h_m)V'''_node/3
 *            -> 1.08e-10 (round-off: exact for x^3 and x^2+x^3/2) but the correction is
 *               NOT in divergence form, so the discrete Gauss-law identity of the row is
 *               no longer a telescoping sum.
 *     D  chosen: keep it CONSERVATIVE by making the correction part of a single-valued
 *               face flux, the node-form term averaged onto the two faces that bound it,
 *                   q_{f} -> q_{f} - (hx[f]^2/12) ( V'''_{node f} + V'''_{node f+1} )
 *            -> 1.16e-10, i.e. as exact as C, and F_i = (q_{i+1/2}-q_{i-1/2})/vol[i]
 *               remains a telescoping sum, so the FV conservation of patch48a is kept.
 *               On the smooth sin(3x) test (error dominated by the fixed coarse bulk face)
 *               D and C both sit ~18% below the shipped value at NX=140.
 *   V'''_node uses a 5-point non-uniform fit (exact through x^4), centred where possible
 *   and one-sided at the two ends.  The weights depend on hx only -> precomputed once in
 *   init_data().  Applied to the Poisson row ONLY; the Scharfetter-Gundersen carrier
 *   fluxes keep the shipped face form.  HX_CORR unset/0 = shipped code, bit-identical.
 * ===================================================================== */
/* the four statics (hx_corr113 / fn_nd113 / fn_w113 / fc_c113) are defined above,
 * just before ComputeResidual_SG, which is the first place they are used. */

double T3node113(size_t i, const double * RES U, size_t j, size_t k)
{
    const double *w113 = fn_w113 + 5*i;
    const int    *n113 = fn_nd113 + 5*i;
    double s113 = 0.0;
    int a113;
    for (a113 = 0; a113 < 5; a113++) s113 += w113[a113] * U[ get_idx((size_t)n113[a113], j, k) ];
    return s113;
}

void BuildFaceCorr113(AppData *data)
{
    size_t nf = NX - 1, f, n113;
    double *xs113 = (double *)malloc(NX * sizeof(double));
    double hmax113 = 0.0, err113 = 0.0;
    int bad113 = 0;

    if (xs113 == NULL) {
        printf(" [patch113] HX_CORR cannot allocate node positions - correction OFF\n");
        hx_corr113 = 0; return;
    }
    fn_nd113 = (int *)malloc(5 * NX * sizeof(int));
    fn_w113  = (double *)malloc(5 * NX * sizeof(double));
    fc_c113  = (double *)malloc(nf * sizeof(double));
    if (fn_nd113 == NULL || fn_w113 == NULL || fc_c113 == NULL) {
        printf(" [patch113] HX_CORR allocation failed - correction OFF\n");
        hx_corr113 = 0; free(xs113); return;
    }
    xs113[0] = 0.0;
    for (f = 0; f + 1 < NX; f++) xs113[f+1] = xs113[f] + data->hx[f];

    /* V'''_node from a 5-point non-uniform fit: sum_k w_k d_k^m = 6 for m=3 and 0 for
     * m=0,1,2,4 (d measured from the node), so it is exact through x^4.  Centred where
     * possible, one-sided at the two ends. */
    for (n113 = 0; n113 < NX; n113++) {
        int    s[5], k, m, r, ok = 1;
        double d[5], A[5][6];

        if (n113 >= 2 && (size_t)(n113 + 2) <= NX - 1) { s[0]=(int)n113-2; s[1]=(int)n113-1; s[2]=(int)n113;   s[3]=(int)n113+1; s[4]=(int)n113+2; }
        else if (n113 <= 1)                            { s[0]=0;           s[1]=1;           s[2]=2;           s[3]=3;           s[4]=4;         }
        else                                           { s[0]=(int)NX-5;   s[1]=(int)NX-4;   s[2]=(int)NX-3;   s[3]=(int)NX-2;   s[4]=(int)NX-1; }
        for (k = 0; k < 5; k++) { d[k] = xs113[(size_t)s[k]] - xs113[n113]; fn_nd113[5*n113+k] = s[k]; }
        for (m = 0; m < 5; m++) {
            for (k = 0; k < 5; k++) {
                double pw = 1.0; int q;
                for (q = 0; q < m; q++) pw *= d[k];
                A[m][k] = pw;
            }
            A[m][5] = (m == 3) ? 6.0 : 0.0;
        }
        for (m = 0; m < 5; m++) {                       /* Gauss-Jordan with partial pivoting */
            double best = fabs(A[m][m]); int piv = m;
            for (r = m + 1; r < 5; r++) if (fabs(A[r][m]) > best) { best = fabs(A[r][m]); piv = r; }
            if (best < 1e-12) { ok = 0; break; }
            if (piv != m) for (k = 0; k < 6; k++) { double t = A[m][k]; A[m][k] = A[piv][k]; A[piv][k] = t; }
            for (r = 0; r < 5; r++) if (r != m) {
                double fac = A[r][m] / A[m][m];
                for (k = m; k < 6; k++) A[r][k] -= fac * A[m][k];
            }
        }
        for (k = 0; k < 5; k++) fn_w113[5*n113+k] = ok ? A[k][5] / A[k][k] : 0.0;
        if (!ok) bad113++;
    }
    for (f = 0; f < nf; f++) {
        fc_c113[f] = data->hx[f] * data->hx[f] / 12.0;
        if (data->hx[f] > hmax113) hmax113 = data->hx[f];
        if (f > 0) { double e113 = fabs(data->hx[f] - data->hx[f-1]); if (e113 > err113) err113 = e113; }
    }
    free(xs113);
    printf(" [patch113] HX_CORR = 1: x-Poisson face flux corrected to 2nd order,"
           "  q_f -= (hx[f]^2/12)(V'''_f + V'''_{f+1});  %d node stencils weighted, %d degenerate."
           "  Shipped 1st-order term removed = (hx[i]-hx[i-1])*V'''/3, max face jump |dh|=%.6f lu at"
           "  hmax=%.6f lu (%.1f%% of the coarse face).\n",
           (int)NX, bad113, err113, hmax113, 100.0*err113/hmax113);
}

/* patch92: one 3x3 block-tridiagonal Thomas sweep ALONG y (dir=1, stride NX, length NY)
 * or along z (dir=2, stride NX*NY, length NZ).  Same diagonal blocks as the x-line routine
 * (all six neighbours are already folded into them), but the SUB/UPPER blocks are taken in the
 * chosen direction, so the coupling that the x sweep only approximates is handled exactly here.
 * Contacts (is_boundary) stay identity; y/z ends are insulating walls, handled by the residual's
 * "out-of-range neighbour = self" convention, i.e. they are ordinary unknowns of the line.
 * row_eq51 / prec_offdiag54 modes are deliberately NOT reproduced here (both default off). */
/* patch94: po94 != 0 -> in the sweep direction ONLY the Poisson row keeps its off-diagonal coupling
 * (Bb/Cc carrier entries stay 0).  Rationale: this 1D-like junction carries the y/z current through
 * the electric field (Poisson) only; making the CARRIER rows exact along y amplified the near-null
 * space and saturated GMRES at m=300 (measured 12/20 11:5x, PREC_YZ=1). env values: 3 = y Poisson-only, 4 = y+z. */
