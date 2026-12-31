/* JFNK5_current.c - [patch128] split of JFNK5.c (original lines 294..429) */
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

double Calculate_Terminal_Current(double * RES U, AppData *data) {
    double total_I_anode;
    double c_x;
    double * RES V_ptr;
    double * RES fn_ptr;
    double * RES fp_ptr;
    size_t j, k;

    total_I_anode = 0.0;
    c_x = 1.0 / (data->hx[0] * data->hx[0]);   /* patch48a: face spacing at the contact */
    if (cur_fix72) c_x = 1.0 / data->hx[0];   /* patch72: a face flux divided by one spacing = current density */

    V_ptr  = U;
    fn_ptr = U + N3;
    fp_ptr = U + 2 * N3;
#ifdef OMP
    #ifdef OMP
    double ipart[128];
    { int tz0; for (tz0 = 0; tz0 < 128; tz0++) ipart[tz0] = 0.0; }
    #endif
    #pragma omp parallel for collapse(2) schedule(static,64)
#endif
    for (k = 0; k < NZ; k++) {
        for (j = 0; j < NY; j++) {
            size_t idx_0 = 0 + j * NX + k * NX * NY;
            size_t idx_1 = 1 + j * NX + k * NX * NY;

            double V_0  = V_ptr[idx_0];
            double fn_0 = fn_ptr[idx_0];
            double fp_0 = fp_ptr[idx_0];

            double V_1  = V_ptr[idx_1];
            double fn_1 = fn_ptr[idx_1];
            double fp_1 = fp_ptr[idx_1];

            double dV_n = V_0 - V_1;
            double dfn  = fn_0 - fn_1;
            double avg_fn = 0.5 * (fn_0 + fn_1);
            double Bp,Bm;
            Bp = Bernoulli( dV_n);
            Bm = Bernoulli(-dV_n);
/*
            B_pair(dV_n, &Bp,&Bm);
            double Jn_x = c_x * exp(V_0 - avg_fn) * (
                 Bp * exp(0.5 * dfn) - Bm * exp(-0.5 * dfn)
            );
*/
            double h_dfn = 0.5 * dfn;
            /* ★修正: 電子フラックスも密度明示の対応に統一（平衡で Jn_x = 0） */
            double n_0 = safe_exp(V_0 - fn_0), n_1 = safe_exp(V_1 - fn_1);
            double Jn_x = c_x * ( Bp * n_0 - Bm * n_1 );   /* patch13: 残差側と同一の対応 */

            double dfp  = fp_0 - fp_1;
            double avg_fp = 0.5 * (fp_0 + fp_1);
/*
            double Jp_x = c_x * exp(avg_fp - V_0) * (
                Bm * exp(0.5 * dfp) - Bp * exp(-0.5 * dfp)
            );
*/
            double h_dfp = 0.5 * dfp;
            /* ★修正: B(-dV) を p_0 に, B(dV) を p_1 に対応させる（平衡で Jp_x = 0 になる定義） */
            double p_0 = safe_exp(fp_0 - V_0);
            double p_1 = safe_exp(fp_1 - V_1);
            double Jp_x = c_x * ( Bm * p_0 - Bp * p_1 );
            if (d_ratio85 != 1.0) Jp_x *= d_ratio85;   /* patch85: the reported terminal current must use the same D_p as the residual (default 1.0 = unchanged) */

            #ifdef OMP
            if (omp_get_thread_num() < 128) ipart[omp_get_thread_num()] += (Jp_x - Jn_x);
            #else
            total_I_anode += (Jp_x - Jn_x);
            #endif
        }
    }
    #ifdef OMP
    { int tz0; for (tz0 = 0; tz0 < 128; tz0++) total_I_anode += ipart[tz0]; }
    #endif
    return total_I_anode * (data->dy * data->dz);
}


// 3x3行列式（デタミナント）の計算
double calc_det3x3(double M[3][3]) {
    return M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1])
         - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0])
         + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0]);
}

// クラメルの公式による 3x3 連立方程式 M * v = w の求解
void Solve3x3(double M[3][3], double w[3], double v[3])
{
    double m00;
    double m10,m11,m12;
    double m20,m21,m22;

    double det = calc_det3x3(M);

    //19:28 2026年10月14日
    if (fabs(det) < 1e-20) { // -5 //1e-15
        v[0] = w[0] / (M[0][0] + 1e-12);
        v[1] = w[1] / (M[1][1] + 1e-12);
        v[2] = w[2] / (M[2][2] + 1e-12);
        printf("Solve3x3: too small Detaminant: %e\n",det);
        fflush(stdout);
        return;
    }
    double invDet = 1.0 / det;

    v[0] = invDet * (
        w[0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1]) -
        M[0][1] * (w[1] * M[2][2] - M[1][2] * w[2]) +
        M[0][2] * (w[1] * M[2][1] - M[1][1] * w[2])
    );
    v[1] = invDet * (
        M[0][0] * (w[1] * M[2][2] - M[1][2] * w[2]) -
        w[0] * (M[1][0] * M[2][2] - M[1][2] * M[2][0]) +
        M[0][2] * (M[1][0] * w[2] - w[1] * M[2][0])
    );
    v[2] = invDet * (
        M[0][0] * (M[1][1] * w[2] - w[1] * M[2][1]) -
        M[0][1] * (M[1][0] * w[2] - w[1] * M[2][0]) +
        w[0] * (M[1][0] * M[2][1] - M[1][1] * M[2][0])
    );
}


// --- 物理残差関数の計算 (ポアソン & SG連続式：完全復元版) ---

/* [patch113] forward declarations.  ComputeResidual_SG is earlier in this file than the patch113
 * block that holds the algebra (and the measured B/C/D comparison) plus BuildFaceCorr113, so the
 * four statics and the helper prototype are declared here and defined there. */
double T3node113(size_t i, const double * RES U, size_t j, size_t k);

