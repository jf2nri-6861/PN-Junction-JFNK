/* JFNK5_anderson.c - [patch128] split of JFNK5.c (original lines 3213..3595) */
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

int anderson_gauss_solver(double **A, double *b, double *x, int n) {
    for (int i = 0; i < n; i++) {
        int max_row = i;
        for (int k = i + 1; k < n; k++) {
            if (fabs(A[k][i]) > fabs(A[max_row][i])) max_row = k;
        }
        // ピボット閾値を 1e-12 に再調整（細かすぎる数落ちのみを確実に弾く）
        if (fabs(A[max_row][i]) < 1e-12) return 0;

        double *temp = A[i]; A[i] = A[max_row]; A[max_row] = temp;
        double t = b[i]; b[i] = b[max_row]; b[max_row] = t;

        for (int k = i + 1; k < n; k++) {
            double factor = A[k][i] / A[i][i];
            for (int j = i; j < n; j++) A[k][j] -= factor * A[i][j];
            b[k] -= factor * b[i];
        }
    }
    for (int i = n - 1; i >= 0; i--) {
        x[i] = b[i];
        for (int j = i + 1; j < n; j++) x[i] -= A[i][j] * x[j];
        x[i] /= A[i][i];

        // ★【緩和】クランプ閾値を 10.0 から 50.0 に引き上げ、アンダーソンの推進力を解放
        //if (fabs(x[i]) > 50.0) {
        //    for (int k = 0; k < n; k++) x[k] = 0.0;
        //    return 0;
        //}
    }
    return 1;
}


// 任意履歴数対応版アンダーソン加速
// 任意履歴数対応版アンダーソン加速（データ競合・数値爆発 完全対策版）
// 任意履歴数対応版アンダーソン加速（バッファ完全同調・データ競合対策版）
/* ================================================================= *
 * 3. 【HPC最適化版】メモリ一括確保型の任意履歴数対応アンダーソン加速
 *    毎ループのmalloc/freeを完全に排除し、100万格子でもメモリ断片化を起こしません。
 * ================================================================= */
void Apply_Anderson_Acceleration_Generic(AppData *data,
    double *U, double *F, double *dU, double **G_hist,
    double **F_hist, int hist_valid, double *U_next)
{
    size_t d;
    int i, j;

#ifdef OMP
    #pragma omp parallel for schedule(static,64)
#endif
    for (d = 0; d < TOTAL_DIM; d++) {
        and_G_curr[d] = U[d] + dU[d];
    }

    int m_max = mAndersonHist;
    int m_anderson = (hist_valid < m_max) ? hist_valid : m_max;

    /* 履歴がまだない段階（初回反復）は安全にフォールバック */
    if (m_anderson < 1) {
#ifdef OMP
        #pragma omp parallel for schedule(static,64)
#endif
        for (d = 0; d < TOTAL_DIM; d++) {
            U_next[d] = U[d] + 0.05 * dU[d];
        }
        return;
    }

    /* ワーク配列の再利用に伴うゼロクリア（有効な履歴サイズ分のみ） */
    memset(and_rhs, 0, m_anderson * sizeof(double));
    memset(and_alpha, 0, m_anderson * sizeof(double));
    for (i = 0; i < m_anderson; i++) {
        memset(and_E[i], 0, m_anderson * sizeof(double));
    }

    int base_idx = (hist_valid < m_max) ? (hist_valid - 1) : (m_max - 1);

    /* 差分ベクトル（dF, dG）の計算 */
    for (i = 0; i < m_anderson; i++) {
        int hist_idx = base_idx - (m_anderson - 1) + i; //20261030


#ifdef OMP
        #pragma omp parallel for schedule(static,64)
#endif
        for (d = 0; d < TOTAL_DIM; d++) {
            and_dF[i][d] = F[d] - F_hist[hist_idx][d];
            and_dG[i][d] = and_G_curr[d] - G_hist[hist_idx][d];  /* 修正: 過去の不動点との差 */
        }
    }

    /* --- 正規方程式（最小二乗システム）の構築 --- */
    const int *is_bnd = data->is_boundary;

    for (i = 0; i < m_anderson; i++) {
        double r_sum = 0.0;
#ifdef OMP
        #ifdef OMP
        double rp1[128];
        { int tz0; for (tz0 = 0; tz0 < 128; tz0++) rp1[tz0] = 0.0; }
        #endif
        #pragma omp parallel for schedule(static,64)
#endif
        for (d = 0; d < TOTAL_DIM; d++) {
            size_t grid_idx = d % N3;
            if (is_bnd && is_bnd[grid_idx]) continue;
            #ifdef OMP
            if (omp_get_thread_num() < 128) rp1[omp_get_thread_num()] += and_dF[i][d] * F[d];
            #else
            r_sum += and_dF[i][d] * F[d];
            #endif
        }
        #ifdef OMP
        { int tz0; for (tz0 = 0; tz0 < 128; tz0++) r_sum += rp1[tz0]; }
        #endif
        and_rhs[i] = r_sum;

        for (j = 0; j < m_anderson; j++) {
            double e_sum = 0.0;
#ifdef OMP
            #ifdef OMP
            double ep1[128];
            { int tz0; for (tz0 = 0; tz0 < 128; tz0++) ep1[tz0] = 0.0; }
            #endif
            #pragma omp parallel for schedule(static,64)
#endif
            for (d = 0; d < TOTAL_DIM; d++) {
                size_t grid_idx = d % N3;
                if (is_bnd && is_bnd[grid_idx]) continue;
                #ifdef OMP
                if (omp_get_thread_num() < 128) ep1[omp_get_thread_num()] += and_dF[i][d] * and_dF[j][d];
                #else
                e_sum += and_dF[i][d] * and_dF[j][d];
                #endif
            }
            #ifdef OMP
            { int tz0; for (tz0 = 0; tz0 < 128; tz0++) e_sum += ep1[tz0]; }
            #endif
            and_E[i][j] = e_sum;
        }
    }

    /* 数値的安定化（リッジ正則化） */
    for (i = 0; i < m_anderson; i++) {
        and_E[i][i] += 1e-5 * (and_E[i][i] + 1.0); //1e-11
    }

    /* 連立方程式の求解と解ベクトルの更新 */
    if (anderson_gauss_solver(and_E, and_rhs, and_alpha, m_anderson)) {
    /*
        printf("  [Anderson] alpha = ");
        for (i = 0; i < m_anderson; i++) {
            printf("%9.3e ", and_alpha[i]);
        }
            printf("\n");
    */
        for (i = 0; i < m_anderson; i++) {
            if (and_alpha[i] >  AndersonClip ) and_alpha[i] =  AndersonClip;
            if (and_alpha[i] < -AndersonClip ) and_alpha[i] = -AndersonClip;
        }

        double beta = 1.0;   /* 0.1 だと?反復10%前進 = decrement 0.900 固定の正体 */
        double alpha_norm = 0.0;
        for(i = 0; i < m_anderson; i++)
            alpha_norm += and_alpha[i]*and_alpha[i];

        if (alpha_norm > 50.0) {
            beta = 0.3;
        }

#ifdef OMP
        #pragma omp parallel for schedule(static,64)
#endif
        for (size_t d = 0; d < TOTAL_DIM; d++) {
            double u_anderson = and_G_curr[d];
            for (int i = 0; i < m_anderson; i++) {
                u_anderson -= and_alpha[i] * and_dG[i][d];
            }
            U_next[d] = U[d] + beta * (u_anderson - U[d]);
        }
    } else {
        /* ソルバーが失敗した場合は、安全な極小ステップでフォールバック */
#ifdef OMP
        #pragma omp parallel for schedule(static,64)
#endif
        for (d = 0; d < TOTAL_DIM; d++) {
            U_next[d] = U[d] + 0.01 * dU[d];
        }
    }

    /* 履歴シフト時にヌルポインタ参照を起こさないよう、不要なガードは全撤廃 */

    printf("  [Anderson] alpha = ");
    for (i = 0; i < m_anderson; i++) {
        printf("%9.3e ", and_alpha[i]);
    }
    printf("\n");
}


void Apply_Anderson_Acceleration_Generic1(AppData *data,
    double *U, double *F, double *dU, double **U_hist,
    double **F_hist, int iter, double *U_next)
{
    size_t d;
    int i, j;

    double *G_curr = (double*)malloc(TOTAL_DIM * sizeof(double));
#ifdef OMP //1
    #pragma omp parallel for schedule(static,64)
#endif
    for (d = 0; d < TOTAL_DIM; d++) {
        G_curr[d] = U[d] + dU[d];
    }

    // ★ Krylovサイズではなく、アンダーソン加速専用の有効履歴数を算出
    int m_max = mAndersonHist; // 例: 3
    int m_anderson = (iter < m_max) ? iter : m_max;

    // 履歴がまだない段階（iter = 0 など）はフォールバック
    if (m_anderson < 1) {
#ifdef OMP //2
        #pragma omp parallel for schedule(static,64)
#endif
        for (d = 0; d < TOTAL_DIM; d++) {
            U_next[d] = U[d] + 0.05 * dU[d];
        }
        free(G_curr);
        return;
    }

    // ★ m_anderson のサイズで配列を確保
    double **E = (double **)malloc(m_anderson * sizeof(double *));
    for (i = 0; i < m_anderson; i++) E[i] = (double *)calloc(m_anderson, sizeof(double));
    double *rhs = (double *)calloc(m_anderson, sizeof(double));
    double *alpha = (double *)calloc(m_anderson, sizeof(double));

    double **dF = (double **)malloc(m_anderson * sizeof(double *));
    double **dG = (double **)malloc(m_anderson * sizeof(double *));

    // 有効な過去履歴のベースインデックス算出
    int base_idx = (iter < m_max) ? (iter - 1) : (m_max - 1);

    for (i = 0; i < m_anderson; i++) {
        dF[i] = (double *)malloc(TOTAL_DIM * sizeof(double));
        dG[i] = (double *)malloc(TOTAL_DIM * sizeof(double));

        // mAndersonHist の範囲内 (0 ~ m_max-1) に正しくマッピング
        int hist_idx = base_idx - (m_anderson - 1) + i;

#ifdef OMP //3
        #pragma omp parallel for schedule(static,64)
#endif
        for (d = 0; d < TOTAL_DIM; d++) {
            dF[i][d] = F[d] - F_hist[hist_idx][d];
            dG[i][d] = G_curr[d] - (U_hist[hist_idx][d] + dU[d]);
        }
    }

    // --- 正規方程式の構築 ---
    const int *is_bnd = data->is_boundary;

    for (i = 0; i < m_anderson; i++) {
        double r_sum = 0.0;
#ifdef OMP //4
        #ifdef OMP
        double rp2[128];
        { int tz0; for (tz0 = 0; tz0 < 128; tz0++) rp2[tz0] = 0.0; }
        #endif
        #pragma omp parallel for schedule(static,64)
#endif
        for (d = 0; d < TOTAL_DIM; d++) {
            size_t grid_idx = d % N3;
            if (is_bnd && is_bnd[grid_idx]) continue;
            #ifdef OMP
            if (omp_get_thread_num() < 128) rp2[omp_get_thread_num()] += dF[i][d] * F[d];
            #else
            r_sum += dF[i][d] * F[d];
            #endif
        }
        #ifdef OMP
        { int tz0; for (tz0 = 0; tz0 < 128; tz0++) r_sum += rp2[tz0]; }
        #endif
        rhs[i] = r_sum;

        for (j = 0; j < m_anderson; j++) {
            double e_sum = 0.0;
#ifdef OMP //5
            #ifdef OMP
            double ep2[128];
            { int tz0; for (tz0 = 0; tz0 < 128; tz0++) ep2[tz0] = 0.0; }
            #endif
            #pragma omp parallel for schedule(static,64)
#endif
            for (d = 0; d < TOTAL_DIM; d++) {
                size_t grid_idx = d % N3;
                if (is_bnd && is_bnd[grid_idx]) continue;
                #ifdef OMP
                if (omp_get_thread_num() < 128) ep2[omp_get_thread_num()] += dF[i][d] * dF[j][d];
                #else
                e_sum += dF[i][d] * dF[j][d];
                #endif
            }
            #ifdef OMP
            { int tz0; for (tz0 = 0; tz0 < 128; tz0++) e_sum += ep2[tz0]; }
            #endif
            E[i][j] = e_sum;
        }
    }

    // 数値的安定化のリッジ正則化
    for (i = 0; i < m_anderson; i++) {
        E[i][i] += 1e-11 * (E[i][i] + 1.0);
    }

    // 連立方程式の求解とアンダーソン更新
    if (anderson_gauss_solver(E, rhs, alpha, m_anderson)) {
        for (i = 0; i < m_anderson; i++) {
            if (alpha[i] >  AndersonClip ) alpha[i] =  AndersonClip;
            if (alpha[i] < -AndersonClip ) alpha[i] = -AndersonClip;
        }

        double beta = 0.2;
        double alpha_norm = 0.0;
        for(i = 0; i < m_anderson; i++) alpha_norm += alpha[i]*alpha[i];

        if (alpha_norm > 50.0) {
            beta = 0.01;
        }

#ifdef OMP //6
        #pragma omp parallel for schedule(static,64)
#endif
        for (size_t d = 0; d < TOTAL_DIM; d++) {
            double u_anderson = G_curr[d];
            for (int i = 0; i < m_anderson; i++) {
                if(dG[i] != NULL){
                    u_anderson -= alpha[i] * dG[i][d];
                }
            }
            U_next[d] = U[d] + beta * (u_anderson - U[d]);
        }
    } else {
#ifdef OMP
        #pragma omp parallel for schedule(static,64)
#endif
        for (d = 0; d < TOTAL_DIM; d++) {
            U_next[d] = U[d] + 0.01 * dU[d];
        }
    }
/*
    // 物理的未然防止用ハードガード
#ifdef OMP
    #pragma omp parallel for schedule(static,64)
#endif
    for (d = 0; d < N3; d++) {
        if (!is_bnd || !is_bnd[d]) {
            double V_val  = U_next[d];
            double fn_val = U_next[d + N3];
            double fp_val = U_next[d + 2 * N3];

            if (V_val - fn_val > 40.0)  U_next[d + N3]     = V_val - 40.0;
            if (V_val - fn_val < -40.0) U_next[d + N3]     = V_val + 40.0;
            if (fp_val - V_val > 40.0)  U_next[d + 2 * N3] = V_val + 40.0;
            if (fp_val - V_val < -40.0) U_next[d + 2 * N3] = V_val - 40.0;
        }
    }
*/
    printf("  [Anderson] alpha = ");
    for (i = 0; i < m_anderson; i++) {
        printf("%9.3e ", alpha[i]);
    }
    printf("\n");

    // メモリ解放
    for (i = 0; i < m_anderson; i++) {
        free(dF[i]);
        free(dG[i]);
        free(E[i]);
    }
    free(dF); free(dG); free(E); free(rhs); free(alpha); free(G_curr);
}

