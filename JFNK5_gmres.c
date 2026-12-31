/* JFNK5_gmres.c - [patch128] split of JFNK5.c (original lines 2238..2780) */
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

    double **V_krylov;
    double **H;
    double *cos_g;
    double *sin_g;
    double *g;

    // ★【超重要】Krylovループ内部の巨大ワーク配列を外側で1回だけ確保！
    double *Z;
    double *U_perturbed;
    double *F_perturbed;
    double *W;
    /* [patch116b] Arnoldi の Gram-Schmidt で i ごとに h_ij を一旦保持する scratch。
     * 以前は #ifdef OMP 側に `double hj_arr[1024]`（スタック 8 KB）を置いていたが、
     *添字 i は j (= 0..mJFNK-1) まで進む。patch107 で GMRES_M が 10..2000 を受理するため、
     * mJFNK>1024 のとき hj_arr[1024..] へ書くスタック溢れ（UB）になっていた。
     * ここで (mJFNK+1) 個をヒープ確保し、JFNK_GMRES_ALLOC/FREE の一部にする。 */
    double *hj_scr116 = NULL;

void JFNK_GMRES_ALLOC( int m)
{
    // 1. メモリの一括確保（ループの外側で行う）
    /* [patch106] NULL チェック追加。確保に成功している間の挙動は従来と完全に同一。
     * V_krylov だけで (m+1)*TOTAL_DIM*8 バイトを要求する (TOTAL_DIM = 3*N3 = 84,000 なので
     * m=300 -> 0.19 GB、m=1200 -> 0.75 GB。記憶されがちな「2 GB」ではない)。
     * 失敗を無検査だと後段 (Arnoldi の V_krylov[j][i] 書き込み) で暗いデータ破壊になる。
     * ここでは明示的に abort して GB 単位で報告する。 */
    V_krylov = (double**)malloc((m + 1) * sizeof(double *));
    if (V_krylov == NULL) {
        printf(" [patch106] malloc failed for V_krylov pointer array (m=%d) - abort\n", m);
        exit(EXIT_FAILURE);
    }
    for (int i = 0; i <= m; i++) {
        V_krylov[i] = (double*)calloc(TOTAL_DIM, sizeof(double));
        if (V_krylov[i] == NULL) {
            printf(" [patch106] calloc failed for Krylov vector %d/%d (m=%d, %.2f GB needed for V_krylov alone) - abort\n",
                   i, m + 1, m, ((double)(m + 1) * TOTAL_DIM * 8) / (1024.0 * 1024.0 * 1024.0));
            exit(EXIT_FAILURE);
        }
    }
    H = (double**)malloc((m + 1) * sizeof(double *));
    for (int i = 0; i <= m; i++) {
        H[i] = (double*)calloc(m+1, sizeof(double));
    }
    cos_g = (double*)calloc(m+1, sizeof(double));
    sin_g = (double*)calloc(m+1, sizeof(double));
    g     = (double*)calloc(m+1, sizeof(double));
    if (cos_g == NULL || sin_g == NULL || g == NULL) {
        printf(" [patch106] calloc failed for the Givens / Hessenberg arrays (m=%d) - abort\n", m);
        exit(EXIT_FAILURE);
    }

    // ★【超重要】Krylovループ内部の巨大ワーク配列を外側で1回だけ確保！
    Z           = (double*)calloc(TOTAL_DIM, sizeof(double));
    U_perturbed = (double*)malloc(TOTAL_DIM * sizeof(double));
    F_perturbed = (double*)malloc(TOTAL_DIM * sizeof(double));
    W           = (double*)calloc(TOTAL_DIM, sizeof(double));
    if (Z == NULL || U_perturbed == NULL || F_perturbed == NULL || W == NULL) {
        printf(" [patch106] calloc/malloc failed for the Arnoldi work arrays (TOTAL_DIM = %.0f, 4 arrays = %.2f GB) - abort\n",
               (double)TOTAL_DIM, (4.0 * TOTAL_DIM * 8) / (1024.0 * 1024.0 * 1024.0));
        exit(EXIT_FAILURE);
    }
    /* [patch116b] Gram-Schmidt の h_ij scratch を Krylov 次元に合わせる (従来は固定 1024)。
     * 使用量は (m+1)*8 バイトのみ (m=2000 で 16 KB)。 */
    hj_scr116 = (double*)calloc((size_t)(m + 1), sizeof(double));
    if (hj_scr116 == NULL) {
        printf(" [patch116] calloc failed for the Gram-Schmidt h_ij scratch (%d doubles, m=%d) - abort\n", m + 1, m);
        exit(EXIT_FAILURE);
    }
    printf(" [patch116] h_ij scratch sized to the Krylov dimension: %d entries (was a fixed 1024-byte-count array)\n", m + 1);
}

void JFNK_GMRES_FREE( int m)
{
    // --- 一括解放（二重解放バグを解消） ---
    free(Z); free(U_perturbed); free(F_perturbed); free(W);
    free(hj_scr116); hj_scr116 = NULL;   /* [patch116b] */
      free(cos_g); free(sin_g); free(g);

    for (size_t i = 0; i <= (size_t)m; i++) {
        free(V_krylov[i]); free(H[i]);
    }
    free(V_krylov); free(H);
}

// --- 右前処理付き JFNK GMRES(20) ソルバー ---
// --- 右前処理付き JFNK GMRES(20) ソルバー（最適化・バグ修正版） ---

/* patch87: measure the TRUE linear residual of a Krylov solution with the same finite-difference
 * operator the Arnoldi loop uses:   J dU ~= (F(U + s*dU) - F(U)) / s ,   r = F + J dU.
 * Returns ||r||_inf / max|F| (max|F| over interior nodes, i.e. the same norm as max_res) and
 * writes r into rout when rout != NULL.  The perturbation recipe mirrors the Arnoldi matvec
 * (dynamic epsilon from the residual size, one scalar perturbation length for the whole vector). */
double TrueLinearResidual87(double *U, double *F_cur, double *dU, AppData *data, double *rout)
{
    size_t t87;
    double uscale87 = 0.0, zmax87 = 0.0, maxf87 = 0.0;
    for (t87 = 0; t87 < TOTAL_DIM; t87++) {
        double a87 = fabs(dU[t87]);  if (a87 > zmax87) zmax87 = a87;
        double b87 = fabs(U[t87]);   if (b87 > uscale87) uscale87 = b87;
    }
    for (t87 = 0; t87 < TOTAL_DIM; t87++) {
        size_t gi87 = t87 % N3;
        if (!data->is_boundary[gi87]) { double c87 = fabs(F_cur[t87]); if (c87 > maxf87) maxf87 = c87; }
    }
    double eps87 = 1e-7;
    if (maxf87 > 1.0e+05) { eps87 = 1.0e-7 * (maxf87 / 1.0e+05); if (eps87 > 1.0e-4) eps87 = 1.0e-4; }
    double scal87 = (zmax87 > 1e-300) ? eps87 * (uscale87 + 1.0) / zmax87 : eps87;
    if (scal87 <= 0.0) scal87 = eps87;
#ifdef OMP
    #pragma omp parallel for schedule(static,64)
#endif
    for (t87 = 0; t87 < TOTAL_DIM; t87++) U_perturbed[t87] = U[t87] + scal87 * dU[t87];
    ComputeResidual_SG(U_perturbed, F_perturbed, data);
    double rmax87 = 0.0;
#ifdef OMP
    #pragma omp parallel for schedule(static,64) reduction(max:rmax87)
#endif
    for (t87 = 0; t87 < TOTAL_DIM; t87++) {
        double jd87 = (F_perturbed[t87] - F_cur[t87]) / scal87;
        double r87  = F_cur[t87] + jd87;
        if (rout != NULL) rout[t87] = r87;
        double ar87 = fabs(r87); if (ar87 > rmax87) rmax87 = ar87;
    }
    diag_gmres_true62 = rmax87;
    return (maxf87 > 0.0) ? rmax87 / maxf87 : rmax87;
}
int JFNK_GMRES_20(int m, double * RES U, double *F_current, double *dU, AppData *data) {
    SOR_Cache121(U, data);   /* [patch121d] U is frozen for the whole Arnoldi loop, so the SOR
                              * coefficients and 3x3 block inverses are built ONCE per call. */
    if (xline_cache123 && row_eq51 == 0) {          /* [patch123a] x-line factor cache */
        if (xline_cache123 == 2) {                  /* reuse across calls while U is bitwise identical */
            if (XLine_Alloc123()) {
                if (!xc_valid123 || memcmp(xc_u123, U, TOTAL_DIM * sizeof(double)) != 0) {
                    XLine_Factors123(U, data);
                    memcpy(xc_u123, U, TOTAL_DIM * sizeof(double));
                }
            }
        } else {
            XLine_Factors123(U, data);
        }
    } else {
        xc_valid123 = 0;
    }
    if (yline_cache123 && (prec_yz92 == 5 || prec_yz92 == 6) && YLine_Alloc123()) {   /* [patch123b] */
        YLine_Factors123(U, data, 1);
        YLine_Factors123(U, data, 2);
    } else {
        yl_valid123[0] = yl_valid123[1] = 0;
    }
//    int im;
//    int m = 1500;
memset(cos_g, 0, sizeof(double) * (m + 1));
memset(sin_g, 0, sizeof(double) * (m + 1));
memset(g,        0, sizeof(double) * (m + 1));

/*
memset(cos_g, 0, sizeof(cos_g));
memset(sin_g, 0, sizeof(sin_g));
memset(g, 0, sizeof(double) * (m+1));
*/
    // 初期残差 r_0 = -F_current
#ifdef OMP //1
    #pragma omp parallel for schedule(static,64)
#endif
    for (size_t i = 0; i < TOTAL_DIM; i++) {
        V_krylov[0][i] = -F_current[i];
    }

    double beta = 0.0;
#ifdef OMP //2
    #ifdef OMP
    double bpart[128];
    { int tz0; for (tz0 = 0; tz0 < 128; tz0++) bpart[tz0] = 0.0; }
    #endif
    #pragma omp parallel for schedule(static,64)
#endif
    for (size_t i = 0; i < TOTAL_DIM; i++) {
        #ifdef OMP
        if (omp_get_thread_num() < 128) bpart[omp_get_thread_num()] += V_krylov[0][i] * V_krylov[0][i];
        #else
        beta += V_krylov[0][i] * V_krylov[0][i];
        #endif
    }
    #ifdef OMP
    { int tz0; for (tz0 = 0; tz0 < 128; tz0++) beta += bpart[tz0]; }
    #endif
    beta = sqrt(beta);
    // 【修正】betaが小さすぎるかNaNなら即時脱出
    if (beta < 1e-14 || isnan(beta)){
        memset(dU, 0, TOTAL_DIM * sizeof(double));
        beta = 1e-14;
    }
#ifdef OMP //3
    #pragma omp parallel for schedule(static,64)
#endif
    for (size_t i = 0; i < TOTAL_DIM; i++) {
        V_krylov[0][i] /= beta;
    }
    g[0] = beta;

    /* ★A: 方向微分の摂動長はベクトル全体で1つのスカラー（成分別εは D^-1 J D を作ってしまい、
       後退代入の解が J dU = -F を満たさなくなる）。||U||_inf はこの1回だけ計算する。 */
    double u_scale = 0.0;
#ifdef OMP
    #pragma omp parallel for reduction(max:u_scale) schedule(static,64)
#endif
    for (size_t uu = 0; uu < TOTAL_DIM; uu++) if (fabs(U[uu]) > u_scale) u_scale = fabs(U[uu]);

    int actual_m = m; // 最大反復回数
    /* ================================================================= *
     * 【動的エプシロン変速機】
     * 残差が「億」や「百万」の超巨大フリーズ領域にある時は、丸め誤差に負けないよう
     * 摂動長を自動で 1e-4 まで拡大し、JFNKの「目（傾き検知能力）」を開かせます。
     * 残差が下がるにつれて、自動的に本来の鋭い 1e-7 へと無段階で戻していきます。
     * ================================================================= */
    double epsilon = 1e-7;
    if (F_current != NULL) {
        /* メインループの max_res（F_current の最大絶対値）のスケールをここで再現 */
        double current_max_f = 0.0;
        for (size_t l = 0; l < TOTAL_DIM; l++) {
            size_t grid_idx = l % N3;
            if (!data->is_boundary[grid_idx]) {
                if (fabs(F_current[l]) > current_max_f) {
                    current_max_f = fabs(F_current[l]);
                }
            }
        }
        /* 残差の大きさに応じて 1e-7 から最大 1e-4 まで動的にスケール */
        if (current_max_f > 1.0e+05) {
            epsilon = 1.0e-7 * (current_max_f / 1.0e+05);
            if (epsilon > 1.0e-4) epsilon = 1.0e-4; /* 1e-4 を絶対上限にして安全弁を張る */
        }
    }


    // --- GMRES メインループ ---
    for (int j = 0; j < m; j++) {
        // printf("%5d \r", (int)j); fflush(stdout);
        int c = '.';

        switch( (j+1) % 300){
            case  0 : c='F'; break;
            case   5: c=':'; break;
            case  10: c='+'; break;
            case  50: c='/'; break;
            case 100: c='-'; break;
            case 150: c='&'; break;
            case 200: c='='; break;
            case 250: c='|'; break;
            default : c = 0; break;
        }
        if( j+1 > 250 && c!= 'F')
            c = '.';
        if(c) putchar(c);
        // 配列のゼロクリア（再利用のため必須）
        memset(Z, 0, TOTAL_DIM * sizeof(double));

        // 右前処理 Z = M^-1 * V_krylov[j]
        ApplyBlockDiagonalPreconditioner(V_krylov[j], Z, U, data);

            if (prec_yz92 == 5 || prec_yz92 == 6) {       /* patch98: additive scalar Poisson-row corrections */
                ScalarVLine98(Z, V_krylov[j], U, data, 1);
                ScalarVLine98(Z, V_krylov[j], U, data, 2);
            }
            if (prec_yz92 == 6) {                         /* patch121a: additive carrier-row y/z line corrections */
                CarrierLine121(Z, V_krylov[j], U, data, 1);
                CarrierLine121(Z, V_krylov[j], U, data, 2);
            }
            if (gummel122) GummelSchur122(V_krylov[j], Z, U, data);   /* patch122b: Poisson-first 1-step Schur */
            if (sor_sweeps121 > 0) BlockSOR121(V_krylov[j], Z, U, data);   /* patch121b: light block SOR (patch122a full blocks) */
            if (prec_yz92 && prec_yz92 != 5 && prec_yz92 != 6) {   /* patch98/121: 5 and 6 are additive, handled above */
                if (pre_scratch92 == NULL) pre_scratch92 = (double *)malloc(TOTAL_DIM * sizeof(double));
                if (pre_scratch92 != NULL) {
                    PrecondLineYZ92(Z, pre_scratch92, U, data, 1, prec_yz92 >= 3 ? 1 : 0);   /* patch94: po flag = Poisson-row-only coupling */
                    if (prec_yz92 == 2 || prec_yz92 >= 4) PrecondLineYZ92(pre_scratch92, Z, U, data, 2, prec_yz92 >= 4 ? 1 : 0);
                    else memcpy(Z, pre_scratch92, TOTAL_DIM * sizeof(double));
                }
            }

        double zmax = 0.0;
#ifdef OMP
        #pragma omp parallel for reduction(max:zmax) schedule(static,64)
#endif
        for (size_t zz = 0; zz < TOTAL_DIM; zz++) if (fabs(Z[zz]) > zmax) zmax = fabs(Z[zz]);
        /* eps*Z の絶対大きさを epsilon*(||U||+1) に揃える = 教科書的なスカラー摂動長 */
        double eps_dir = (zmax > 1e-300) ? epsilon * (u_scale + 1.0) / zmax : epsilon;

        // JFNK 差分近似 W = J * Z = [F(U + eps*Z) - F(U)] / eps
#ifdef OMP //4
        #pragma omp parallel for schedule(static,64)
#endif
        for (size_t i = 0; i < TOTAL_DIM; i++) {
            U_perturbed[i] = U[i] + eps_dir * Z[i];

            // 境界点のプロテクト
            //size_t grid_idx = i % N3;
            //if (data->is_boundary[grid_idx]) {
            //    if (i < N3)         U_perturbed[i] = data->V_fixed[grid_idx];
            //    else if (i < 2*N3)  U_perturbed[i] = data->fn_fixed[grid_idx];
            //    else                U_perturbed[i] = data->fp_fixed[grid_idx];
            //}純粋に U_perturbed[i] = U[i] + eps_adaptive * Z[i]; だけにする ====== */
        }

        // 残差計算
        ComputeResidual_SG(U_perturbed, F_perturbed, data);

        // 差分商の計算
#ifdef OMP //5
        #pragma omp parallel for schedule(static,64)
#endif
        for (size_t i = 0; i < TOTAL_DIM; i++) {
            // 【修正】eps_adaptive がゼロ以下にならないよう防御ガードを追加
            W[i] = (F_perturbed[i] - F_current[i]) / eps_dir;
        }

        // グラムシュミット直交化（patch33: Arnoldi 1 段 = `#pragma omp parallel` 1 個に統合）
        //   従来は i ごとに内積 1 個 + axpy 1 個 = 2(j+1) 個の parallel for 領域を起動していた。
        //   per-thread 部分和は hpart[t*8]（64 バイトに pad して偽共有を回避）に置き、
        //   スレッド番号の昇順で合計するので patch32 とビット一致する。
        //   i 依存（次の内積は更新後の W を使う）は omp for 終端の barrier で守る。
#ifdef OMP
        /* [patch116b] hj_arr は JFNK_GMRES_ALLOC(mJFNK) が (mJFNK+1) 個確保したヒープ scratch。
         * 以前はここで `double hj_arr[1024]`（スタック固定長）としており、i は j (= 0..mJFNK-1)
         * まで進むため GMRES_M>1024 で範囲外書き込みになっていた (patch107 が 10..2000 を受理)。 */
        double *hj_arr = hj_scr116;
        double hpart[128 * 8];
        if (hj_arr == NULL) {
            printf(" [patch116] FATAL: the h_ij scratch is not allocated (JFNK_GMRES_ALLOC not run?) - abort\n");
            exit(EXIT_FAILURE);
        }
        #pragma omp parallel
        {
            const int myt = omp_get_thread_num();
            const int myp = (myt < 128) ? (myt * 8) : -1;
            /* [patch116c] 128 スロットは per-thread 部分和の枠。patch37 (NTHREADS) は 1..128 を
             * クランプして omp_set_num_threads() を呼ぶので、通常この警告には到達しない。
             * クランプを外すなら hpart/ipart/bpart/hnp/rp1/ep1/rp2/ep2 の枠も同時に広げる必要がある
             * (reduction(+:) へ書き換えると枠は不要になるが、合計順が実装依存になり past run と
             *  ビット一致しなくなる - 2026-12-31 の判断で現状は非採用)。 */
            if (myt == 0 && omp_get_num_threads() > 128)
                printf("patch33 WARNING: %d OMP threads > 128 slots; contributions beyond slot 127 are dropped\n",
                       omp_get_num_threads());
            #pragma omp for schedule(static)
            for (int tz0 = 0; tz0 < 128; tz0++) hpart[tz0 * 8] = 0.0;
            for (size_t i = 0; i <= (size_t)j; i++) {
                if (myp >= 0) hpart[myp] = 0.0;
                #pragma omp for schedule(static,64)
                for (size_t kk = 0; kk < TOTAL_DIM; kk++) {
                    if (myp >= 0) hpart[myp] += W[kk] * V_krylov[i][kk];
                }
                double h_ij = 0.0;
                for (int tz0 = 0; tz0 < 128; tz0++) h_ij += hpart[tz0 * 8];
                if (myt == 0) hj_arr[i] = h_ij;
                #pragma omp for schedule(static,64)
                for (size_t kk = 0; kk < TOTAL_DIM; kk++) {
                    W[kk] -= h_ij * V_krylov[i][kk];
                }
            }
        }
        for (size_t i = 0; i <= (size_t)j; i++) {
            H[i][j] = hj_arr[i];
            if (isnan(H[i][j]) || isinf(H[i][j])) {
                printf("NaN/Inf in h_ij: i=%zu j=%zu h_ij=%e ", i, j, H[i][j]);
            }
        }
#else
        for (size_t i = 0; i <= j; i++) {
            double h_ij = 0.0;
            for (size_t k = 0; k < TOTAL_DIM; k++) { h_ij += W[k] * V_krylov[i][k]; }
            if (isnan(h_ij) || isinf(h_ij)) {
                printf("NaN/Inf in h_ij: i=%zu j=%zu h_ij=%e ", i, j, h_ij);
            }
            H[i][j] = h_ij;
            for (size_t k = 0; k < TOTAL_DIM; k++) { W[k] -= h_ij * V_krylov[i][k]; }
        }
#endif
        /*
        for (size_t k = 0; k < TOTAL_DIM; k++) {
            if (isnan(W[k]) || isinf(W[k]) ||
                isnan(V_krylov[i][k]) || isinf(V_krylov[i][k])) {
                printf("bad entry at k=%zu: W=%e V=%e\n",
                    k, W[k], V_krylov[i][k]);
            break;
        }
        }*/


        double h_next = 0.0;
#ifdef OMP //8 here
        #ifdef OMP
        double hnp[128];
        { int tz0; for (tz0 = 0; tz0 < 128; tz0++) hnp[tz0] = 0.0; }
        #endif
        #pragma omp parallel for schedule(static,64)
#endif
        for (size_t k = 0; k < TOTAL_DIM; k++) {
            #ifdef OMP
            if (omp_get_thread_num() < 128) hnp[omp_get_thread_num()] += W[k] * W[k];
            #else
            h_next += W[k] * W[k];
            #endif
        }
        #ifdef OMP
        { int tz0; for (tz0 = 0; tz0 < 128; tz0++) h_next += hnp[tz0]; }
        #endif
        h_next = sqrt(h_next);
        H[j + 1][j] = h_next;

        /* patch95: a breakdown is DETECTED here but handled AFTER rotating column j.  The probe
         * gmres_break_probe proved break-before-rotation leaves an INCONSISTENT system (columns
         * 0..j-1 QR-ed, column j raw); its error scales with the whole column, not with h_next.
         * rotate-then-stop = probe mode 1 (exact happy breakdown -> exact iterate); a NaN/Inf
         * column is DROPPED (actual_m = j, K_j stays consistent = probe mode 2 semantics).
         * isinf(h_next) is now caught too (the old check was isnan only). */
        if (isnan(h_next) || isinf(h_next)) {
            actual_m = j;          /* drop the contaminated column */
            break;
        }
        int hard95 = (h_next <= 1e-14);
        if (!hard95) {
#ifdef OMP
            #pragma omp parallel for schedule(static,64)
#endif
            for (size_t k = 0; k < TOTAL_DIM; k++) {
                V_krylov[j + 1][k] = W[k] / h_next;
            }
        }

        // ギブンス回転による上三角化
        for (size_t i = 0; i < j; i++) {
            double temp = cos_g[i] * H[i][j] + sin_g[i] * H[i + 1][j];
            H[i + 1][j] = -sin_g[i] * H[i][j] + cos_g[i] * H[i + 1][j];
            H[i][j] = temp;
        }

        double h1 = H[j][j], h2 = H[j + 1][j];
        if (h2 == 0.0) {
            cos_g[j] = 1.0; sin_g[j] = 0.0;
        } else if (fabs(h2) > fabs(h1)) {
            double t = h1 / h2; double s = 1.0 / sqrt(1.0 + t*t);
            sin_g[j] = s; cos_g[j] = t * s;
        } else {
            double t = h2 / h1; double c = 1.0 / sqrt(1.0 + t*t);
            cos_g[j] = c; sin_g[j] = t * c;
        }

        H[j][j] = cos_g[j] * h1 + sin_g[j] * h2;
        H[j + 1][j] = 0.0;

        double g1 = g[j];
        g[j] = cos_g[j] * g1;
        g[j + 1] = -sin_g[j] * g1;

        if (hard95) {            /* patch95: rotate-then-stop (probe mode 1) */
            actual_m = j + 1;
            break;
        }
        if (fabs(g[j + 1]) < data->tol_krylov * beta) {   /* ★C: beta 基準の相対停止 */
            actual_m = j + 1;
            break;
        }
    }
    printf(" actual_m=%4d \n", actual_m);

    // 後退代入
    /* [patch124] actual_m は j==0 の NaN/Inf 列で 0 になりうる (patch95 の列破棄、2624 行)。
     * calloc(0) は NULL を返す実装があるため 1 本分だけ確保し、ループ側は actual_m==0 のまま
     * (1 本も参照しない) とする。これで size_t 引数が [1,m] に収まり
     * -Walloc-size-larger-than の誤検知 (size_t j -> int の符号変換経路を GCC が排除できない) も消える。
     * 数値挙動は不変: 後退代入と dU 合成のループ実行回数は前回と同一。 */
    if (actual_m < 0 || actual_m > m) {
        printf(" [patch124] actual_m=%d outside 0..%d -> clamped\n", actual_m, m);
        if (actual_m < 0) actual_m = 0; else actual_m = m;
    }
    double *y = (double*)calloc((size_t)(actual_m > 0 ? actual_m : 1), sizeof(double));
    if (y == NULL) {
        printf(" [patch124] calloc failed for the Krylov y vector (%d entries) - abort\n", actual_m);
        exit(EXIT_FAILURE);
    }
    for (int i = actual_m - 1; i >= 0; i--) {
        double sum = 0.0;
        for (size_t j = i + 1; j < (size_t)actual_m; j++){
            sum += H[i][j] * y[j];
        }
        // 【修正】ゼロ割防止ガード
        if( fabs(H[i][i]) < 1e-20){
            y[i] = 0.0;
        }else{
            y[i] = (g[i] - sum) / H[i][i];
        }
    }

    // 暫定修正量の計算
    double *dU_krylov = (double*)calloc(TOTAL_DIM, sizeof(double));
#ifdef OMP
    #pragma omp parallel for schedule(static,64)
#endif
    for (size_t i = 0; i < TOTAL_DIM; i++) {
        for (size_t j = 0; j < (size_t)actual_m; j++) {
            dU_krylov[i] += y[j] * V_krylov[j][i];
        }
    }

    // 右前処理の最終復元: dU = M^-1 * dU_krylov
    ApplyBlockDiagonalPreconditioner(dU_krylov, dU, U, data);

            if (prec_yz92 == 5 || prec_yz92 == 6) {       /* patch98: additive scalar Poisson-row corrections */
                ScalarVLine98(dU, dU_krylov, U, data, 1);
                ScalarVLine98(dU, dU_krylov, U, data, 2);
            }
            if (prec_yz92 == 6) {                         /* patch121a: additive carrier-row y/z line corrections */
                CarrierLine121(dU, dU_krylov, U, data, 1);
                CarrierLine121(dU, dU_krylov, U, data, 2);
            }
            if (gummel122) GummelSchur122(dU_krylov, dU, U, data);   /* patch122b */
            if (sor_sweeps121 > 0) BlockSOR121(dU_krylov, dU, U, data);   /* patch121b */
            if (prec_yz92 && prec_yz92 != 5 && prec_yz92 != 6) {   /* patch98/121: 5 and 6 are additive, handled above */
                if (pre_scratch92 == NULL) pre_scratch92 = (double *)malloc(TOTAL_DIM * sizeof(double));
                if (pre_scratch92 != NULL) {
                    PrecondLineYZ92(dU, pre_scratch92, U, data, 1, prec_yz92 >= 3 ? 1 : 0);   /* patch94: po flag = Poisson-row-only coupling */
                    if (prec_yz92 == 2 || prec_yz92 >= 4) PrecondLineYZ92(pre_scratch92, dU, U, data, 2, prec_yz92 >= 4 ? 1 : 0);
                    else memcpy(dU, pre_scratch92, TOTAL_DIM * sizeof(double));
                }
            }

    free(y);free(dU_krylov);
   diag_gmres_est62  = fabs(g[(size_t)actual_m]);   /* patch62: predicted residual of the Krylov solve */
   diag_gmres_beta62 = beta;                        /* patch62: ||F|| the Arnoldi process started from */
    return actual_m;
}


// --- 履歴数2のアンダーソン加速 ---
// --- 履歴数2のアンダーソン加速（修正版） ---
// dU: JFNK（GMRES）によって得られた最新のニュートン修正量
// U_hist, F_hist: 過去2回分の U と F を格納する2次元配列 (U_hist[0]が1日前, U_hist[1]が2日前)
// --- 履歴数2のアンダーソン加速（型修正版） ---
// 引数の U_hist と F_hist を「double **」型として正しく定義します


// --- メイン関数（テストデータの生成と非線形ループ） ---


