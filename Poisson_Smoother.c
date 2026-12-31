#include <stdio.h>
#include <OMP.h>

#include "exp.h"
#include "sub.h"
#include "JFNK.h"

/* [patch83] compile-time geometry tag from this translation unit's JFNK.h; checked by main() in JFNK4.c */
size_t tcad_tag_ps(void) { return ((size_t)NX << 40) | ((size_t)NY << 20) | (size_t)NZ; }

extern double * RES rho;//JFNK.c

void Poisson_Smoother( double * U, double * RES rho,
					   AppData *data,  int smooth_step);

// ---- Poisson 方程式ソルバ（FEM/FD どちらでも） ----

void solve_poisson(
    double *psi,        // 電位
    const double *rho,  // 右辺（-(n - p + Nd - Na)/eps）
    size_t Nx, size_t Ny, size_t Nz,
    double h,
    double omega,       // 緩和係数 (1.5?1.9)
    int max_iter,
    double tol          // 収束判定
) 
{
	size_t i,j,k,it;
	int color;
	size_t idx, idx_xp; 
    size_t idx_xm; 
    size_t idx_yp; 
    size_t idx_ym; 
    size_t idx_zp; 
    size_t idx_zm;
	double rhs;
	double psi_new	;
	
    for (it = 0; it < max_iter; ++it) {
        // color = 0 (赤), 1 (黒)
        for (color = 0; color < 2; ++color) {
#ifdef OMP
    #pragma omp parallel for collapse(3) schedule(static,64)
#endif 
            for ( k = 1; k < Nz-1; ++k)
            for ( j = 1; j < Ny-1; ++j)
            for ( i = 1; i < Nx-1; ++i) {
				// Dirichlet 面は更新しない
				if (i == 0 || i == Nx-1) continue;   
                // 赤黒判定
                if ( ( (i + j + k) & 1 ) != color ) continue;

				idx    = IDX(i,j,k);
                idx_xp = IDX(i+1,j,k);
				idx_xm = IDX(i-1,j,k);
                idx_yp = IDX(i,j+1,k);
                idx_ym = IDX(i,j-1,k);
                idx_zp = IDX(i,j,k+1);
                idx_zm = IDX(i,j,k-1);

                rhs = rho[idx]; // すでに -(n - p + Nd - Na)/eps

                psi_new =
                    ( psi[idx_xp] + psi[idx_xm]
                    + psi[idx_yp] + psi[idx_ym]
                    + psi[idx_zp] + psi[idx_zm]
                    - h*h*rhs ) / 6.0;

                // SOR 更新
                psi[idx] = psi[idx] + omega * (psi_new - psi[idx]);
            }
        }

        // 収束判定（簡易版：最大変化量を測るなら、別途 Δψ を記録）
        // ここでは割愛して、外側の Gummel で it と tol を管理してもいい
    }
}

/* ================================================================= *
 * 修正版：3次元非線形ポアソン方程式用 赤黒SOR（ガムメル・スムーサー）
 * ================================================================= */
void solve_nonlinear_poisson(
    double *U,          // フル解ベクトル [V, fn, fp]
    AppData *data,
    double omega,       // 安全のため 1.0 にしてください
    int max_iter
) 
{
    size_t i, j, k, it;
    int color;
    size_t Nx = NX; size_t Ny = NY; size_t Nz = NZ;
    double h  = data->dx;
    double h2 = h * h;
    double gamma = data->gamma;
    
    double *psi = U; // 電位ポインタ

    for (it = 0; it < (size_t)max_iter; ++it) {
	
        for (color = 0; color < 2; ++color) {	
#ifdef OMP
    #pragma omp parallel for collapse(3) schedule(static,64)
#endif 				
            for (k = 1; k < Nz - 1; ++k) {
                for (j = 1; j < Ny - 1; ++j) {  
				
                    for (i = 1; i < Nx - 1; ++i) {
                        
                        size_t idx = i + j * Nx + k * Nx * Ny;

                        // 境界（電極）は絶対に更新しない
                        if (data->is_boundary[idx]) continue;   
                        if (((i + j + k) & 1) != color) continue;

                        size_t idx_xp = idx + 1;
                        size_t idx_xm = idx - 1;
                        size_t idx_yp = idx + Nx;
                        size_t idx_ym = idx - Nx;
                        size_t idx_zp = idx + Nx * Ny;
                        size_t idx_zm = idx - Nx * Ny;

                        double V_curr  = psi[idx];
                        double fn_curr = U[idx + N3];
                        double fp_curr = U[idx + 2 * N3];

                        // 安全な指数関数で追従キャリアを計算
                        double n_i = safe_exp(V_curr - fn_curr);
                        double p_i = safe_exp(fp_curr - V_curr);

                        // 1. 周囲の電位の和
                        double laplacian_sum = psi[idx_xp] + psi[idx_xm]
                                             + psi[idx_yp] + psi[idx_ym]
                                             + psi[idx_zp] + psi[idx_zm];
                        
                        // 2. 電荷密度 (p - n + Doping)
                        double charge = p_i - n_i + data->doping[idx];

                        /* --------------------------------------------------- *
                         * 【符号修正版】非線形ニュートンSORの更新式
                         * 分母（中心係数）にプラス符号でキャリアの応答を足し算します。
                         * これにより、キャリア濃度が高いほど分母が「6.0」から
                         * 「7.0, 10.0, 100.0...」へと巨大化し、強力なブレーキになります。
                         * --------------------------------------------------- */
                        double denominator = 6.0 + h2 * gamma * (p_i + n_i);
                        
                        // 物理的に正しい新しい電位の予測値
                        double psi_new = (laplacian_sum + h2 * gamma * charge) / denominator;

                        // SOR 更新 (安全な緩和)
                        psi[idx] = V_curr + omega * (psi_new - V_curr);
                    }
                }
            }
        } // color
    } // it
}

	
/* ================================================================= *
 * 既存のラッパー関数を非線形用に差し替え
 * ================================================================= */
void Poisson_Smoother( double * U, double * RES rho,
					   AppData *data,  int smooth_step)
{
    // 非線形ポアソンを解くため、安全側に振って omega = 1.0 (Gauss-Seidel) から開始します。
    // 挙動が安定していれば 1.1 ? 1.2 程度まで上げても大丈夫です。
    double omega = 1.1; 
    
    if (smooth_step <= 0) return;

    solve_nonlinear_poisson(U, data, omega, smooth_step);
}


	
void Poisson_Smoother0( double * U, double * RES rho,
					   AppData *data,  int smooth_step)
{
	double *psi =U;        // 電位
    //const double *rho,  // 右辺（-(n - p + Nd - Na)/eps）
    size_t Nx = NX;
	size_t Ny = NY;
	size_t Nz =NZ;
    double h = data->dx;
    double omega = 1.82;       // 緩和係数 (1.5?1.9)
    int max_iter = smooth_step;
    double tol = 1e-3;         // 収束判定
	
	solve_poisson(
		psi,        // 電位
		rho,  // 右辺（-(n - p + Nd - Na)/eps）
		Nx, Ny, Nz,
		h,
		omega,       // 緩和係数 (1.5?1.9)
		max_iter,
		tol          // 収束判定
	);
}

//rho[idx] = data->gamma * (p_i - n_i + data->doping[idx]);
void calc_rhs( double * RES U, double *rhs_poisson, AppData *data,
			   size_t Nx,size_t Ny,size_t Nz,double gamma)
{
	size_t i,j,k,N, idx;
#ifdef OMP
 #pragma omp parallel for collapse(3) schedule(static,64)
#endif 
		for ( k = 0; k < Nz; ++k)
        for ( j = 0; j < Ny; ++j)
        for ( i = 0; i < Nx; ++i) {
            idx = IDX(i,j,k);
			double V_i  = U[idx];
            double fn_i = U[idx + N3];
            double fp_i = U[idx + 2 * N3];

            double n_i = safe_exp(V_i - fn_i);
            double p_i = safe_exp(fp_i - V_i);
            rhs_poisson[idx] = (p_i -n_i +data->doping[idx]) * gamma;
        }
}