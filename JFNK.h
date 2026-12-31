#ifndef JFNK_H
#define JFNK_H

/* [patch110] NX/NY/NZ are now overridable from the command line (gcc -DNX=512) so a mesh study does not
 * have to edit this header.  Unset => the shipped 140/40/5, bit-identical to every previous build.
 * Every translation unit must be compiled with the SAME -D flags: patch83 aborts on a mixed-geometry build. */
#ifndef NX
#define NX (size_t)140
#endif
#ifndef NY
#define NY (size_t)40
#endif
#ifndef NZ
#define NZ (size_t)5
#endif
#define N3 (NX * NY * NZ)
#define TOTAL_DIM (3 * N3)
#define RES __restrict__

// 物理・数値条件の管理構造体
typedef struct AppData{
	int    lastResultLoaded;
	size_t nx, ny, nz;		//Wide Height Depth
    double dx, dy, dz;
    double gamma;         // ポアソン方程式の無次元電荷係数
    double tol_krylov;    // GMRESの許容残差
	double V_bias,V_start,V_end,V_step;
    double * RES doping;       // 各格子点の無次元化ドーピング
    int    * RES is_boundary;     // 境界フラグ (1:電極, 0:内部/絶縁)
    double * RES V_fixed;      // 固定電位
    double * RES fn_fixed;     // 固定電子準フェルミ電位
    double * RES fp_fixed;     // 固定正孔準フェルミ電位
    double * RES hx;   /* patch48a: x interval widths, hx[0..NX-2] */
    double * RES vol;  /* patch48a: x control-volume widths, vol[0..NX-1] */
} AppData;



// --- ユーティリティ関数 ---
size_t get_idx(size_t i, size_t j, size_t k);
void JFNK_GMRES_20_ALLOC( int m);
#define IDX(i,j,k) get_idx(i,j,k)

/* [patch116a] OMP は「コードが使うフラグ」で、OpenMP が実際に有効かとは別物だった。
 * JFNK.h が無条件に #define OMP していたため、-fopenmp なしでビルドすると
 *   ・#pragma omp はコンパイラに無視され（警告）、
 *   ・omp_get_thread_num()/omp_set_num_threads() の呼び出しだけ残る
 * という形でリンクエラーになった（= -fopenmp が暗黙必須なのにガードがそれを示さない）。
 * _OPENMP（コンパイラが -fopenmp 時に定義する）で包むことで、
 *   -fopenmp あり: 従来どおり OMP 定義 → 並列化・ビット一致で不変
 *   -fopenmp なし: OMP 未定義 → #else の直列経路で通る
 * とする。60 か所の #ifdef OMP は書き換えない（挙動がこれで正しくなる）。 */
#ifdef _OPENMP
 #define OMP
#endif

#endif /* JFNK_H */

// JFNK.h の末尾に追加（#define OMP の後）
/* patch48a: GRADED_X=2 parameters */
#define H_FINE_DEFAULT 0.025
#define W_CT_DEFAULT 0.05
#define W_JN_DEFAULT 0.10
#define RATIO_DEFAULT 1.35
