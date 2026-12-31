/* JFNK4.c   2026/10/08 */
/* #JFNK.cpp 2026/09/03 18:50:39
// 10/2 1303 Gimini : anderson3 -> 5
    GOOGLE AI & JF2NRI
*/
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
//#include "MG.h"


/* C89規則：関数のプロトタイプ宣言（コードの最頭部に配置） */
//2026/09/05
void ComputeResidual_SG(double *U, double *F, AppData *data);
int JFNK_GMRES_20(int m, double *U, double *F, double *dU, AppData *data);

/* [patch125] 日本語 printf は UTF-8 でそのまま出力される (a.out 内に UTF-8 バイト列を確認済み)。
 * mingw/cmd のコンソールは code page 932 が既定なので、そのままでは表示が化ける。
 * SetConsoleOutputCP は kernel32 のエントリで、ファイルへリダイレクト時はコンソールハンドルが
 * 無く失敗するだけ (=ログのバイト列は不変、数値経路にも一切影響しない)。
 * windows.h は多数のマクロを持ち込むため、この 1 関数だけを宣言して使う。 */
#ifdef _WIN32
extern int __stdcall SetConsoleOutputCP(unsigned int uiOutputCP);
#define CP_UTF8_125 65001
#endif

void Export_Carrier_Densities(double *U, double V_bias, AppData *data,double nA);
double Calculate_Terminal_Current(double *U, AppData *data);
extern void Poisson_Smoother( double *U, double * RES rho,
						AppData *data, int smooth_step);
						
// Poisson_Smoother.c から提供される関数
extern void Poisson_Smoother(double *U, double *RES rho, AppData *data, int smooth_step);
extern void solve_nonlinear_poisson(double *U, AppData *data, double omega, int max_iter);
extern void calc_rhs(double *RES U, double *rhs_poisson, AppData *data, size_t Nx, size_t Ny, size_t Nz, double gamma);						
						
/* --- アンダーソン加速専用：一括確保ワークメモリ用のポインタ --- */
static double *and_G_curr = NULL;
static double **and_E = NULL;
static double *and_rhs = NULL;
static double *and_alpha = NULL;
static double **and_dF = NULL;
static double **and_dG = NULL;
						
						
						
						
						
						
// 内部用：小さなサイズ（最大mAndersonHist）の連立方程式を解くヘルパー関数
static int anderson_gauss_solver(double **A, double *b, double *x, int n) ;

						
extern void solve_nonlinear_poisson(
    double *U,          // フル解ベクトル [V, fn, fp]
    AppData *data,      // ドーピングや幾何学データ
    double omega,       // 緩和係数（非線形では 1.0 ? 1.2 あたりが安全）
    int max_iter
); 	

double * rho;
double * RES diagJ;


/* スイープ制御用の変数（C89規則：すべてブロックの先頭で宣言） */
/* --- バイアススイープの設定 --- */
static double V_start = 0.0; /* 開始電圧 */
static double V_end = 50.0;  /* 終了電圧 */
double V_step = 1.0;  /* 電圧ステップ 3だと６でだめ*/

static int mJFNK = 300;   /* [patch107] was `static const int mJFNK = 300;` (makefile L13 shows a long-standing
                           * attempt to set it as "set mJFNK=100", which never worked: it is a compile-time
                           * constant, not an env).  env GMRES_M now overrides it in main() BEFORE the single
                           * JFNK_GMRES_ALLOC(mJFNK) call.  Unset => 300, i.e. bit-identical to before.  The "//54" tail on this line is an older m value kept as history. */	// 

/* 修正前 */
// static const int mAndersonHist = 2;

/* 修正後: 3?5以上の任意の数に変更可能 */
static int mAndersonHist = 7;//5; //3 
static double AndersonClip = 10.0;
static double ExplosionRatio = 10.0; /* 残差が前反復比でこの倍以上に膨らんだら history reset */
static double HardCapK = 3.0;   /* patch17(a): hard bound of the log damping = HardCapK * limit */
static double *U_best_step = NULL;  /* patch18(i): U of the lowest residual seen inside the current bias step (rollback target) */
static double diag_gmres_est62 = 0.0;   /* patch62: |g[actual_m]| = GMRES predicted (estimated) residual */
static double diag_gmres_beta62 = 0.0;  /* patch62: beta = ||F|| at the start of the Arnoldi process */
static double diag_gmres_true62 = -1.0; /* patch62: true linear residual ||F + J dU|| (-1 = not measured) */
static int    diag_dat62 = -1;          /* patch62: DIAG_DAT env cache, -1 = not read yet */
static int    stepkeep63 = -1;          /* patch63: STEP_KEEP env cache, -1 = not read yet */
static int ramp_done = 0;             /* patch19(A): 1 = the initial linear ramp of fn/fp has already been applied */
/* [patch82] TauSRH is dimensionless: in the declared units (lu = 34.21 um, D0 = 19.0 cm^2/s) 1e6 = 0.62 s, i.e. SRH recombination is effectively neglected */
/* =====================================================================================
 * [patch82] UNIT SYSTEM OF THIS CODE (declared 2026-12-20; COMMENT ONLY, no behaviour change)
 *
 *   Potential      : phi is stored in units of Vt = 0.025852 V   (n = exp(V-fn), p = exp(fp-V))
 *   Concentration  : n, p and doping are in units of ni = 1e10 cm^-3   (DOPING=15000 -> 1.5e14 cm^-3)
 *                    OFFICIAL default since [patch90]: DOPING = 1.5e4 when the env is not set (the pre-2026-12-20 built-in was 1e3).
 *   Length         : one length unit lu is FIXED by the dimensionless Poisson row
 *                      laplacian + gamma*(p - n + doping) = 0        (gamma = 0.7, ComputeResidual_SG;
 *                                                                    L412 in the current file [patch105] - the old "L314" was stale)
 *                    compared with eps_si*lapla(Phi) = -q*(Nd + p - n),  Phi = Vt*phi, x = lu*xhat:
 *                      lu = sqrt(gamma*eps_si*Vt/(q*ni)) = 3.4206e-3 cm = 34.21 um
 *                      (= the intrinsic Debye length at ni divided by sqrt(gamma))
 *   Transport      : with the shipped code D_n = D_p = 1 (dimensionless), so mu_n = mu_p = D0/Vt.  [patch85] env D_RATIO
 *                    scales the hole flux (and the hole-row preconditioner) if a real D_p/D_n is wanted; D_RATIO = 1 by default.
 *   [patch105] device length: L = sum(hx) depends on NX and must NOT be taken from the old number in
 *              this block.  With the shipped NX=140 and the default uniform mesh (GRADED_X unset =>
 *              hx[m] = dx = 0.1 lu) the device is
 *                    L = (NX-1)*dx = 13.9 lu = 475.5 um
 *              The previous "3.9 lu = 133.4 um" was the NX=40 era (39*0.1 = 3.9) and understates L by
 *              3.6x for every NX=140 build.  Cross-section is unaffected by NX:
 *              A = NY*NZ*dy*dz = 2.0 lu^2 = 2.340e-5 cm^2 = 2340 um^2.
 *   Time           : lu^2/D0 = (3.4206e-3)^2/19.04 s = 6.15e-7 s   ->  TauSRH = 1e6 (dimensionless) = 0.62 s (SRH effectively off)
 *   Current        : printed I_physical = current_anode * 2.08674e-10 A.  With the units above this equals
 *                    q*ni*D0*A/lu  for D0 = 19.0 cm^2/s (mu0 = D0/Vt = 736 cm^2/Vs)  -> self-consistent.
 *                    Reading lu as 1 um instead would require D0 = 2540 cm^2/s (unphysical), so lu = 34.21 um is the
 *                    only consistent interpretation.  (Verified 2026-12-20; report section 61.)
 *   Current density: NOT printed by the code.  J = I_physical/A; for the converged 0.8014 V sweep (NX=144 graded,
 *                    RES_TGT=3): 13.57 Vt -> 9.75e-4 A/cm^2 ; 23.00 Vt -> 0.627 A/cm^2 ; 31.00 Vt -> 3.16 A/cm^2.
 *   [patch105] Those three numbers are NX=144 GRADED values and must not be compared with a uniform-mesh run.
 *              Measured on the shipped NX=140 UNIFORM mesh (DOPING=15000, 0 -> 50 Vt, 1367 accepted points,
 *              2026-12-30), with A = 2.340e-5 cm^2:
 *                    23.00 Vt -> IV col2 = 3.665e3  -> 7.65e-7 A -> J = 0.033 A/cm^2
 *                    31.00 Vt -> IV col2 = 1.5547e4 -> 3.24e-6 A -> J = 0.139 A/cm^2
 *                    50.00 Vt -> IV col2 = 6.7310e4 -> 1.40e-5 A -> J = 0.600 A/cm^2
 *              i.e. 23x below the graded reference at the same bias.  IV itself is dimensionless; only this
 *              division by A is the physical step.
 *   Electric field : NOT printed.  E[V/cm] = |dphi in volts| / (dx[lu] * 3.4206e-3).  Measured peaks (per-bias *_phi.bin
 *                    files are stored in VOLTS; last*.bin are dimensionless phi):
 *                      1.00 Vt -> 3.0e3 V/cm ; 13.57 Vt -> 1.3e3 ; 23.00 Vt -> 1.8e2 ; 31.00 Vt -> 7.1e1
 *                    => below the velocity-saturation (Esat ~ 1.1e4 V/cm) and avalanche (>2e5 V/cm) thresholds, and
 *                       self-heating gives dT ~ 3e-3 K, so the isothermal, field-independent-mobility model is consistent.
 *   [patch105] Same formula re-measured on NX=140 uniform from the *_phi.bin files (header = 3 size_t = 24 bytes,
 *              NO double N3 is written; the array starts at byte 24):
 *                    junction face i=69->70 : -777.5 V/cm at 0.00 Vt, -44.6 at 25.00, -17.7 at 43.90, -14.7 at 50.00
 *                    device max|E|          :  777.5 V/cm at 0.00 Vt (junction) but only 38.3 V/cm at i=132 at 50.00 Vt
 *              Above ~44 Vt the peak field is no longer at the junction but 8 nodes from the RIGHT contact
 *              (x = 13.2 lu = 451 um of the 475.5 um device): the high-bias branch is contact/volume dominated.
 *   Space charge   : W ~ sqrt(2*eps*Vbi/(q*N)) = 2.0 um = 0.059 lu ~ 2.4 mesh faces at H_FINE=0.025 -> the junction
 *                    region is only marginally resolved; refine H_FINE (<= 0.01) when the field profile matters.
 *   [patch105] On the shipped uniform mesh (dx = 0.1 lu) W = 0.059 lu is SUB-GRID, and this is measured, not
 *              estimated: 0.265957 V of the 0.4972 V built-in (53%) sits across the single face i=69->70, so one
 *              link carries a 3.0e4 carrier-density ratio (exp(10.28)).  The equations are equilibrium-consistent
 *              (B(-x) = exp(x)B(x) makes the SG flux vanish identically at flat fn/fp; verified numerically:
 *              IV(0.00) = 0.000000 exactly, max|n*p-1| = 1.20e-10 over all 28000 nodes), so the cost is not a
 *              formulation error - it is conditioning.  With recombination effectively off (TauSRH = 1e6 = 0.62 s)
 *              and a 475 um quasi-neutral bulk, that one unresolved face is what drives GMRES to m = 300.
 * ===================================================================================== */
static double TauSRH = 1e6;   /* 1e4 だと空乏域の熱生成(Σ(np-1)/tau ~ 7.7e-3)が輸送電流を隠す */
static size_t Max_iter = 500;

static double vstep0_93 = 1.0;      /* patch93: env VSTEP0 = the first bias step.  The shipped value is 1.0 Vt,
                                     * which at the official |N|/ni = 1.5e4 fails repeatedly at the very first step
                                     * (12/20: NX=40 uniform stalled after 0.00 Vt, NX=40 graded crawled to V_step
                                     * 0.03; restarting helped only because patch39 starts at lastV + 0.1).
                                     * Recommended for production sweeps: VSTEP0=0.1. */
static int    iter0_backoff93 = 0;  /* patch93: env ITER0_BACKOFF=1 -> when the ITER-0 line search finds no descent
                                     * direction, skip the same-bias retries (they cannot repair the direction) and go
                                     * straight to halving V_step / re-approach.  Default 0 = shipped behaviour. */
static int    rewind_clamp93 = 1;   /* patch93: the patch23 legacy hop (RETRY_MODE=0) had NO V_end check, so a failing
                                     * sweep drifted to 92 Vt with V_END=1 and never terminated (measured 12/20 13:0x).
                                     * Default 1 = stop the sweep; 0 restores the old (broken) behaviour. */
static int    graded_strict93 = 0;  /* patch93: env GRADED_STRICT=1 -> REFUSE a GRADED_X=2 profile whose bulk
                                     * face H_COARSE exceeds 1.5*dx instead of only warning.  Measured 12/20 13:2x:
                                     * NX=40 + H_FINE=0.025 gives H_COARSE=0.2459 = 2.5x dx and stalled at 1.55 Vt.
                                     * Default 0 = warn only (the warning itself is the patch93 guard above). */
static double ew_retry95  = 1e-7;   /* patch95: env EW_RETRY_TOL - same-bias retry inner tol (patch55 fixed it at 1e-7) */
static double ew_etamin95 = 1e-5;   /* patch95: env EW_ETAMIN - adaptive forcing-term floor (was fixed 1e-5) */
static double ew_etamax95 = 1e-2;   /* patch95: env EW_ETAMAX - ceiling (was fixed 1e-2; also used at iter 0) */
static double ew_gamma95  = 1.0;    /* patch95: env EW_GAMMA  - classical EW: eta_k = gamma*|F_k|/|F_{k-1}| (mode 3) */
static double prev_res95  = 0.0;    /* patch95: previous Newton max_res in this bias chain (mode 3) */
static double vstep_grow96 = 1.0;    /* patch96: env VSTEP_GROW - multiply V_step after each ACCEPTED bias point (1.0 = off, shipped behaviour) */
static double vstep_max96  = 1.0;    /* patch96: env VSTEP_MAX  - ceiling for the grown step (recipe: 0.2) */
static int    and_delay97  = 0;    /* patch97: env AND_DELAY - suppress Anderson for iter <= delay after each bias switch */

static int    prec_yz92 = 0;        /* patch92: env PREC_YZ = 1 add a y-line sweep after the x-sweep,
                                     * 2 also a z-line sweep (product preconditioner M^-1 = Mz^-1 My^-1 Mx^-1).
                                     * Default 0 = the shipped x-line block tridiagonal only.
                                     * Rationale (report section 70/72): the fine-mesh wall is the inner linear solve
                                     * (true residual stalls at 1e-2..1e-1), not the starting state, so coupling the
                                     * transport direction that actually carries the y/z current is the lever left. */
static double *pre_scratch92 = NULL;

static int    true_res87 = 0;       /* patch87: env TRUE_RES = max extra GMRES restarts driven by the MEASURED
                                     * true linear residual ||F + J dU||.  0 = off = shipped behaviour.
                                     * Rationale (report sections 65.5 / 67 / 68): the Arnoldi estimate |g[m+1]|
                                     * is optimistic by 5-7 orders, so GMRES can stop while the true residual is
                                     * O(1); the Newton direction is then not a descent direction
                                     * ("no descent at ITER 0"), which is what stalls the fine meshes ~10 Vt. */
static double *r_scratch87 = NULL, *y_scratch87 = NULL, *du_scratch87 = NULL;
static long     dg_restarts87 = 0;

static double i_scale89 = 2.08674e-10;   /* patch89: physical current per unit of the dimensionless current [A]
                                          * (env I_SCALE). Default = the shipped De Mari factor 2.08674e-10 A,
                                          * which is self-consistent with the declared units (report section 61:
                                          * lu = 34.21 um, A = 2.340e-5 cm^2, D0 = 19.04 cm^2/s).
                                          * With those constants: I_scale = q*ni*D0*A/lu. For D0 = 36 cm^2/s it is
                                          * 3.945e-10 A. The fit of a measured IV may move D0, and this knob carries
                                          * that choice without touching the solution (the equations are dimensionless). */

static double d_ratio85 = 1.0;    /* patch85: D_p/D_n (env D_RATIO). Default 1.0 = the transport model exactly as shipped
                                   * (electrons and holes both use D = 1 dimensionless).  gamma in the Poisson row is a
                                   * DIFFERENT quantity (it sets the length unit, see the [patch82] block) - the two roles
                                   * are now separated.  When D_RATIO != 1 the hole flux and the hole-row preconditioner
                                   * entries are scaled consistently; the FD Jacobian is automatically consistent. */

static double r_series84 = 0.0;   /* patch84: external series resistance in ohms (env R_SERIES, default 0 = off/neutral).
                                   * The electrode bias becomes V_bias - I(prev accepted point)*R_SERIES, both electrodes
                                   * referenced to the cathode, i.e. the whole ohmic drop is taken at the anode.
                                   * With the declared units (report section 61) 1 length unit = 34.21 um and A = 2.34e-5 cm^2,
                                   * so for the 0.8014 V sweep (I = 7.39e-5 A) R_SERIES = 1e3 ohm takes 0.074 V out of the device. */
static double last_Iamp84 = 0.0;  /* patch84: physical current [A] of the last accepted bias point */

/* [patch83] geometry tags of the auxiliary translation units (sub.c, Poisson_Smoother.c) */
extern size_t tcad_tag_sub(void);
extern size_t tcad_tag_ps(void);
static size_t tag_geom83 = 0;
static double res_tgt80 = 1.0;    /* patch80: multiplier on the absolute convergence target (env RES_TGT). Validated: NX=144 graded reaches 31.00 Vt (0.801 V) with RES_TGT=3 (IV unchanged to 1.2e-7 vs 1e-5, mesh-refined agrees to 2.8e-4) */
static int    res_acc81 = 0;        /* patch81: also measure the residual of the ACCEPTED state (env RES_ACC) */
static double dg_resacc81 = 0.0;    /* patch81: max|F| of the accepted state, Dirichlet rows excluded */
static int    srh_sign73 = 1;     /* patch73: 1 = carrier rows use div Phi + R = 0 (recombination sink, physically correct). SRH_SIGN=0 restores the legacy sign */
static int    and_hist73 = -1;    /* patch73: env AND_HIST override of mAndersonHist (0..8); -1 = keep the default */
static int    cur_fix72 = 1;      /* patch72: 1 = terminal current uses 1/hx[0] (mesh independent). CUR_FIX=0 restores legacy 1/hx[0]^2 */
static int    prec_offdiag54 = 0;   /* patch54: 0 = carrier rows keep dF/dV = 0, 1 = full SG potential coupling */
static int    ew_krylov55 = 0;      /* patch55: 0 = fixed tol_krylov (previous behaviour), 1 = Eisenstat-Walker forcing term */
/* [patch112] TOL_KRYLOV - the inner (Krylov) stop was a compile-time constant.  Measured on the shipped
 * 0 -> 50 Vt sweep (1367 accepted points): gmres_est/gmres_beta exceeded 1e-4 at 625 of them (46%),
 * up to 3.6e-2, so the linear solve - not the physics - is what limits a graded mesh.  env TOL_KRYLOV
 * scales the WHOLE inner-tolerance ladder by the shipped ratios (initial solve and main loop 0.1x =
 * 1e-5, patch23 same-bias retry 1e-3x = 1e-7), so a run can move the linear accuracy without changing
 * the relative behaviour every previous patch was tuned against.  Range 1e-12..1e-1; unset = 1e-4. */
static double tol_krylov112 = 1e-4;
static int    damp_mode56 = 0;      /* patch56: 0 = per-component clipping (previous), 1 = one global factor, direction kept */
/* [patch126a] Bank-Rose damping (semiconductor-TCAD de-facto): one global
 *   alpha = 1 / (1 + K * rho),  rho = max_nodes max(|dV|/V_limit, |dfn|/N_limit, |dfp|/P_limit)
 * i.e. the update is scaled by a smooth function of its size MEASURED IN THE LIMIT UNITS, so the
 * direction of the Newton correction is preserved (as in DAMP_MODE=1) but the compression is
 * gentler than (1+ln r)/r for moderate r.  damp_mode56 == 2 selects it.  BR_K = K (default 1).
 * [patch126b] non-monotone line search: LS_MODE=1 accepts a trial while
 *   merit_try <= merit_best * (1 + LS_TOL)  instead of requiring a strict decrease, and
 *   LS_RESET=1 restarts every Newton iteration's search from s=1 (the Bank-Rose alpha already
 *   bounds the step).  Defaults LS_MODE=0 / LS_TOL=0 / LS_RESET=0 = shipped behaviour. */
static double br_k126    = 1.0;
static int    ls_mode126 = 0;
static double ls_tol126  = 0.0;
static int    ls_reset126 = 0;
static int    br_applies126 = 0;   /* diagnostics: how often the Bank-Rose factor bit */
static int    row_eq51 = 0;   /* patch51: 0 = as before, 1 = divide the carrier rows by (1+n) / (1+p) */
#define NX_MAX_PRECOND 512    /* patch53: block-preconditioner scratch size, i.e. the NX ceiling with it ON.
                               * [patch108] raised 256 -> 512: above this ceiling the x-line block
                               * preconditioner is silently DISABLED (L818), which is the real obstacle to a
                               * fine / graded mesh, not memory.  Thread stack cost = 4*[n][3][3] doubles
                               * ~= 288 bytes/node => 512 nodes = 147 KB per OpenMP thread. */
static size_t nl_retries = 0;   /* patch23: same-bias retries after a failed Newton step */
static const double MAXRES = 1e-3;

// --- シミュレーションサイズと定数の定義 ---
 // 3次元インデックスの変換
 
inline size_t get_idx(size_t i, size_t j, size_t k) {
  /* 範囲外は (size_t)-1 を返す。呼び出し側は n_idx != (size_t)-1 で絶縁外壁扱いにする。
     size_t のまま i-1 などを渡すと、折り返して「存在する別の番号」になり静かに誤参照するため必須。 */
  if (i >= NX || j >= NY || k >= NZ) return (size_t)-1;
    return( i + j * NX + k * NX * NY);
}

//#define get_idx(i, j, k)    ( i + j * NX + k * NX * NY)

inline void idxTo_ijk( size_t idx, size_t *i, size_t *j, size_t *k,
						size_t nx, size_t ny, size_t nz)
{
	*k = idx /( nx*ny);
	*j = ( idx - *k*(nx*ny)) /nx;
	*i = idx -*k*(nx*ny) - *j*nx;
	
}

const double Vt = 0.025852;


 /* ================================================================= *
 * 1. 陽極界面(X=0とX=1の間)を通過する総端子電流を計算する関数
 * ================================================================= */
/* ================================================================= *
 * 修正版：素子中央の断面（PN接合面）を通過する総電流を計算する関数
 * ================================================================= */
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

// --- 物理残差関数の計算 (ポアソン & SG連続式) ---
// --- 物理残差関数の計算 (ポアソン & SG連続式：完全復元版) ---

/* [patch113] forward declarations.  ComputeResidual_SG is earlier in this file than the patch113
 * block that holds the algebra (and the measured B/C/D comparison) plus BuildFaceCorr113, so the
 * four statics and the helper prototype are declared here and defined there. */
static int     hx_corr113 = 0;
static int    *fn_nd113   = NULL;
static double *fn_w113    = NULL;
static double *fc_c113    = NULL;
static double T3node113(size_t i, const double * RES U, size_t j, size_t k);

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
static int Inv3x3_local(double m[3][3], double inv[3][3])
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
static double dBernoulli(double x)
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
static int    res_norm101 = 0;
static int    res_norm_set111 = 0;   /* [patch111] 1 = RES_NORM was set explicitly in the environment */
/* [patch111] mesh grading strength actually built:
 *   mesh_hratio111 = max(hx)/min(hx) over the x profile (1.0 = uniform), mesh_sref111 = the row-sum of
 *   patch101 evaluated at the COARSEST face, used only to report what the normalised target means in
 *   absolute (legacy) units.  Both are written by init_data() after the GRADED_X profile is chosen, so a
 *   refused GRADED_X request (which silently keeps the uniform mesh) is measured, not assumed. */
static double mesh_hratio111 = 1.0;
static double mesh_sref111   = 1.0;
static double RowScale101(size_t i, AppData *data)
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

static double T3node113(size_t i, const double * RES U, size_t j, size_t k)
{
    const double *w113 = fn_w113 + 5*i;
    const int    *n113 = fn_nd113 + 5*i;
    double s113 = 0.0;
    int a113;
    for (a113 = 0; a113 < 5; a113++) s113 += w113[a113] * U[ get_idx((size_t)n113[a113], j, k) ];
    return s113;
}

static void BuildFaceCorr113(AppData *data)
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
static void PrecondLineYZ92(double * RES w, double *v, double * RES U, AppData *data, int dir, int po94)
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
static int     yline_cache123 = 0;
static double *yl_dg123[2] = { NULL, NULL }, *yl_up123[2] = { NULL, NULL }, *yl_t123[2] = { NULL, NULL };
static int    *yl_idx123[2] = { NULL, NULL }, *yl_cnt123[2] = { NULL, NULL };
static size_t  yl_lines123[2] = { 0, 0 }, yl_len123[2] = { 0, 0 };
static int     yl_valid123[2] = { 0, 0 };
static int     yl_builds123 = 0, yl_applies123 = 0;

static void YLine_Apply123(double * RES v, double * RES w, AppData *data, int dir);   /* [patch123b] */

static void ScalarVLine98(double * RES v, double * RES w, double * RES U, AppData *data, int dir)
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
static void YLine_Free123(void)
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

static int YLine_Alloc123(void)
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

static void YLine_Factors123(double * RES U, AppData *data, int dir)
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

static void YLine_Apply123(double * RES v, double * RES w, AppData *data, int dir)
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
static double line_w121 = 1.0;     /* patch121a: weight of the added carrier-line corrections */
static int    sor_sweeps121 = 0;   /* patch121b: SOR_SWEEPS (0 = off, default) */
static double sor_omega121  = 1.0; /* patch121b: SOR_OMEGA  (clamped 0.05..1.95) */

static void CarrierLine121(double * RES v, double * RES w, double * RES U, AppData *data, int dir)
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
static int     sor_order121 = 0;   /* patch121d: SOR_ORDER (0 red-black, 1 wavefront) */
static int     sor_fullblock121 = 0;   /* patch122a: SOR_FULLBLOCK - include A[1][0], A[2][0] (gauge dF_{n,p}/dV_j) in the sweep */
static int     gummel122 = 0;          /* patch122b: GUMMEL122 - Poisson-first one-step Schur correction of the carrier rhs */
static double  gs_weight122 = 1.0;     /* patch122b: GS_WEIGHT damping of that correction */
static double *sor_c121  = NULL;   /* 18 per node: 6 faces x {A[0][0], A[1][1], A[2][2]} off-diagonal blocks */
static double *sor_a121  = NULL;   /*  9 per node: diagonal 3x3 block, row-major */
static double *sor_ai121 = NULL;   /*  9 per node: its inverse (identity when the inverse fails) */
static size_t  sor_n121  = 0;

/* built once per JFNK_GMRES_20 call (U is frozen for the whole Arnoldi loop) */
static void SOR_Cache121(double * RES U, AppData *data)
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

static void BlockSOR121(double * RES w, double *v, double * RES U, AppData *data)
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
static void GummelSchur122(double * RES w, double *v, double * RES U, AppData *data)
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
static int     xline_cache123 = 0;
static double *xc_ai123 = NULL, *xc_bb123 = NULL, *xc_e123 = NULL;
static int    *xc_idx123 = NULL, *xc_cnt123 = NULL;
static double *xc_u123 = NULL;          /* mode 2: fingerprint copy of U */
static size_t  xc_n123 = 0;             /* nodes covered by the allocation */
static int     xc_valid123 = 0;
static int     xc_rebuilds123 = 0, xc_applies123 = 0;   /* hit-rate diagnostics */

static void XLine_Free123(void)
{
    free(xc_ai123); xc_ai123 = NULL;
    free(xc_bb123); xc_bb123 = NULL;
    free(xc_e123);  xc_e123  = NULL;
    free(xc_idx123); xc_idx123 = NULL;
    free(xc_cnt123); xc_cnt123 = NULL;
    free(xc_u123);   xc_u123   = NULL;
    xc_n123 = 0; xc_valid123 = 0;
}

static int XLine_Alloc123(void)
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
static void XLine_Factors123(double * RES U, AppData *data)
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
static void XLine_Apply123(double * RES w, double *v, AppData *data)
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
static double TrueLinearResidual87(double *U, double *F_cur, double *dU, AppData *data, double *rout)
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


void init_data( AppData *data)
{
    /* 1. 幾何学条件と物理係数の初期設定 */
    data->dx = 0.1; data->dy = 0.1; data->dz = 0.1;
    {   /* [patch108] DEVICE_L = the device length in lu, so that NX becomes a RESOLUTION knob.
         * Until now the geometry was defined by NX*dx: with dx hardcoded to 0.1, raising NX from 140 to
         * 420 lengthened the device from 13.9 lu (475.5 um) to 41.9 lu (1433 um) instead of refining it -
         * a graded mesh then has nothing to gain, because the fine faces have to be paid for by making
         * the bulk coarser at fixed NX (patch93's H_COARSE warning is exactly this effect).
         * Unset => dx stays 0.1, i.e. bit-identical to every previous run. */
        const char *e108 = getenv("DEVICE_L");
        if (e108 != NULL) { double vL = strtod(e108, NULL);
            /* [patch110] the patch108 gate demanded vL >= (NX-1)*0.1, so DEVICE_L could only LENGTHEN the
             * device: the NX=420 smoke run asked for L=13.9 lu, was refused ("out of 41.9000..1000 lu"),
             * kept dx=0.1 and became a 41.9 lu = 1433 um device.  That is the opposite of a mesh study.
             * Any L in 0.1..1000 lu is now accepted and dx = L/(NX-1); a lengthened device is WARNING,
             * a refined one is reported as a resolution gain.  Unset => dx = 0.1, bit-identical. */
            if (vL >= 0.1 && vL <= 1000.0) {
                data->dx = vL / (double)(NX - 1);
                if (data->dx > 0.1)
                    printf(" [patch110] NOTE: DEVICE_L=%.4f lu at NX=%d gives dx=%.6f > the shipped 0.1 -"
                           " the device got LONGER, not finer. Raise NX to refine at fixed L.\n",
                           vL, (int)NX, data->dx);
                else if (data->dx < 0.1)
                    printf(" [patch110] REFINED at FIXED L=%.4f lu: dx=%.6f lu = %.3f um  (%.1fx finer than"
                           " the shipped dx=0.100000 at the same device)\n",
                           vL, data->dx, data->dx*34.206, 0.1/data->dx);
            }
            else printf(" [patch108] DEVICE_L='%s' out of 0.1..1000 lu; keeping dx=%.6f\n", e108, data->dx); }
        printf(" [patch108] geometry: NX=%d  dx=%.6f lu  L=(NX-1)*dx=%.4f lu = %.1f um   (DEVICE_L %s;"
               "  dy=dz=0.1, A=%.4e cm^2 unchanged)\n",
               (int)NX, data->dx, data->dx*(NX-1), data->dx*(NX-1)*34.206,
               e108 ? "set" : "unset = legacy 0.1 per face", (double)(NY*NZ) * data->dy * data->dz * (3.4206e-3*3.4206e-3));
    }
    data->gamma = 0.7; // 0.5;
    { const char *e112 = getenv("TOL_KRYLOV");                 /* [patch112] */
      if (e112 != NULL) {
          double v112 = strtod(e112, NULL);
          if (v112 >= 1e-12 && v112 <= 1e-1) tol_krylov112 = v112;
          else printf(" [patch112] TOL_KRYLOV=%s is outside [1e-12,1e-1]; shipped 1e-4 kept\n", e112);
      }
      printf(" [patch112] TOL_KRYLOV = %.3g (GMRES inner stop = TOL_KRYLOV*beta; shipped 1e-4). The sweep-time"
             " ladder keeps the shipped ratios: 0.1x at the initial and main solves, 1e-3x at the patch23 retry.\n",
             tol_krylov112); }
    data->tol_krylov = tol_krylov112;   /* [patch105] this value IS used (GMRES stops at |g[j+1]| < tol_krylov*beta,
                                * L1578) - it is only unused inside sub.c's saveDat, which was misread earlier.
                                * Measured on the 0 -> 50 Vt sweep (1367 accepted points): the LAST Arnoldi call of
                                * a point ended ABOVE this relative tolerance at 625 points (46%), gmres_est/beta
                                * up to 3.6e-2; at 50.00 Vt it is 3.1e-3, i.e. 31x above target with all 300 Krylov
                                * vectors consumed, and gmres_true stayed -1 at every point (TRUE_RES unset). */

    /* メモリ領域の一括確保 */
	data->doping      = Falloc(N3);
    
    data->is_boundary = (int*)   calloc(N3, sizeof(int));
    data->V_fixed     = Falloc(N3);
    data->fn_fixed    = Falloc(N3);
    data->fp_fixed    = Falloc(N3);

    /* patch48a: non-uniform x mesh (finite volume).  hx[m] = width of interval
       (m,m+1); vol[m] = control-volume width at node m.  GRADED_X=0 (default)
       sets every hx[m] = dx, so vol[m] = 0.5*(dx+dx) = dx exactly and every
       coefficient reduces bitwise to the uniform values (IV must stay identical).
       GRADED_X=1 / 3 reproduce the 20261209 _graded study (junction band halved /
       two-level).  NOTE: refining shortens the device (sum(hx) < (NX-1)*dx) - the
       length-preserving 3-region profile is patch48c. */
    {
        int graded_x = 0;
        const char *gx_env = getenv("GRADED_X");
        size_t m; int jm = (int)(NX/2) - 1; double len48 = 0.0;
        /* patch48c: GRADED_X=2 profile parameters */
        double h_fine48 = 0.025, w_ct48 = 0.05, w_jn48 = 0.10, ratio48 = 1.35;
        { const char *e;
          if ((e = getenv("H_FINE")))  { double v = strtod(e, NULL); if (v > 1e-6 && v < data->dx) h_fine48 = v; }
          if ((e = getenv("W_CT")))    { double v = strtod(e, NULL); if (v >= 0.0)                w_ct48  = v; }
          if ((e = getenv("W_JN")))    { double v = strtod(e, NULL); if (v >= 0.0)                w_jn48  = v; }
          if ((e = getenv("RATIO")))   { double v = strtod(e, NULL); if (v > 1.0 && v <= 2.0)     ratio48 = v; }
        }
        if (gx_env) graded_x = atoi(gx_env);
        if (graded_x < 0 || graded_x > 4) { printf(" [patch48a] GRADED_X is not 0..4; using 0\n"); graded_x = 0; }
        data->hx  = Falloc(NX);
        data->vol = Falloc(NX);
        /* [patch119a] Falloc = _mm_malloc (sub.c:22) and does NOT zero.  Every mesh path - uniform and
         * GRADED_X=1..4 - writes only hx[0..NX-2], so hx[NX-1] stayed uninitialised garbage.  No code
         * reads it today (RowScale101 / patch92 / patch98 clamp the x index to NX-2, and vol[NX-1] uses
         * hx[NX-2]), so this is latent - but making it defined costs one line instead of relying on
         * every future reader to clamp.  Behaviour of all meshes is unchanged. */
        for (m = 0; m < NX; m++) data->hx[m] = 0.0;
        for (m = 0; m + 1 < NX; m++) data->hx[m] = data->dx;
        if (graded_x == 1) {
            for (m = (size_t)(jm-6); m <= (size_t)(jm+6) && m + 1 < NX; m++) data->hx[m] = 0.5*data->dx;
        } else if (graded_x == 2) {
            /* patch48c: three-region profile, device length preserved exactly.
               segments: nct | k | nb1 | k | 2*njn | k | nb2 | k | nct = NX-1
               k is taken from the UNIFORM spacing (stable); H_COARSE then follows
               from sum(hx) = (NX-1)*dx.  Four ramps, so the length equation carries
               4*ramp (a factor-2 slip here was caught by the smoke test). */
            int nct = (int)ceil(w_ct48 / h_fine48);
            int njn = (int)ceil(w_jn48 / h_fine48);
            int nint = (int)NX - 1, nbulk = 0, k48 = 1, it48, sgn, ok48 = 0;
            double L48 = (double)nint * data->dx, hc48 = data->dx, ramp48, top48, sum48;
            if (nct < 1) nct = 1;
            if (njn < 1) njn = 1;
            for (it48 = 0; it48 < 10; it48++) {
                k48 = (int)floor(log(data->dx / h_fine48) / log(ratio48));
                if (k48 < 1) k48 = 1;
                if (k48 > 12) k48 = 12;
                nbulk = nint - 2*nct - 2*njn - 4*k48;
                if (nbulk < 4) {                      /* too little room: give up fine width first */
                    if      (njn > 1)      njn = (njn + 1) / 2;
                    else if (nct > 1)      nct = (nct + 1) / 2;
                    else if (k48 > 1)      { k48 = k48 / 2; nbulk = nint - 2*nct - 2*njn - 4*k48; }
                    else break;
                    continue;
                }
                ramp48 = 0.0;
                for (sgn = 1; sgn <= k48; sgn++) ramp48 += h_fine48 * pow(ratio48, (double)sgn);
                hc48 = (L48 - 2.0*(double)(nct + njn) * h_fine48 - 4.0 * ramp48) / (double)nbulk;
                top48 = h_fine48 * pow(ratio48, (double)k48);
                if (hc48 <= 0.0) { if (njn > 1) njn = (njn + 1) / 2; else if (nct > 1) nct = (nct + 1) / 2; else break; continue; }
                if (top48 > 1.6 * hc48 && k48 > 1) { k48--; continue; }   /* ramp overshoots the bulk */
                ok48 = 1;
                break;
            }
            if (!ok48 || nbulk < 4) {
                printf(" [patch48c] GRADED_X=2 INFEASIBLE at NX=%d (bulk=%d, nct=%d njn=%d k=%d) -> UNIFORM kept\n",
                       (int)NX, nbulk, nct, njn, k48);
            } else if (graded_strict93 && hc48 > 1.5 * data->dx) {   /* patch93: refuse, not just warn (env GRADED_STRICT=1) */
                printf(" [patch93] GRADED_STRICT=1: GRADED_X=2 refused at NX=%d (H_COARSE=%.6f = %.1fx the nominal dx=%.6f) -> UNIFORM kept\n",
                       (int)NX, hc48, hc48/data->dx, data->dx);
            } else {
                size_t p = 0;
                for (sgn = 0; sgn < nct; sgn++)          data->hx[p++] = h_fine48;
                for (sgn = 1; sgn <= k48; sgn++)         data->hx[p++] = h_fine48 * pow(ratio48, (double)sgn);
                for (sgn = 0; sgn < nbulk/2; sgn++)      data->hx[p++] = hc48;
                for (sgn = k48; sgn >= 1; sgn--)         data->hx[p++] = h_fine48 * pow(ratio48, (double)sgn);
                for (sgn = 0; sgn < 2*njn; sgn++)        data->hx[p++] = h_fine48;
                for (sgn = 1; sgn <= k48; sgn++)         data->hx[p++] = h_fine48 * pow(ratio48, (double)sgn);
                for (sgn = 0; sgn < nbulk - nbulk/2; sgn++) data->hx[p++] = hc48;
                for (sgn = k48; sgn >= 1; sgn--)         data->hx[p++] = h_fine48 * pow(ratio48, (double)sgn);
                for (sgn = 0; sgn < nct; sgn++)          data->hx[p++] = h_fine48;
                if ((int)p != nint) { printf(" [patch48c] SEGMENT COUNT %d != NX-1=%d -> UNIFORM kept\n", (int)p, nint); }
                else {
                    sum48 = 0.0;
                    for (m = 0; m + 1 < NX; m++) sum48 += data->hx[m];
                    if (fabs(sum48 - L48) > 1e-9 * L48)
                        printf(" [patch48c] LENGTH NOT SAVED: sum=%.9f nominal=%.9f\n", sum48, L48);
                    printf(" [patch48c] GRADED_X=2  NX=%d nct=%d njn=%d k=%d nbulk=%d  H_FINE=%.6f H_COARSE=%.6f RATIO=%.3f  ramps=%d\n",
                           (int)NX, nct, njn, k48, nbulk, h_fine48, hc48, ratio48, 4);
                if (hc48 > 1.5 * data->dx)   /* patch93: grading at a small NX produces a bulk face far coarser than the
                                              * nominal spacing, which is what broke the NX=40 + GRADED_X=2 run at 1.55 Vt */
                    printf(" [patch93] WARNING: GRADED_X=2 at NX=%d gives H_COARSE=%.4f = %.1fx the nominal dx=%.4f (nbulk=%d)."
                           "  For a graded mesh use NX>=100; with NX=40 prefer GRADED_X=0.\n",
                           (int)NX, hc48, hc48/data->dx, data->dx, nbulk);
                 if (ew_krylov55)   /* [patch100] report sec 89.2 #1: this recipe env interacts with a graded mesh.
                                     * Behaviour is NOT changed; the warning only tells the user what the measurements showed. */
                     printf(" [patch100] WARNING: GRADED_X=2 (NX=%d, H_COARSE=%.4f) together with EW_KRYLOV=%d is a known-bad"
                            " combination: the NX=144 graded recipe with EW_KRYLOV=1 broke down at 4.11 Vt (report sec 68/70/88)."
                            "  Use EW_KRYLOV=0 with graded meshes; NX=256 uniform is unaffected.\n",
                            (int)NX, hc48, ew_krylov55);
                }
            }
        } else if (graded_x == 3) {
            for (m = (size_t)(jm-10); m <= (size_t)(jm+10) && m + 1 < NX; m++) data->hx[m] = 0.5*data->dx;
            for (m = (size_t)(jm-6);  m <= (size_t)(jm+6)  && m + 1 < NX; m++) data->hx[m] = 0.2*data->dx;
        } else if (graded_x == 4) {
            /* [patch108] GRADED_X=4 - the profile is stated in PHYSICAL units (lu) and is centred on the
             * doping step EXACTLY.  setPNjunction puts the step between node NX/2-1 and NX/2 (L1831
             * `i < NX/2`), i.e. at face NX/2-1; mode 2 places its fine junction block by segment counting,
             * which drifts off that face as W_JN/H_FINE grows.  Here the junction block has ODD length and
             * its middle face IS the step face, and the two bulk halves are equal length.
             *   [ nct | ramp up | bulk/2 | ramp down | njn4 (odd, centred on the step) |
             *     ramp up | bulk/2 | ramp down | nct ]
             * sum(hx) == (NX-1)*dx is preserved exactly (same device as the uniform run), and infeasible
             * parameters are REFUSED with the NX that would fit: mode 2 instead halves W_JN/W_CT silently,
             * which is how a "graded" run ends up resolving nothing.
             * Parameters: H_FINE (target face width, lu), W_JN (fine half-width each side of the step, lu),
             * W_CT (fine width at each contact, lu), RATIO (ramp growth per face, 1..2). */
            int nct4 = (int)ceil(w_ct48 / h_fine48);
            int njn4 = (int)ceil(2.0 * w_jn48 / h_fine48);
            int nint4 = (int)NX - 1, step4 = (int)(NX / 2) - 1, kk4, sg4, nb4 = 0, half4 = 0, k4 = 0, ok108 = 0;
            double L4 = (double)nint4 * data->dx, ramp4 = 0.0, top4 = 0.0, hc4 = data->dx, need4 = 0.0, sum108 = 0.0;
            if (nct4 < 1) nct4 = 1;
            if (njn4 < 3) njn4 = 3;
            if (njn4 % 2 == 0) njn4++;                              /* odd -> the middle face is the step */
            if ((nint4 - njn4) % 2) njn4++;                          /* keep the two sides mirror-symmetric */
            k4 = (int)ceil(log(data->dx / h_fine48) / log(ratio48));
            if (k4 < 1) k4 = 1;  if (k4 > 40) k4 = 40;
            for (kk4 = k4; kk4 >= 1; kk4--) {                       /* shrink the ramp until it fits the bulk */
                double acc = 0.0;
                for (sg4 = 1; sg4 <= kk4; sg4++) acc += h_fine48 * pow(ratio48, (double)sg4);
                nb4 = nint4 - njn4 - 2 * nct4 - 4 * kk4;
                if (nb4 < 8) continue;
                if (nb4 % 2) nb4--;                                /* equal bulk halves */
                need4 = (double)(njn4 + 2 * nct4) * h_fine48 + 4.0 * acc;
                if (need4 >= L4) continue;
                hc4   = (L4 - need4) / (double)nb4;
                top4  = h_fine48 * pow(ratio48, (double)kk4);
                if (hc4 <= 0.0 || top4 > 1.15 * hc4) continue;      /* ramp overshoots the bulk face */
                ramp4 = acc; k4 = kk4; ok108 = 1; break;
            }
            if (!ok108) {
                int nbneed = (int)ceil((L4 - (double)(njn4 + 2*nct4) * h_fine48) / data->dx);
                if (nbneed < 8) nbneed = 8;
                printf(" [patch108] GRADED_X=4 refused at NX=%d: junction faces=%d + 2*contact faces=%d +"
                       " 4 ramps ~= %d of %d faces, L=%.4f lu.\n",
                       (int)NX, njn4, nct4, njn4 + 2*nct4 + 4*k4, nint4, L4);
                printf(" [patch108]   -> needs NX >= %d with H_FINE=%.5f W_JN=%.4f W_CT=%.4f RATIO=%.3f,"
                       " or H_FINE coarser / W_JN,W_CT smaller.  UNIFORM mesh kept.\n",
                       1 + njn4 + 2*nct4 + 4*k4 + nbneed, h_fine48, w_jn48, w_ct48, ratio48);
            } else {
                half4 = nb4 / 2;
                size_t p108 = 0;
                for (sg4 = 0; sg4 < nct4; sg4++)   data->hx[p108++] = h_fine48;
                for (sg4 = 1; sg4 <= k4; sg4++)    data->hx[p108++] = h_fine48 * pow(ratio48, (double)sg4);
                for (sg4 = 0; sg4 < half4; sg4++)  data->hx[p108++] = hc4;
                for (sg4 = k4; sg4 >= 1; sg4--)    data->hx[p108++] = h_fine48 * pow(ratio48, (double)sg4);
                for (sg4 = 0; sg4 < njn4; sg4++)   data->hx[p108++] = h_fine48;
                for (sg4 = 1; sg4 <= k4; sg4++)    data->hx[p108++] = h_fine48 * pow(ratio48, (double)sg4);
                for (sg4 = 0; sg4 < half4; sg4++)  data->hx[p108++] = hc4;
                for (sg4 = k4; sg4 >= 1; sg4--)    data->hx[p108++] = h_fine48 * pow(ratio48, (double)sg4);
                for (sg4 = 0; sg4 < nct4; sg4++)   data->hx[p108++] = h_fine48;
                if ((int)p108 != nint4) {
                    printf(" [patch108] INTERNAL: segment count %d != NX-1=%d -> UNIFORM kept\n", (int)p108, nint4);
                    for (m = 0; m + 1 < NX; m++) data->hx[m] = data->dx;
                } else {
                    for (m = 0; m + 1 < NX; m++) sum108 += data->hx[m];
                    if (fabs(sum108 - L4) > 1e-9 * L4)
                        printf(" [patch108] LENGTH NOT SAVED: sum=%.9f nominal=%.9f\n", sum108, L4);
                    /* [patch110] the format above asks for junction=%d but the argument list stopped at
                     * hc4/dx: the varargs read past the end and printed garbage (measured
                     * "junction=1843391952" at NX=140 and "-1524114896" at NX=420 - undefined behaviour,
                     * the mesh itself was correct).  njn4 supplied. */
                    printf(" [patch108] GRADED_X=4  NX=%d  nct=%d/ramp k=%d/bulk=%d (hc=%.5f = %.2f dx)/ramp/"
                           "junction=%d/ramp/bulk/ramp/nct\n",
                           (int)NX, nct4, k4, nb4, hc4, hc4/data->dx, njn4);
                    printf(" [patch108]   H_FINE=%.5f lu (%.3f um)  W_JN=%.4f lu -> %d faces  W_CT=%.4f lu -> %d faces"
                           "  RATIO=%.3f  max jump=%.3f\n",
                           h_fine48, h_fine48*34.206, w_jn48, njn4, w_ct48, nct4, ratio48, ratio48);
                    printf(" [patch108]   centring: fine junction block faces %d..%d, middle=%d, doping step face=%d  %s\n",
                           nct4 + k4 + half4 + k4, nct4 + k4 + half4 + k4 + njn4 - 1,
                           nct4 + k4 + half4 + k4 + (njn4 - 1) / 2, step4,
                           (nct4 + k4 + half4 + k4 + (njn4 - 1) / 2 == step4) ? "OK" : "MISALIGNED");
                    printf(" [patch108]   resolution: %.1f fine faces per space-charge width W~0.059 lu;"
                           "  bulk face %.4f lu (%.2f um)\n", 0.059 / h_fine48, hc4, hc4*34.206);
                    if (hc4 > 1.5 * data->dx)
                        printf(" [patch108] WARNING: H_COARSE=%.4f is %.2fx the nominal dx=%.4f - the bulk got coarser"
                               " to pay for the fine zones. Raise NX (DEVICE_L keeps L fixed).\n",
                               hc4, hc4/data->dx, data->dx);
                }
            }
        }
        /* [patch114] GRADED_X=1 / 3 did NOT preserve the device length: mode 1 halves 13 faces and
         * mode 3 shrinks 21, so sum(hx) < (NX-1)*dx.  Measured (NX=140, mesh.dat): GRADED_X=1 gave
         * L = 13.250000 lu = 453.2 um instead of 13.900000 lu = 475.5 um (-4.7%), so a mesh-sensitivity
         * A/B with those modes compares two DIFFERENT devices.  Only the faces the profile left at the
         * nominal dx are rescaled: the refined band keeps the widths patch48a chose, and sum(hx) becomes
         * exactly the shipped length again.  Modes 0/2/4 are untouched (2 and 4 already solve the length
         * equation), so their output stays bit-identical. */
        if (graded_x == 1 || graded_x == 3) {
            double L114 = (double)(NX - 1) * data->dx, sum114 = 0.0, other114 = 0.0, hnew114 = 0.0;
            size_t f114; int nfree114 = 0;
            for (f114 = 0; f114 + 1 < NX; f114++) {
                sum114 += data->hx[f114];
                if (data->hx[f114] == data->dx) nfree114++;
            }
            other114 = sum114 - (double)nfree114 * data->dx;
            if (nfree114 > 0) hnew114 = (L114 - other114) / (double)nfree114;
            if (nfree114 > 0 && hnew114 > 0.0) {
                for (f114 = 0; f114 + 1 < NX; f114++)
                    if (data->hx[f114] == data->dx) data->hx[f114] = hnew114;
                sum114 = other114 + (double)nfree114 * hnew114;
                printf(" [patch114] GRADED_X=%d length preserved: %d unrefined faces %.6f -> %.6f lu (%.2f um),"
                       " %d refined faces kept, sum(hx)=%.9f lu = %.1f um\n",
                       graded_x, nfree114, data->dx, hnew114, hnew114*34.206,
                       (int)NX - 1 - nfree114, sum114, sum114*34.206);
            } else {
                printf(" [patch114] GRADED_X=%d CANNOT preserve L: the %d unrefined faces would need %.6f lu."
                       "  Profile left as patch48a, so this device is SHORTER than the shipped one.\n",
                       graded_x, nfree114, hnew114);
            }
        }
        data->vol[0]    = data->hx[0];
        data->vol[NX-1] = data->hx[NX-2];
        for (m = 1; m + 1 < NX; m++) data->vol[m] = 0.5*(data->hx[m-1] + data->hx[m]);
        for (m = 0; m + 1 < NX; m++) len48 += data->hx[m];
        /* [patch111] measure the grading that was actually built (see the statics at patch101).
         * mesh_hratio111 drives the automatic gate normalisation; mesh_sref111 is the patch101 row-sum
         * at the COARSEST face, so the banner can state what a normalised target means in the legacy
         * absolute units (target_abs_equivalent = res_target * mesh_sref111 at that face). */
        {   size_t q111; double hmin111 = data->hx[0], hmax111 = data->hx[0];
            for (q111 = 0; q111 + 1 < NX; q111++) {
                if (data->hx[q111] < hmin111) hmin111 = data->hx[q111];
                if (data->hx[q111] > hmax111) hmax111 = data->hx[q111];
            }
            mesh_hratio111 = (hmin111 > 0.0) ? (hmax111 / hmin111) : 1.0;
            mesh_sref111   = 2.0/(hmax111*hmax111) + 2.0/(data->dy*data->dy) + 2.0/(data->dz*data->dz);
        }
        /* [patch113] HX_CORR: precompute the 2nd-order face-flux correction of the x-Poisson row.
         * Only meaningful when the mesh is actually graded; on a uniform profile hx[i]-hx[i-1]=0 for
         * every interior node, so the correction is a no-op there and stays off by default anyway.
         * Read AFTER the profile is built so a refused GRADED_X request is measured, not assumed. */
        { const char *e113 = getenv("HX_CORR");
          hx_corr113 = (e113 != NULL && atoi(e113) != 0) ? 1 : 0;
          if (hx_corr113 && NX < 4) {
              printf(" [patch113] HX_CORR refused: NX=%d has no 4-node face stencil -> shipped face form\n", (int)NX);
              hx_corr113 = 0;
          }
          if (hx_corr113) BuildFaceCorr113(data);
          else printf(" [patch113] HX_CORR = 0 (default: shipped x-Poisson face flux, first order on a graded mesh)\n"); }
        /* [patch110] MESH_DAT=1 dumps the x profile so a graded run can be AUDITED rather than re-derived
         * from the source.  Face m spans x(m)..x(m)+hx(m); the last column counts how many faces fit into
         * one Debye length lamD = 1/sqrt(gamma*|N|/ni) - a fine zone is pointless below ~1 face per lamD
         * (measured: the std preset H_FINE=0.025 gives 0.39).  DOPING is read from the environment here
         * because setPNjunction() runs AFTER init_data(); unset = shipped 1.5e4 -> lamD = 0.00976 lu. */
        { const char *e110 = getenv("MESH_DAT");
          if (e110 != NULL && atoi(e110) != 0) {
              double dop110 = 1.5e4, lam110, xs110 = 0.0, xn110 = 0.0, hmin110 = 1e300, hmax110 = 0.0, jump110 = 1.0;
              size_t q110;
              { const char *ed110 = getenv("DOPING"); if (ed110 != NULL) { double vd = strtod(ed110, NULL); if (vd > 0.0) dop110 = vd; } }
              lam110 = 1.0 / sqrt(data->gamma * dop110);
              FILE *f110 = fopen("mesh.dat", "w");
              if (f110 == NULL) printf(" [patch110] MESH_DAT=1 but mesh.dat cannot be opened - no dump\n");
              else {
                  fprintf(f110, "# patch110 x-mesh: NX=%d  L=%.6f lu = %.1f um  GRADED_X=%d  lamD=%.6f lu at |N|/ni=%.4g\n",
                          (int)NX, len48, len48*34.206, graded_x, lam110, dop110);
                  fprintf(f110, "# face    x_left_lu     hx_lu      x_right_lu    lamD/hx\n");
                  for (q110 = 0; q110 + 1 < NX; q110++) {
                      double hd110 = data->hx[q110];
                      fprintf(f110, "%5d  %12.8f  %12.8f  %12.8f  %8.3f\n",
                              (int)q110, xs110, hd110, xs110 + hd110, lam110 / hd110);
                      if (hd110 < hmin110) hmin110 = hd110;
                      if (hd110 > hmax110) hmax110 = hd110;
                      if (q110 + 2 < NX) { double rj = data->hx[q110+1] / hd110; if (rj > jump110) jump110 = rj; if (1.0/rj > jump110) jump110 = 1.0/rj; }
                      xs110 += hd110;
                  }
                  fprintf(f110, "# node     x_lu        vol_lu\n");
                  for (q110 = 0; q110 < NX; q110++) {
                      if (q110 > 0) xn110 += data->hx[q110-1];
                      fprintf(f110, "%5d  %12.8f  %12.8f\n", (int)q110, xn110, data->vol[q110]);
                  }
                  fclose(f110);
                  printf(" [patch110] mesh.dat written: %d faces  hx in [%.6f, %.6f] lu  max neighbour jump=%.3f"
                         "  faces per lamD %.2f (finest) .. %.2f (coarsest)\n",
                         (int)NX - 1, hmin110, hmax110, jump110, lam110/hmin110, lam110/hmax110);
              }
          } }
        printf(" [patch48a] GRADED_X = %d (%s)  NX=%d  dx=%.6f  sum(hx)=%.6f  nominal=%.6f\n",
               graded_x, gx_env ? "env" : "default 0 = uniform", (int)NX, data->dx, len48, (double)(NX-1)*data->dx);
    }
	rho               = Falloc(N3);
	diagJ   		  = Falloc(N3);
}

void setPNjunction( AppData *data)
{
	size_t i,j,k;
    /* patch43a: |N|/ni amplitude from env DOPING (default 1e3 = the value used by every
       previous patch).  Breakdown at |N| ~ 1.5e4 is resolution-limited:
         lambda_D = 1/sqrt(gamma*D),  W = 2*sqrt(Vbi/(gamma*D)),  Vbi ~ 2*ln D
       so W < 1 cell at dx=0.1 once D >~ 5e3.  The amplitude must be settable to run
       the D-scan (and the scaling fix) without recompiling.
       Range 1..1e8; bad input warns and keeps the default (patch41 style). */
    double dop_amp = 1e3;
    const char *dop_env = getenv("DOPING");
    if (dop_env) {
        char *dop_e = NULL; double dop_v = strtod(dop_env, &dop_e); int dop_num = (dop_e != dop_env);
        while (dop_e && *dop_e == 32) dop_e++;
        if (dop_e && *dop_e != 0) dop_num = 0;
        if (dop_num && dop_v >= 1.0 && dop_v <= 1.0e8) dop_amp = dop_v;
        else if (dop_num) printf(" [patch43] DOPING='%s' is out of 1..1e8; keeping %.3g\n", dop_env, dop_amp);
        else printf(" [patch43] DOPING='%s' is not a plain number; keeping %.3g\n", dop_env, dop_amp);
    }

                if (dop_env == NULL) {                            /* patch90: the official doping is a source default */
                    dop_amp = 1.5e4;   /* |N|/ni = 1.5e4 -> |N| = 1.5e14 cm^-3.  Before 2026-12-20 the built-in default
                                        * was 1e3, which silently produced a DIFFERENT IV series (low bias I ~ 15x higher,
                                        * because J_sat ~ 1/N; high bias ~ 8x lower).  env DOPING still overrides this value;
                                        * with no env the banner now says the official number explicitly. */
                    printf(" [patch90] DOPING not set: using the OFFICIAL default |N|/ni = 1.5e4 (1.5e14 cm^-3). Set DOPING=1000 for the old built-in series.\n");
                }
    printf(" [patch43] |N|/ni = %.3f (%s)\n", dop_amp, dop_env ? "DOPING" : "default");
#ifdef OMP 
    #pragma omp parallel for collapse(3) schedule(static,64)
#endif
    /* 2. メッシュ上でのPN接合の設定 */
    for (k = 0; k < NZ; k++) {
        for (j = 0; j < NY; j++) {
            for (i = 0; i < NX; i++) {
                size_t idx = i + j * NX + k * NX * NY;
				/* 無次元ドーピング |N|/n_i。±1 では本征濃度と同オーダーで接合が成立しない
				   (V_bi=1.76 Vt, 空乏で np~4)。|N|=1e3 で V_bi~13.8 Vt、空乏幅~2点。 */
				data->doping[idx] = (i < NX / 2) ? -dop_amp : dop_amp;
                /* 作戦3(a): 電極面のみ Dirichlet。j面・k面は絶縁（隣接無し=電流ゼロ、Vも自由） */
                if (i == 0 || i == NX-1) {
                    data->is_boundary[idx] = 1;
                }
            }
        }
    }
}

    /* 3. 解ベクトル U の初期化（初回0V熱平衡） */
double *init_U( AppData data)
{
	size_t i;
	double *tU = Falloc( TOTAL_DIM);
    
#ifdef OMP
    #pragma omp parallel for schedule(static,64)
#endif   	
    for (i = 0; i < N3; i++){
        double C  = data.doping[i];
        double n0 = (C + sqrt(C * C + 4.0)) / 2.0;
        tU[i]      = log(n0);
        tU[i + N3] = 0.0;
        tU[i + 2 * N3] = 0.0;
    }
	return tU;
}

  /* 3. 新しい電圧の開始時に、古い電圧のアンダーソン履歴をリセット */
/* 修正後 */
void resetAndersonHist(int m_hist, double **G_hist, double **F_hist, size_t total_dim)
{
    for (int m = 0; m < m_hist; m++) {
        memset(G_hist[m], 0, total_dim * sizeof(double));
        memset(F_hist[m], 0, total_dim * sizeof(double));
    }
}

// 内部用：小さなサイズ（最大mAndersonHist）の連立方程式を解くヘルパー関数
static int anderson_gauss_solver(double **A, double *b, double *x, int n) {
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

void dispFlag(size_t iter, double max_res,double old_max_res,
			  char *label, size_t max_idx,
			  char c_oxc, char c_minFlag,int mcount)
{
	static double sum_log_dec=0.0;
	double dec = 0.0;
	double ave = 0.0;
	double n = 0.0;
	
	double predict_n; // 推測必要ループ回数
	
	/* patch35: 残差が 0、または横ばい（dec==1）だと dispFlag 内の除算と log(dec) が
	   0 除算になる。enable_fpe()（1590 行）で FP 例外が有効なので SIGFPE でプロセスが
	   死ぬ（実測: 変種 andv/andvc が 1 Vt 手順 ITER 4 で exit 0xC0000409、gdb の bt は
	   dispFlag+206）。表示専用のガードで、収束判定（max_res と res_target）には触れない。 */

	if (!(max_res > 0.0) || !(old_max_res > 0.0)) {
		printf("ITER %3zu  decrement = %s%.3f \033[0m %s[%.3f] \033[0m %s ",
		       iter, "\033[32m", 0.0, "\033[32m", 0.0, label);
		printf("%5zu %c %c", max_idx, c_oxc, c_minFlag);
		if (iter == 0) sum_log_dec = 0.0;
		if (mcount) printf("%d", mcount);
		printf("\n");
		return;
	}
	dec = max_res / old_max_res;
	if (!(dec > 0.0)) dec = 1e-300;                  /* log(0) 回避 */
	if (dec == 1.0) dec = 1.0 + 1e-15;               /* log(dec) == 0 回避 */
	if( iter == 0){  
		sum_log_dec = 0.0;
	}else 
	sum_log_dec += log(dec);
	n = (iter==0) ? 1.0 : (double)iter; 
	ave = safe_exp(sum_log_dec / n);
	predict_n = ( log(MAXRES) - log(max_res))/log(dec);
	
	// printf("ITER %3zu  decrement = %.3f %s ", iter,(max_res/old_max_res),label);
	static char *color_indicator[2] = { "\033[32m", "\033[31m"};
	int ci = ( dec < 1.0 ? 0 : 1);
	int cave=( ave < 1.0 ? 0 : 1);
	char *cp = color_indicator[ci];
	char *ca = color_indicator[cave];
	printf("ITER %3zu  decrement = %s%.3f \033[0m %s[%.3f] \033[0m %s ", iter,cp,dec,ca,ave,label);
	printf("%5zu %c %c",max_idx, c_oxc, c_minFlag);
	if( predict_n > 0.0 && predict_n < 1.0e7)
		printf("\n推定残り回数:%.0f",ceil(predict_n));
	if( mcount)
		printf("%d",mcount);

	printf("\n");
}



#include <xmmintrin.h>

void enable_fpe() {
    unsigned int csr = _mm_getcsr();
    // 無効演算・ゼロ割り・オーバーフローの例外マスクを外す
    csr &= ~(_MM_MASK_INVALID | _MM_MASK_DIV_ZERO | _MM_MASK_OVERFLOW);
    _mm_setcsr(csr);
}

/* [patch109] Install an environment DEFAULT without clobbering an explicit setting.
 * The preset block in main() used bare putenv(), which OVERWRITES a value the user had already
 * exported - contradicting the "[patch102] ... explicit env wins" comment right above it.
 * Measured: with GRADED_X=4 in the environment the std recipe still forced GRADED_X=2.
 * The strdup'd "KEY=VALUE" buffer is intentionally never freed: putenv() requires it to stay valid
 * for the life of the process, and the total is a few hundred bytes per run. */
static void preset_putenv109(const char *kv)
{
    const char *eq = strchr(kv, '=');
    char key[64];
    size_t n = eq ? (size_t)(eq - kv) : 0;
    if (!eq || n == 0 || n >= sizeof(key)) { printf(" [patch109] malformed preset entry '%s'\n", kv); return; }
    memcpy(key, kv, n); key[n] = '\0';
    if (getenv(key) != NULL) return;                  /* the user set it: keep it */
    putenv(strdup(kv));
}

int main()
{
#ifdef _WIN32
    /* [patch125] UTF-8 出力に合わせてコンソールの出力コードページだけ変える。
     * 最初の一つの printf より前に置く。stdout がファイル(リダイレクト)の場合は
     * コンソールハンドルを持たず関数は失敗を返すだけで、ログのバイト列は従来と同一。 */
    SetConsoleOutputCP(CP_UTF8_125);
#endif
    /* [patch102] preset selector (all putenv before every consumer). PRESET picks a recipe; explicit env wins. */
    /* [patch109] "explicit env wins" was NOT true: the preset calls below used bare putenv(), which OVERWRITES a
     * value the user had already set.  Measured: GRADED_X=4 in the environment still produced
     * "[patch48c] GRADED_X=2 ... H_COARSE=0.114456" because PRESET=std is applied when PRESET is unset and its
     * putenv("GRADED_X=2") clobbered the request.  Every mesh / tolerance knob in this block was therefore
     * unusable unless the user also set PRESET to a preset that does not mention it.  preset_putenv109() only
     * sets a variable that is not already present, which is what the comment promises. */
    { const char *pre102 = getenv("PRESET"); if (!pre102) pre102 = "std";
  if (!strcmp(pre102, "std")) {                 /* pristine の実効値と完全一致（IV ビット一致の基準） */
    preset_putenv109("VSTEP0=0.1");       preset_putenv109("RES_TGT=3");      preset_putenv109("PREC_YZ=5");
    preset_putenv109("H_FINE=0.025");     preset_putenv109("W_CT=0.05");      preset_putenv109("W_JN=0.10");
    preset_putenv109("RATIO=1.35");       preset_putenv109("GRADED_X=2");
  } else if (!strcmp(pre102, "stdb")) {         /* 旧領域B块が狙っていたフル構成（RES_NORM=1 / GROW=1.2） */
    preset_putenv109("VSTEP0=0.1");       preset_putenv109("VSTEP_GROW=1.2"); preset_putenv109("VSTEP_MAX=0.2");
    preset_putenv109("RES_TGT=3");        preset_putenv109("RES_NORM=1");     preset_putenv109("PREC_YZ=5");
    preset_putenv109("H_FINE=0.025");     preset_putenv109("W_CT=0.05");      preset_putenv109("W_JN=0.10");
    preset_putenv109("RATIO=1.35");       preset_putenv109("GRADED_X=2");
  } else if (!strcmp(pre102, "nx40")) {         /* NX=40: uniform + PREC_YZ OFF */
    preset_putenv109("VSTEP0=0.05");      preset_putenv109("VSTEP_MAX=0.2");
    preset_putenv109("RES_TGT=1.0");      preset_putenv109("RES_NORM=0");     preset_putenv109("PREC_YZ=0");
    preset_putenv109("PREC_OFFDIAG=0");   preset_putenv109("GRADED_X=0");     preset_putenv109("H_FINE=0.025");
    preset_putenv109("EW_KRYLOV=0");      preset_putenv109("AND_DELAY=3");
  } else if (!strcmp(pre102, "v03vt")) {        /* V=0.3 Vt 不安定領域 */
    preset_putenv109("VSTEP0=0.02");      preset_putenv109("VSTEP_MAX=0.1");  preset_putenv109("RES_TGT=0.5");
    preset_putenv109("AND_DELAY=0");      preset_putenv109("PREC_OFFDIAG=0"); preset_putenv109("PREC_YZ=5");
    preset_putenv109("RES_NORM=1");
  } else if (!strcmp(pre102, "v03vt2")) {       /* V=0.3 Vt 第2レシピ（微小ステップ） */
    preset_putenv109("VSTEP0=0.002");     preset_putenv109("VSTEP_MAX=0.01"); preset_putenv109("RES_TGT=1.0");
    preset_putenv109("AND_DELAY=5");      preset_putenv109("AndersonClip=0.5");
    preset_putenv109("PREC_OFFDIAG=0");   preset_putenv109("PREC_YZ=0");      preset_putenv109("RES_NORM=0");
    preset_putenv109("VSTEP_GROW=1.0");
  } else if (!strcmp(pre102, "v1vt")) {         /* V=1.0 Vt レシピ */
    preset_putenv109("VSTEP0=0.001");     preset_putenv109("VSTEP_MAX=0.05"); preset_putenv109("RES_TGT=1.0");
    preset_putenv109("RES_NORM=1");       preset_putenv109("AND_DELAY=0");    preset_putenv109("AndersonClip=10.0");
    preset_putenv109("PREC_OFFDIAG=0");   preset_putenv109("PREC_YZ=0");      preset_putenv109("VSTEP_GROW=1.2");
    preset_putenv109("STEP_KEEP=1");      preset_putenv109("TRUE_RES=1");     preset_putenv109("EW_KRYLOV=1");
  } else if (!strcmp(pre102, "v1164vt")) {      /* V=1.164 Vt（旧重複2块を統合） */
    preset_putenv109("VSTEP0=0.0002");    preset_putenv109("VSTEP_MAX=0.02"); preset_putenv109("RES_TGT=0.1");
    preset_putenv109("AND_DELAY=20");     preset_putenv109("TRUE_RES=1");     preset_putenv109("EW_KRYLOV=1");
    preset_putenv109("VSTEP_GROW=1.5");   preset_putenv109("PREC_OFFDIAG=0"); preset_putenv109("PREC_YZ=0");
    preset_putenv109("RES_NORM=0");
  } else if (!strcmp(pre102, "v335vt")) {       /* V=3.35 Vt 極限高バイアス（RES_TGT=100 は発散抑制の非常用） */
    preset_putenv109("VSTEP0=0.0001");    preset_putenv109("VSTEP_MAX=0.01"); preset_putenv109("RES_TGT=100.0");
    preset_putenv109("AND_DELAY=50");     preset_putenv109("TRUE_RES=1");     preset_putenv109("EW_KRYLOV=1");
    preset_putenv109("VSTEP_GROW=1.2");   preset_putenv109("PREC_OFFDIAG=0"); preset_putenv109("PREC_YZ=0");
    preset_putenv109("RES_NORM=0");
  } else { printf(" [patch102] PRESET='%s' is unknown; using std\n", pre102);
           preset_putenv109("VSTEP0=0.1");       preset_putenv109("RES_TGT=3");      preset_putenv109("PREC_YZ=5");
           preset_putenv109("H_FINE=0.025");     preset_putenv109("W_CT=0.05");      preset_putenv109("W_JN=0.10");
           preset_putenv109("RATIO=1.35");       preset_putenv109("GRADED_X=2"); }
  printf(" [patch102] PRESET = %s (env vars set here are defaults; explicit env wins)\n", pre102);
  printf(" [patch109] PRESET std applies GRADED_X=2 H_FINE=0.025 W_CT=0.05 W_JN=0.10 RATIO=1.35 RES_TGT=3"
         " PREC_YZ=5 VSTEP0=0.1 ONLY when those are unset.  The shipped 0->50 Vt sweep therefore ran on a"
         " GRADED mesh (13 fine faces), not a uniform one.\n");
}
    AppData data;
    double * RES U;
    double * RES F;
    double * RES dU;
    double * U_trial;   /* ラインサーチ用: 試行ステップ */
    double * F_tmp;     /* ラインサーチ用: 試行残差 */
    double ** G_hist = NULL;   /* 不動点 G(x)=x+dU の履歴  [patch115] 確保は AND_HIST 読み込みの後 (下記) */
    int hist_valid = 0;   /* 有効な履歴本数（リセットで 0 に戻す） */
    double ** F_hist = NULL;
    
    /* スイープ制御用の変数（C89規則：すべてブロックの先頭で宣言） */
    double V_bias;
    size_t total_steps, current_step;
    int cont_ok = 0;   /* patch39: 1 = usable continuation state loaded from lastV.dat + last*.bin */
    double last_res;
    double old_res;
    double prev_res;   /* 1つ前の反復の残差（残差爆発検知用） */
    double min_res;
    char oxFlag[3];
    char minFlag[3];
    char oxc;
	int mcount = 0;  //最小値記録連続数
    size_t k, j, i, m, iter, converged;
	
    /* patch37: スレッド数を env NTHREADS で変える（既定 4）。
       実測では 8 は 4 より 48% 遅かった（§22.3）が、配置・コア数の違いで
       再実験が必要なのでビルドし直し不要用にした。per-thread スロットは
       すべて [128] なので 1..128 を受け付け、範囲外は 4 に戻して警告を出す。 */
    {
        int nt_omp = 4;
        const char *nt_env = getenv("NTHREADS");
        if (nt_env) {
            int nt_v = atoi(nt_env);
            if (nt_v >= 1 && nt_v <= 128) nt_omp = nt_v;
            else printf(" [patch37] NTHREADS='%s' is out of 1..128; using default 4\n", nt_env);
        }
#ifdef OMP
        omp_set_num_threads(nt_omp);
        printf(" [patch37] OMP threads = %d (%s)\n", nt_omp, nt_env ? "NTHREADS" : "default");
#else
        /* [patch116d] この呼び出しだけ #ifdef OMP の外にあったため、-fopenmp なしのビルドは
         * omp_set_num_threads の未定義参照でリンクに失敗していた (実測 3 か所の参照)。
         * OMP が未定義のとき (= OpenMP なしビルド) は直列実行として明確に宣言する。 */
        printf(" [patch116] OpenMP is NOT compiled in (no -fopenmp): NTHREADS='%s' requested %d threads, running SERIAL.\n",
               nt_env ? nt_env : "(unset)", nt_omp);
#endif
    }
    /* patch44: relative outer convergence target.  The absolute 1e-5 (patch32) stops
       meaning the same thing when the residual scale moves: |N|/ni 1e3 -> 1.5e4 puts
       gamma*(n+p) ~ 1e4 in the Poisson diagonal, and a refined x-mesh scales the SG
       flux rows by 1/(dx*dx) (0.1 -> 0.005 is ~400x).  With an absolute-only target the
       step can never be accepted, which shows up as the abort / no-descent storm.
       RELRES=0 (default) keeps the criterion EXACTLY as before (bit-identical IV).
       RELRES=r>0 : target = max(absolute floor, r * max_res at ITER 0 of this step). */
    double rel_res = 0.0;
    {
        const char *rr_env = getenv("RELRES");
        if (rr_env) {
            char *rr_e = NULL; double rr_v = strtod(rr_env, &rr_e); int rr_num = (rr_e != rr_env);
            while (rr_e && *rr_e == 32) rr_e++;
            if (rr_e && *rr_e != 0) rr_num = 0;
            if (rr_num && rr_v >= 0.0 && rr_v <= 1.0e-2) rel_res = rr_v;
            else if (rr_num) printf(" [patch44] RELRES='%s' is out of 0..1e-2; keeping %.3g\n", rr_env, rel_res);
            else printf(" [patch44] RELRES='%s' is not a plain number; keeping %.3g\n", rr_env, rel_res);
        }
        printf(" [patch44] RELRES = %.3g (%s)\n", rel_res, rr_env ? "RELRES" : "default = absolute only");
    }
    /* patch45: retry semantics for the bias sweep.  RETRY_MODE=0 (default) keeps the
       patch23 behaviour EXACTLY (bit-identical IV).  RETRY_MODE=1 changes the give-up
       branch: it no longer abandons the failing bias point (V_bias += V_step silently
       skips it, and because the retry path jumps with goto hoge0 it never passes through
       the for-increment, so V_bias can drift past V_end forever - observed: a V_END=20
       sweep still running at "Bias = 25.58 Vt" after 3575 aborts).  Instead it rewinds to
       the last converged bias, restores that converged state (patch45b) and re-approaches
       it with the V_step that was already halved.  A rewind counter plus a V_end guard
       terminate the sweep. */
    int retry_mode = 0;
    {
        const char *rt_env = getenv("RETRY_MODE");
        if (rt_env) retry_mode = atoi(rt_env);
        if (retry_mode < 0 || retry_mode > 1) {
            printf(" [patch45] RETRY_MODE is not 0 or 1; using 0\n");
            retry_mode = 0;
        }
        printf(" [patch45] RETRY_MODE = %d (%s)\n", retry_mode, rt_env ? "RETRY_MODE" : "default 0 = patch23 behaviour");
    }
    /* patch46: line-search merit.  0 (default) = infinity norm (patch18(i) behaviour),
       which rejects the Newton step whenever the single worst node does not improve -
       the measured freeze at |N|/ni=1.5e4 / 1.00 Vt is exactly that (best trial
       1.114e+04 >= current 1.114e+04 through six halvings, then rollback).  LS_MERIT=1
       uses the rms (l2) residual as the merit, so a direction that lowers most
       equations while the worst node stays put is still accepted. */
    int ls_merit2 = 0;
    {
        const char *lm_env = getenv("LS_MERIT");
        if (lm_env) ls_merit2 = atoi(lm_env);
        if (ls_merit2 < 0 || ls_merit2 > 1) {
            printf(" [patch46] LS_MERIT is not 0 or 1; using 0\n");
            ls_merit2 = 0;
        }
        printf(" [patch46] LS_MERIT = %d (%s)\n", ls_merit2, lm_env ? "LS_MERIT" : "default 0 = infinity norm");
    }
    /* patch47: sweep robustness for the near-target stall seen on refined meshes.
       Measured (|N|/ni=1.5e4): NX=80 stalls at 1.212e-05 vs target 1e-5 at 13.05 Vt,
       NX=160 at 2.053e-05 at 0.51 Vt - the state is converged to within a factor
       1.2..2.1 of the target, and every retry reproduces EXACTLY the same residual
       (patch45b restores U_ok and the line search picks s=0: a fixed point).
       RES_SCALE was rejected: the Krylov stop is already relative (tol_krylov*beta,
       line 1043), so the absolute target is not the mismatch.
       Both knobs are inert at their defaults (bit-identical IV).
         STALL_TOL - accept a no-descent state up to STALL_TOL * target (1..10)
         VSTEP_MIN - floor for the halved bias step (1e-6..1, old hard floor 0.01) */
    double vstep_min47 = 0.01, stall_tol47 = 1.0;
    {
        const char *vs_env = getenv("VSTEP_MIN");
        if (vs_env) {
            char *ve = NULL; double vv = strtod(vs_env, &ve);
            if (ve != vs_env && ve && *ve == 0 && vv >= 1e-6 && vv <= 1.0) vstep_min47 = vv;
            else printf(" [patch47] VSTEP_MIN='%s' is out of 1e-6..1; keeping 0.01\n", vs_env);
        }
        const char *st_env = getenv("STALL_TOL");
        if (st_env) {
            char *se = NULL; double sv = strtod(st_env, &se);
            if (se != st_env && se && *se == 0 && sv >= 1.0 && sv <= 10.0) stall_tol47 = sv;
            else printf(" [patch47] STALL_TOL='%s' is out of 1..10; keeping 1\n", st_env);
        }
        printf(" [patch47] VSTEP_MIN = %.6f  STALL_TOL = %.2f (%s)\n", vstep_min47, stall_tol47,
               (vs_env || st_env) ? "env" : "defaults = previous behaviour");
    }








    /* patch50: print the analytic 3x3 diagonal Jacobian block at the worst node.
       Diagnostic only: JAC_DIAG=0 (default) leaves the iteration untouched. */
    int jac_diag50 = 0;
    {
        const char *jd_env = getenv("JAC_DIAG");
        if (jd_env) jac_diag50 = atoi(jd_env);
        if (jac_diag50 < 0 || jac_diag50 > 1) { printf(" [patch50] JAC_DIAG is not 0 or 1; using 0\n"); jac_diag50 = 0; }
        printf(" [patch50] JAC_DIAG = %d (%s)\n", jac_diag50, jd_env ? "JAC_DIAG" : "default 0 = off");
    }
    /* patch51: row equilibration switch (diagnostic-driven, see the report).  */
    {
        const char *re_env = getenv("ROW_EQ");
        int re_v = 0;
        if (re_env) re_v = atoi(re_env);
        if (re_v < 0 || re_v > 2) { printf(" [patch52] ROW_EQ is not 0..2; using 0\n"); re_v = 0; }
        row_eq51 = re_v;
        printf(" [patch51] ROW_EQ = %d (%s)\n", row_eq51, re_env ? "ROW_EQ" : "default 0 = unscaled rows");
    }
    /* patch54: potential off-diagonal coupling in the block-tridiagonal preconditioner.  */
    {
        const char *po_env = getenv("PREC_OFFDIAG");
        int po_v = 0;
        if (po_env) po_v = atoi(po_env);
        if (po_v < 0 || po_v > 2) { printf(" [patch57] PREC_OFFDIAG is not 0, 1 or 2; using 0\n"); po_v = 0; }
        prec_offdiag54 = po_v;
        printf(" [patch54] PREC_OFFDIAG = %d (%s)\n", prec_offdiag54,
               prec_offdiag54 == 1 ? "gauge (Basis B): dF/dV_j from the explicit Bernoulli part only, Aa V-column stays 0"
             : prec_offdiag54 == 2 ? "full Slotboom (Basis A): density part included + Aa V-column (measured worse)"
             : "default 0 = previous behaviour, bit-identical");
    }
    /* patch55: dynamic Krylov tolerance (Eisenstat-Walker).  Default 0 = fixed 1e-5 as before.  */
    {
        const char *ew_env = getenv("EW_KRYLOV");
        int ew_v = 0;
        if (ew_env) ew_v = atoi(ew_env);
        if (ew_v < 0 || ew_v > 3) { printf(" [patch58/95] EW_KRYLOV is not 0, 1, 2 or 3; using 0\n"); ew_v = 0; }
        ew_krylov55 = ew_v;
        printf(" [patch55] EW_KRYLOV = %d (%s)\n", ew_krylov55,
               ew_krylov55 == 1 ? "schedule 1e-2 early / 0.1*sqrt(max_res) [1e-5..1e-2], retries at 1e-7"
             : ew_krylov55 == 2 ? "same schedule, retries stay at 1e-5 (isolates the cost of the 1e-7 tightening)"
             : ew_krylov55 == 3 ? "classical Eisenstat-Walker ratio gamma*max_res/max_res_prev [EW_ETAMIN..EW_ETAMAX], retries at 1e-5 (patch95)"
               : "default 0 = fixed 1e-5, previous behaviour");
        { const char *e95 = getenv("EW_RETRY_TOL"); if (e95) { double v95 = strtod(e95,NULL); if (v95 >= 1e-12 && v95 <= 1e-3) ew_retry95 = v95; } }
        { const char *e95 = getenv("EW_ETAMIN");    if (e95) { double v95 = strtod(e95,NULL); if (v95 >= 1e-12 && v95 <  1.0 ) ew_etamin95 = v95; } }
        { const char *e95 = getenv("EW_ETAMAX");    if (e95) { double v95 = strtod(e95,NULL); if (v95 >  ew_etamin95 && v95 <= 0.5) ew_etamax95 = v95; } }
        { const char *e95 = getenv("EW_GAMMA");     if (e95) { double v95 = strtod(e95,NULL); if (v95 >  0.0 && v95 <= 2.0) ew_gamma95 = v95; } }
        printf(" [patch95] EW_RETRY_TOL = %.1e  EW_ETAMIN = %.1e  EW_ETAMAX = %.1e  EW_GAMMA = %.2f (defaults = patch55 behaviour)\n",
               ew_retry95, ew_etamin95, ew_etamax95, ew_gamma95);
    }
    /* patch56: damping mode.  Default 0 = the per-component log/hard-cap path, unchanged.  */
    {
        const char *dm_env = getenv("DAMP_MODE");
        int dm_v = 0;
        if (dm_env) dm_v = atoi(dm_env);
        if (dm_v < 0 || dm_v > 2) { printf(" [patch56] DAMP_MODE is not 0, 1 or 2; using 0\n"); dm_v = 0; }
        damp_mode56 = dm_v;
        printf(" [patch56] DAMP_MODE = %d (%s)\n", damp_mode56,
               damp_mode56 == 2 ? "patch126a Bank-Rose: one global alpha = 1/(1 + K*rho), rho = max|dU|/limit, direction kept"
             : damp_mode56 == 1 ? "one global alpha = (1+ln r)/r over all nodes and components"
             :                    "default 0 = per-component clipping, previous behaviour");
        /* [patch126] Bank-Rose K and the non-monotone line-search knobs (all default to shipped behaviour). */
        { const char *e126 = getenv("BR_K");
          if (e126 != NULL) { double v126 = strtod(e126, NULL); if (v126 > 0.0 && v126 <= 100.0) br_k126 = v126;
                              else printf(" [patch126a] BR_K='%s' is out of (0,100]; keeping %.3g\n", e126, br_k126); } }
        { const char *e126 = getenv("LS_MODE");  if (e126 != NULL) ls_mode126  = atoi(e126) ? 1 : 0; }
        { const char *e126 = getenv("LS_TOL");   if (e126 != NULL) { double v126 = strtod(e126, NULL);
                              if (!(v126 >= 0.0) || v126 > 1.0) v126 = 0.0; ls_tol126 = v126; } }
        { const char *e126 = getenv("LS_RESET"); if (e126 != NULL) ls_reset126 = atoi(e126) ? 1 : 0; }
        printf(" [patch126] BR_K = %.3f ; DAMP_MODE = %d ; LS_MODE = %d (%s) LS_TOL = %.3g LS_RESET = %d\n",
               br_k126, damp_mode56, ls_mode126,
               ls_mode126 ? "non-monotone: accept merit_try <= merit_best*(1+LS_TOL)" : "off = strict decrease required (patch18(i))",
               ls_tol126, ls_reset126);
    }
            { const char *e72 = getenv("CUR_FIX");                 /* patch72: terminal-current normalisation */
              cur_fix72 = (e72 != NULL && atoi(e72) == 0) ? 0 : 1;
              printf(" [patch72] CUR_FIX = %d (%s)\n", cur_fix72,
                     cur_fix72 ? "I = J_face * area  (mesh independent, DEFAULT)"
                                : "legacy 1/hx[0]^2 normalisation (CUR_FIX=0)"); }
            { const char *e73 = getenv("SRH_SIGN");                 /* patch73: SRH sign, default corrected */
              srh_sign73 = (e73 != NULL && atoi(e73) == 0) ? 0 : 1;
              printf(" [patch73] SRH_SIGN = %d (%s)\n", srh_sign73,
                     srh_sign73 ? "div Phi + R = 0 (recombination sink, DEFAULT)" : "legacy div Phi - R = 0 (SRH_SIGN=0)");
              const char *h73 = getenv("AND_HIST");                  /* patch73: Anderson history length */
              if (h73 != NULL) { int hv73 = atoi(h73);
                  if (hv73 >= 0 && hv73 <= 8) { mAndersonHist = hv73; and_hist73 = hv73; }
                  else printf(" [patch73] AND_HIST out of 0..8; keeping %d\n", mAndersonHist); }
              printf(" [patch73] mAndersonHist = %d (%s)\n", mAndersonHist, h73 ? "AND_HIST" : "default"); }
            { const char *e80 = getenv("RES_TGT");                /* patch80 */
              if (e80 != NULL) { double v80 = strtod(e80, NULL); if (v80 >= 1e-4 && v80 <= 1e4) res_tgt80 = v80; }
              printf(" [patch80] RES_TGT = %.3g (absolute res_target multiplier; default 1 = unchanged behaviour; 3 recommended for NX=144 graded to reach 0.8 V)\n", res_tgt80);
              const char *e81 = getenv("RES_ACC");               /* patch81 */
              res_acc81 = (e81 != NULL && atoi(e81) != 0) ? 1 : 0;
              printf(" [patch81] RES_ACC = %d (accepted-state residual diagnostic)\n", res_acc81); }
            { const char *e101 = getenv("RES_NORM");              /* patch101 */
              res_norm101 = (e101 != NULL && atoi(e101) != 0) ? 1 : 0;
              if (e101 != NULL) res_norm_set111 = 1;   /* [patch111] an explicit choice is never overridden */
              printf(" [patch101] RES_NORM = %d (%s)\n", res_norm101,
                     res_norm101 ? "outer max|F| divided by the per-node mesh coefficient sum (target becomes mesh independent)"
                                 : "default 0 = shipped absolute norm, bit identical"); }

            { const char *e84 = getenv("R_SERIES");               /* patch84 */
              if (e84 != NULL) { double v84 = strtod(e84, NULL); if (v84 > 0.0 && v84 < 1e12) r_series84 = v84; }
              printf(" [patch84] R_SERIES = %.4g ohm%s\n", r_series84, r_series84 > 0.0 ? "(external series resistance ON)" : "(off - default, bit-identical)"); }

            { const char *e85 = getenv("D_RATIO");               /* patch85 */
              if (e85 != NULL) { double v85 = strtod(e85, NULL); if (v85 > 0.01 && v85 < 10.0) d_ratio85 = v85; }
              printf(" [patch85] D_RATIO = %.4g (D_p/D_n in the transport; 1 = shipped behaviour, Si would be ~0.36)\n", d_ratio85); }

            { const char *e89 = getenv("I_SCALE");               /* patch89 */
              if (e89 != NULL) { double v89 = strtod(e89, NULL); if (v89 > 1e-16 && v89 < 1e-3) i_scale89 = v89; }
              printf(" [patch89] I_SCALE = %.6e A per unit current%s\n", i_scale89, i_scale89 == 2.08674e-10 ? " (shipped De Mari factor - unchanged behaviour)" : " (overridden)"); }

            {   /* [patch107] GMRES_M / TAU_SRH were compile-time only until now.
                 * Both keep the shipped value when the env is unset, so a default run is bit-identical.
                 * Rationale (audit 2026-12-30, 0->50 Vt / 1367 accepted points): the Krylov space was
                 * exhausted (gmres_m_max = 300) at 1219 points and the LAST Arnoldi call ended above
                 * data->tol_krylov = 1e-4 (stop rule at L1578) at 625 of them, gmres_est/beta up to 3.6e-2,
                 * while gmres_true stayed -1 everywhere (TRUE_RES unset).  Separating "linear solve
                 * sensitivity" (GMRES_M, TAU_SRH) from "acceptance sensitivity" (RES_TGT, STALL_TOL)
                 * required being able to change m without editing this file. */
                const char *e107 = getenv("GMRES_M");
                if (e107 != NULL) { int v107 = atoi(e107);
                    if (v107 >= 10 && v107 <= 2000) mJFNK = v107;
                    else printf(" [patch107] GMRES_M='%s' out of 10..2000; keeping %d\n", e107, mJFNK); }
                printf(" [patch107] GMRES_M = %d (Krylov dim; shipped default 300; V_krylov alone needs %.2f GB)\n",
                       mJFNK, ((double)(mJFNK + 1) * TOTAL_DIM * 8) / (1024.0 * 1024.0 * 1024.0));
                const char *t107 = getenv("TAU_SRH");
                if (t107 != NULL) { double vt107 = strtod(t107, NULL);
                    if (vt107 >= 1.0 && vt107 <= 1e12) TauSRH = vt107;
                    else printf(" [patch107] TAU_SRH='%s' out of 1..1e12; keeping %.3g\n", t107, TauSRH); }
                printf(" [patch107] TAU_SRH = %.3g (dimensionless; shipped 1e6 = 0.62 s = SRH effectively OFF; "
                       "1e2 = 6.2e-5 s would make recombination bite on this 475 um device)\n", TauSRH); }

            { const char *e87 = getenv("TRUE_RES");               /* patch87 */
              if (e87 != NULL) { int v87 = atoi(e87); if (v87 < 0) v87 = 0; if (v87 > 20) v87 = 20; true_res87 = v87; }
              printf(" [patch87] TRUE_RES = %d (%s)\n", true_res87, true_res87 ? "GMRES restarted until the measured true linear residual meets tol_krylov" : "default 0 = shipped behaviour"); }

            { const char *e92 = getenv("PREC_YZ");               /* patch92 */
              if (e92 != NULL) {
                  /* [patch119b] 従来は `if (v92 > 5) v92 = 4;` で、範囲外・誤記が「patch94 が collapse /
                   * SIGFPE を記録した mode 4」へ黙ってマップされていた。範囲外は shipped の mode 0 に
                   * 落とし、数値として読めない入力は警告する。1..4 は未検証モードであることを明示する
                   * (patch98b: YZ=2/4 の旧測定は z-line の壊れたインデックスで行われており無効)。 */
                  int v92 = atoi(e92);
                  if (e92[0] < '0' || e92[0] > '9')
                      printf(" [patch119] PREC_YZ='%s' is not a number; using 0 (shipped x-line block only)\n", e92);
                  else if (v92 < 0 || v92 > 6) {
                      printf(" [patch119] PREC_YZ='%s' is outside 0..6 -> using 0 (shipped).  The previous code mapped"
                             " any value >5 silently into mode 4, a mode patch94 recorded as collapsing/SIGFPE.\n", e92);
                      v92 = 0;
                  }
                  if (v92 >= 1 && v92 <= 4)
                      printf(" [patch119] WARNING: PREC_YZ=%d is an UNVALIDATED y/z line mode.  patch94 measured collapse"
                             " (2) and SIGFPE (4) with the corrupt z-line index that patch98b later fixed, so no"
                             " validated result exists for 1..4.  The validated choices are 0 (shipped) and 5 (additive Poisson lines).\n", v92);
                  prec_yz92 = v92;
              }
              printf(" [patch92/94] PREC_YZ = %d (%s)\n", prec_yz92, prec_yz92 == 1 ? "x-line then y-line sweeps (3x3 blocks)" : prec_yz92 == 2 ? "x-line then y-line then z-line sweeps (3x3 blocks)" : prec_yz92 == 3 ? "x-line then y-line sweep with Poisson-row y coupling ONLY (patch94)" : prec_yz92 == 4 ? "x-line then y/z sweeps with Poisson-row coupling ONLY (patch94)" : prec_yz92 == 5 ? "x-line block PLUS ADDITIVE scalar Poisson-row y and z line corrections (patch98)" : prec_yz92 == 6 ? "patch98 mode 5 PLUS ADDITIVE carrier-row (n,p) y and z line corrections (patch121a)" : "default 0 = x-line block tridiagonal only (shipped)");
              { const char *w121 = getenv("LINE_W");        /* patch121a: damping of the ADDED line corrections */
                if (w121 != NULL) { double x121 = atof(w121); if (!(x121 >= 0.0) || x121 > 2.0) x121 = 1.0; line_w121 = x121; }
                const char *e121 = getenv("SOR_SWEEPS");    /* patch121b: light red-black point block SOR */
                if (e121 != NULL) { int v121 = atoi(e121); if (v121 < 0) v121 = 0; if (v121 > 8) v121 = 8; sor_sweeps121 = v121; }
                const char *o121 = getenv("SOR_OMEGA");
                if (o121 != NULL) { double x121 = atof(o121); if (!(x121 >= 0.05) || x121 > 1.95) x121 = 1.0; sor_omega121 = x121; }
                const char *q121 = getenv("SOR_ORDER");    /* patch121d: sweep ordering */
                if (q121 != NULL) { sor_order121 = (atoi(q121) == 1) ? 1 : 0; }
                const char *f122 = getenv("SOR_FULLBLOCK");/* patch122a: include A[1][0],A[2][0] in the sweep */
                if (f122 != NULL) { sor_fullblock121 = (atoi(f122) != 0) ? 1 : 0; }
                const char *g122 = getenv("GUMMEL122");    /* patch122b: Poisson-first one-step Schur */
                if (g122 != NULL) { gummel122 = (atoi(g122) != 0) ? 1 : 0; }
                const char *h122 = getenv("GS_WEIGHT");
                if (h122 != NULL) { double x122 = atof(h122); if (!(x122 >= 0.0) || x122 > 2.0) x122 = 1.0; gs_weight122 = x122; }
                const char *x123 = getenv("XLINE_CACHE");   /* patch123a: x-line factor cache */
                if (x123 != NULL) { int v123 = atoi(x123); if (v123 < 0 || v123 > 2) v123 = 0; xline_cache123 = v123; }
                printf(" [patch123a] XLINE_CACHE = %d (%s)\n", xline_cache123,
                       xline_cache123 == 0 ? "off = shipped path (factors rebuilt for every Krylov vector)"
                     : xline_cache123 == 1 ? "factors rebuilt ONCE per GMRES call, Krylov loop applies the rhs only"
                     : "factors reused across calls while U is bitwise identical (memcmp fingerprint)");
                const char *y123 = getenv("YLINE_CACHE");   /* patch123b: y/z line factor cache */
                if (y123 != NULL) { yline_cache123 = (atoi(y123) != 0) ? 1 : 0; }
                printf(" [patch123b] YLINE_CACHE = %d (%s)\n", yline_cache123,
                       yline_cache123 ? "patch98 y/z Poisson line factors built ONCE per GMRES call" : "off = rebuilt per Krylov vector");
                printf(" [patch121/122] LINE_W = %.3f ; SOR_SWEEPS = %d (%s) ; SOR_OMEGA = %.3f ; SOR_ORDER = %d (%s) ; SOR_FULLBLOCK = %d ; GUMMEL122 = %d (%s) GS_WEIGHT = %.3f\n",
                       line_w121, sor_sweeps121,
                       sor_sweeps121 ? "block SOR over the 7-point stencil, applied after the line corrections" : "off = shipped behaviour",
                       sor_omega121, sor_order121,
                       sor_order121 ? "wavefront: colour=(y+z) parity, Gauss-Seidel along x in place" : "red-black on (x+y+z) parity",
                       sor_fullblock121, gummel122,
                       gummel122 ? "Poisson-first: rhs of the carrier rows corrected by A_NV*deltaV, then carrier x-line re-solve" : "off",
                       gs_weight122); } }

            { const char *e93 = getenv("VSTEP0");                /* patch93 */
              if (e93 != NULL) { double v93 = strtod(e93, NULL); if (v93 > 1e-5 && v93 <= 5.0) vstep0_93 = v93; }
              V_step = vstep0_93;
              { const char *e93b = getenv("ITER0_BACKOFF");
                if (e93b != NULL) iter0_backoff93 = atoi(e93b) ? 1 : 0; }
              { const char *e93c = getenv("REWIND_CLAMP");
                if (e93c != NULL) rewind_clamp93 = atoi(e93c) ? 1 : 0; }
              { const char *e93d = getenv("GRADED_STRICT");
                if (e93d != NULL) graded_strict93 = atoi(e93d) ? 1 : 0; }
              printf(" [patch93] VSTEP0 = %.4g (initial V_step)  ITER0_BACKOFF = %d  REWIND_CLAMP = %d  GRADED_STRICT = %d\n",
                     vstep0_93, iter0_backoff93, rewind_clamp93, graded_strict93); }
              { const char *e96 = getenv("VSTEP_GROW"); if (e96) { double v96 = strtod(e96,NULL); if (v96 >= 1.0 && v96 <= 2.0) vstep_grow96 = v96; } }
              { const char *e96 = getenv("VSTEP_MAX");  if (e96) { double v96 = strtod(e96,NULL); if (v96 >= 1e-4 && v96 <= 5.0) vstep_max96  = v96; } }
              printf(" [patch96] VSTEP_GROW = %.2f  VSTEP_MAX = %.4g (default 1.0 = neutral; recipe 1.2 / 0.2)\n", vstep_grow96, vstep_max96);
              { const char *e97 = getenv("AND_DELAY"); if (e97) { int v97 = atoi(e97); if (v97 >= 0 && v97 <= 100) and_delay97 = v97; } }
              { const char *e97 = getenv("EXPLODE_RATIO"); if (e97) { double v97 = strtod(e97,NULL); if (v97 >= 1.05 && v97 <= 1e6) ExplosionRatio = v97; } }
              printf(" [patch97] AND_DELAY = %d (pure Newton until that ITER at each bias; 0 = previous)  EXPLODE_RATIO = %.4g (guard only; default 10)\n", and_delay97, ExplosionRatio);



prec_offdiag54=0;

enable_fpe();





            {   /* [patch83] refuse a mixed-NX build: sub.c / Poisson_Smoother.c size their arrays at compile time */
                size_t tg83 = ((size_t)NX << 40) | ((size_t)NY << 20) | (size_t)NZ;
                size_t ts83 = tcad_tag_sub(), tp83 = tcad_tag_ps();
                tag_geom83 = tg83;
                printf(" [patch83] geometry tags: JFNK4.c = %d/%d/%d   sub.c = %d/%d/%d   Poisson_Smoother.c = %d/%d/%d\n",
                       (int)NX, (int)NY, (int)NZ,
                       (int)(ts83 >> 40), (int)((ts83 >> 20) & 0xFFFFF), (int)(ts83 & 0xFFFFF),
                       (int)(tp83 >> 40), (int)((tp83 >> 20) & 0xFFFFF), (int)(tp83 & 0xFFFFF));
                if (ts83 != tg83 || tp83 != tg83) {
                    fprintf(stderr, "FATAL [patch83]: the object files were compiled with different NX/NY/NZ than JFNK4.c.\n"
                                    "                  Rebuild ALL sources together (same JFNK.h) - otherwise the exported\n"
                                    "                  profile files carry wrong dimensions. Aborting.\n");
                    return 1;
                }
                printf(" [patch83] geometry consistent (NX=%d NY=%d NZ=%d)\n", (int)NX, (int)NY, (int)NZ);
            }

 
    /* 文字列フラグの初期化（C89安全スタイル） */
    strcpy(oxFlag, "XO");
    strcpy(minFlag, " M");
	
	/* 1. 幾何学条件と物理係数の初期設定 */
	/* メモリ領域の一括確保 */
	init_data( &data);
	JFNK_GMRES_ALLOC( mJFNK);
	
/*18:29 2026年10月11日*/	
	/* ★【100万格子対応】アンダーソン加速用ワークメモリの一括確保 */
	{
		and_G_curr = (double*)malloc(TOTAL_DIM * sizeof(double));
		and_rhs    = (double*)calloc(mAndersonHist, sizeof(double));
		and_alpha  = (double*)calloc(mAndersonHist, sizeof(double));
		
		and_E  = (double **)malloc(mAndersonHist * sizeof(double *));
		and_dF = (double **)malloc(mAndersonHist * sizeof(double *));
		and_dG = (double **)malloc(mAndersonHist * sizeof(double *));
		for (int m = 0; m < mAndersonHist; m++) {
			and_E[m]  = (double *)calloc(mAndersonHist, sizeof(double));
			and_dF[m] = (double *)malloc(TOTAL_DIM * sizeof(double));
			and_dG[m] = (double *)malloc(TOTAL_DIM * sizeof(double));
		}
	}



    /* 2. メッシュ上でのPN接合の設定 */
	setPNjunction( &data);

    /* [patch111] GRADED MESH => normalise the OUTER acceptance gate automatically.
     * The shipped gate is an ABSOLUTE max|F| (1e-5 at V=0, 1e-4 elsewhere, x RES_TGT).  A Poisson row
     * carries 1/(hx*vol), so the same physical potential error reports a residual (hx_ref/hx)^2 times
     * larger at a fine face: on NX=512 + GRADED_X=4 (H_FINE=0.005, bulk 0.0339) the equilibrium solve
     * floored at max|F| = 1.351e-04 against a target of 1e-5 and NOT ONE bias point was accepted in 13
     * rewinds (measured build110/rmesh512/log.txt).  With patch101 the same mesh accepts 0.00 Vt in 8
     * iterations (measured build111/t_a_g512_norm/log.txt), and on NX=140 + GRADED_X=2 the sweep walks
     * from 0.62 Vt (t_c_g140_abs, RES_NORM=0) to 0.92 Vt (t_d_g140_hf020_norm).
     * So: graded profile AND RES_NORM unset  =>  RES_NORM = 1.  Uniform meshes are untouched (ratio 1.0)
     * and an explicit RES_NORM=0/1 always wins.  Threshold 1.5 ignores the token 2-level profiles.
     * ACCURACY WARNING printed below: the normalised target is a POTENTIAL-error bound (|F|/s ~ dV), so
     * the same number is looser than the legacy absolute gate at the coarse faces by mesh_sref111.
     * A low-bias current is only meaningful if RES_TGT is scaled down by about that factor. */
    if (mesh_hratio111 > 1.5) {
        if (!res_norm_set111) {
            res_norm101 = 1;
            printf(" [patch111] GRADED x-mesh: max(hx)/min(hx) = %.2f and RES_NORM unset -> RES_NORM = 1"
                   " (mesh-independent gate; patch101).\n", mesh_hratio111);
        } else {
            printf(" [patch111] GRADED x-mesh: max(hx)/min(hx) = %.2f, RES_NORM = %d as set explicitly.\n",
                   mesh_hratio111, res_norm101);
        }
        printf(" [patch111] target check: res_target x RES_TGT is %s; in patch101 units the coarse-face"
               " equivalent of the legacy ABSOLUTE gate is res_target/%.0f = %.2e.  The low-bias current"
               " needs RES_TGT of that order (measured: at RES_TGT=1 the 0.1-0.9 Vt currents still change"
               " sign between runs, i.e. they are residual noise, not diffusion current).\n",
               res_norm101 ? "NORMALISED (max|F|/s)" : "ABSOLUTE (legacy)",
               mesh_sref111, 1e-4/mesh_sref111);
    }

    /* 3. 解ベクトル U の初期化（初回0V熱平衡） */
	U = init_U( data);

    /* =====================================================================
     * [patch115] Anderson 履歴の確保タイミング修正 (報告済みリーク/範囲外書き込み)。
     *   以前は main() 冒頭で mAndersonHist(コンパイル既定 7) で G_hist/F_hist のポインタ配列を
     *   malloc していたが、AND_HIST (patch73, env, 0..8) の読み込みはその後。そのため
     *   AND_HIST=8 のとき 7 要素のブロックへ G_hist[7]/F_hist[7] を書き、
     *     ・下の行確保ループ (旧 3125-3126)
     *     ・履歴の玉突きシフト (G_hist[h]/F_hist[h])
     *     ・終了時の free ループ
     *   でヒープ範囲外書き込み/破壊を起こした(クラッシュはせず結果だけ壊れることもある)。
     *   ここで env 読込後に、実際の行数で確保する(パッチ106 と同じく NULL チェック付き)。
     *   AND_HIST 未設定なら 7 行で順序も大きさも従来と同一 → 挙動はビット一致。
     * ===================================================================== */
    {
        int need115 = (mAndersonHist > 0) ? mAndersonHist : 1;   /* AND_HIST=0 でも 1 枠確保 (malloc(0) 回避) */
        int q115;
        G_hist = (double **)malloc((size_t)need115 * sizeof(double *));
        F_hist = (double **)malloc((size_t)need115 * sizeof(double *));
        if (G_hist == NULL || F_hist == NULL) {
            printf(" [patch115] FATAL: cannot allocate the Anderson history pointers for %d rows - aborting\n", need115);
            exit(EXIT_FAILURE);
        }
        for (q115 = 0; q115 < need115; q115++) { G_hist[q115] = NULL; F_hist[q115] = NULL; }
        printf(" [patch115] Anderson history allocated AFTER AND_HIST: %d pointer rows (mAndersonHist=%d)\n",
               need115, mAndersonHist);
    }
    /* バッファ領域の確保 */
    for (m = 0; m < mAndersonHist; m++) {
        G_hist[m] = (double*)calloc(TOTAL_DIM, sizeof(double));
        F_hist[m] = (double*)calloc(TOTAL_DIM, sizeof(double));
    }
    F  = Falloc( TOTAL_DIM); 
    dU = Falloc( TOTAL_DIM); 
    U_trial = Falloc( TOTAL_DIM);
    F_tmp   = Falloc( TOTAL_DIM);
	
 
    

    printf("==================================================\n");
    printf(" 3D(%3d %3d %3d) JFNK TCAD BIAS SWEEP SOLVER START\n",NX,NY,NZ);
    printf("==================================================\n");

	if(loadDat("lastV.dat",&data,&V_start)){
		int loadResult = 0;
		loadResult += 1*load3d("lastphi.bin", U,      NX, NY, NZ);
		loadResult += 2*load3d("lastfn.bin",  U+N3,   NX, NY, NZ);
		loadResult += 4*load3d("lastfp.bin",  U+2*N3, NX, NY, NZ);
		if( loadResult != 7)
			V_start = 0.0;
			else {
				V_start += 0.1;
				cont_ok = 1;   /* patch39: lastV.dat + lastphi/lastfn/lastfp.bin all loaded (loadResult == 7) */
			}
		printf("loadResult %d\n",loadResult);
	}else{ 
		V_start = 0.0; 
	}
	/* patch38: V_START / V_END を環境変数で上書きする（既定 0.0 / 50.0）。
	   短い検証スイープをビルドし直抜きで走らせるため（従来は 66?67 行の固定値で、
	   env が効くのは実験系変種だけだった: §20.6）。lastV.dat からの再開より env が勝つ。
	   範囲外の値は警告して既定を使う（atof は不正文字列を 0.0 に読む点に注意）。 */
	{
		const char *vs_env = getenv("V_START");
		const char *ve_env = getenv("V_END");
		if (vs_env) {
			char *vs_e = NULL; double vs_v = strtod(vs_env, &vs_e); int vs_num = (vs_e != vs_env); while (vs_e && *vs_e == ' ') vs_e++; if (vs_e && *vs_e != '\0') vs_num = 0; if (vs_v < 0.0 || vs_v >= 1.0e6) vs_v = -1.0;
			if (vs_num && vs_v >= 0.0 && vs_v < 1.0e6) {
				if (vs_v > 0.0 && !cont_ok) {   /* patch39: V_START>0 needs lastV.dat + lastphi/lastfn/lastfp.bin */
					printf(" [patch39] V_START='%s' needs a continuation state (lastV.dat + last*.bin); none loaded -> starting at 0.00 Vt\n", vs_env);
					vs_v = 0.0;
				}
				V_start = vs_v;
			}
			else if (vs_num) printf(" [patch38] V_START='%s' is out of range; keeping %.2f Vt\n", vs_env, V_start);
			else printf(" [patch41] V_START='%s' is not a plain number; keeping %.2f Vt\n", vs_env, V_start);
		}
		if (ve_env) {
			char *ve_e = NULL; double ve_v = strtod(ve_env, &ve_e); int ve_num = (ve_e != ve_env); while (ve_e && *ve_e == ' ') ve_e++; if (ve_e && *ve_e != '\0') ve_num = 0; if (ve_v <= 0.0 || ve_v >= 1.0e6) ve_v = -1.0;
			if (ve_num && ve_v > V_start && ve_v < 1.0e6) V_end = ve_v;
			else if (ve_num) printf(" [patch38] V_END='%s' is not > V_START (%.2f Vt); keeping %.2f Vt\n", ve_env, V_start, V_end);
			else printf(" [patch41] V_END='%s' is not a plain number; keeping %.2f Vt\n", ve_env, V_end);
		}
		printf(" [patch38] sweep V_start = %.2f Vt -> V_end = %.2f Vt (%s)\n",
		       V_start, V_end, (vs_env || ve_env) ? "env applied" : "default");
	}

	if (V_start > 0.0) ramp_done = 1;   /* patch19(A): a restarted run already holds a continuation state */
	
	/* 全ステップ数の計算（進捗率 % の算出用） */
    {   /* patch39: one sweep = one IV file; sub.c:354 appends IV with "a+t" */
        FILE *iv0 = fopen("IV", "wt");
        if (iv0) fclose(iv0);
    }
    total_steps = (size_t)((V_end - V_start) / V_step) + 1;
    double V_last_ok = V_start;   /* patch45: last bias that actually converged (rewind anchor) */
    size_t rewind_cnt = 0;        /* patch45: step-back/retry cycles used so far */
    int    sweep_abort = 0;       /* patch45: set when the sweep must terminate */
    double *U_ok = NULL;          /* patch45b: U of the last converged bias step (rewind restores this) */
    double stall_res47 = 0.0;     /* patch47c: stall residual of the previous failed attempt */
    int    stall_same47 = 0;      /* patch47c: how often that exact value has repeated */
    double fail_bias111 = -1.0;   /* patch111b: bias the previous rewind re-approached  */
    double fail_vstep111 = -1.0;  /* patch111b: V_step that attempt used (fixed-point test) */
    current_step = 0;
	
    /* スイープアウター構造の開始 */
    for (V_bias = V_start; V_bias <= V_end + 1e-9; V_bias += V_step) {   /* patch40b: drift only, no overshoot past V_END */
		mcount = 0; // 連続Min数をクリア
        current_step++;
        /* patch41: V_step shrinks during the sweep (1.0 -> 0.1 -> 0.05, and is halved
           when a step is aborted), so the denominator computed once at V_step = 1.0
           printed [STEP 731/51] and Progress: 1433%. Recompute it from the CURRENT
           V_step every step: display only, the sweep grid itself is untouched. */
        {
            double rem41 = (V_end - V_bias) / V_step;
            total_steps = current_step + (rem41 > 0.0 ? (size_t)(rem41 + 0.5) : (size_t)0);
        }
//        if( fabs(V_end -V_bias)/fabs(V_end) < 0.05)
//			V_bias = V_end;
		
        /* 1. 現在の電圧ステップの進捗ヘッダーを表示 */
        printf("\n--------------------------------------------------\n");
        printf("[STEP %lu/~%lu]  Progress: %.1f%%  |  Bias Voltage: %.2f Vt (%.4f V)\n", 
               (unsigned long)current_step, (unsigned long)total_steps, 
               ((double)(current_step - 1) / total_steps) * 100.0,
               V_bias, V_bias * Vt);
        printf("--------------------------------------------------\n");

        /* 2. 新しいバイアス電圧に基づいて境界条件を再設定 */
#ifdef OMP
    #pragma omp parallel for collapse(1) \
	schedule(static,64)
#endif			
        for (i = 0; i < N3; i++) {
            if (data.is_boundary[i]) {
                size_t rem_x = i % NX;
                double C = data.doping[i];
                double n0 = (C + sqrt(C * C + 4.0)) / 2.0;
                double V_applied = (rem_x == 0) ? V_bias : 0.0;
                if (r_series84 != 0.0 && rem_x == 0) V_applied = V_bias - r_series84 * last_Iamp84 / Vt;   /* patch84: ohmic drop of the previous accepted current */

                data.V_fixed[i]  = V_applied + log(n0);
                data.fn_fixed[i] = V_applied;
                data.fp_fixed[i] = V_applied;

                U[i]          = data.V_fixed[i];
                U[i + N3]     = data.fn_fixed[i];
                U[i + 2 * N3] = data.fp_fixed[i];
            }
		}
			// ★【ここに挿入】内部格子点に対して、印加電圧 V_bias から 0V への「滑らかな傾き」を初期値として強制注入します！
        // これにより、JFNKがフラットなゼロ解（電流ゼロの罠）へ逃げる道を完全に遮断します。

		if (V_bias > 0.0 && !ramp_done) {   /* patch19(A): apply the linear fn/fp ramp only ONCE (it used to wipe the continuation state at every bias step) */
#ifdef OMP
#pragma omp parallel for collapse(3) schedule(static,64)
#endif
			for (size_t k = 0; k < NZ; k++) {
				for (size_t j = 0; j < NY; j++) {
					for(size_t i = 1; i < NX - 1; i++) {
						size_t idx = i + j * NX + k * NX * NY;
                        
                    // X座標の位置（i / (NX-1)）に応じて、V_bias から 0.0 へ直線的に傾きを与えます
						double weight = 1.0 - (double)i / (double)(NX - 1);
						double V_linear = V_bias * weight;

                    // 擬フェルミ電位に最初から傾きを持たせることで、多数キャリアのダムを決壊させます
						U[idx + N3]     = V_linear; // fn の初期傾き
						U[idx + 2 * N3] = V_linear; // fp の初期傾き
					}
				}
			}
			ramp_done = 1;                  /* patch19(A): no re-ramp for the remaining bias steps (true continuation) */
		}
		
//ng	
//solve_nonlinear_poisson(U, &data, 1.0, 1);  
	/* [patch111b] A rewind needs an anchor, but U_ok only existed after the FIRST accepted bias.
	 * Measured on NX=512 + GRADED_X=4 (fresh run, no lastV.dat): the first point already failed, so every
	 * retry printed "state restored (no saved state)", patch103-P2's disk reload reported FAILED, and the
	 * next attempt restarted from the partial iterate of the previous failure instead of the equilibrium
	 * state.  Adopt the state we are starting this sweep from as the anchor: U_ok == NULL is exactly
	 * "nothing has been accepted yet", so a converged state can never be overwritten by this. */
	if (U_ok == NULL) {
	    U_ok = Falloc(TOTAL_DIM);
	    if (U_ok != NULL) {
	        memcpy(U_ok, U, TOTAL_DIM * sizeof(double));
	        printf(" [patch111] %.2f Vt starting state adopted as the rewind anchor (no accepted point yet)\n", V_bias);
	    } else {
	        printf(" [patch111] cannot allocate the anchor (TOTAL_DIM = %.0f) - rewinds keep the old behaviour\n", (double)TOTAL_DIM);
	    }
	}
	int failed = 0;
hoge0:
	/* patch60: the retry path (goto hoge0) jumped over the boundary re-setting
	   block (2124-2144), so every halved V_step was solved against the electrode
	   potentials of the FIRST attempt of this bias cycle.  BND_RETRY=1 re-applies
	   them for the reduced bias.  Default 0 = previous behaviour exactly (a run
	   that never retries is bit-identical; see report section 47). */
	if (failed) {
	    static int bnd60 = -1;
	    /* [patch103-P2] the old disk reload below was gated on nl_retries == (size_t)-1,
	       which is unreachable (size_t is unsigned and nl_retries is reset to 0), so the
	       last converged state on disk was never reloaded.  Reload it here - BEFORE the
	       boundary re-application, so the anchor gets the new electrode potentials - and
	       only as a fallback, now that U_ok is saved at every accepted bias (P1). */
	    if (U_ok == NULL) {
	        int ld2 = 0; double V_anchor2 = 0.0;
	        if (loadDat("lastV.dat", &data, &V_anchor2)) {
	            ld2 += 1*load3d("lastphi.bin", U,      NX, NY, NZ);
	            ld2 += 2*load3d("lastfn.bin",  U+N3,   NX, NY, NZ);
	            ld2 += 4*load3d("lastfp.bin",  U+2*N3, NX, NY, NZ);
	        }
	        if (ld2 != 7) printf(" [patch103-P2] disk anchor reload FAILED\n");
	        else printf(" [patch103-P2] disk anchor reloaded at %.2f Vt\n", V_anchor2);
	    }
	    if (bnd60 < 0) {
	        const char *e60 = getenv("BND_RETRY");
	        /* [patch118a] 既定を 1 に反転。リトライ (goto hoge0) は 3296-3302 の電極再設定を飛び越える
	         * ため、既定 0 のままでは V_step を半減しても「失敗した高バイアスの電位」で解いていた
	         * (patch60 のコメント自身の記述どおり)。BND_RETRY=0 を明示すれば従来挙動に完全に戻せる。
	         * リトライが一度も起きない run はこのブロック (if (failed)) を通らないのでビット一致。 */
	        bnd60 = (e60 != NULL && atoi(e60) == 0) ? 0 : 1;
	        printf(" [patch118] BND_RETRY = %d (%s): retry %s the electrode potentials for the reduced V_bias\n",
	               bnd60, e60 ? "env" : "default 1 (patch118a)", (bnd60 ? "RE-APPLIES" : "SKIPS (legacy patch60 default 0)"));
	    }
	    if (bnd60) {
	        for (i = 0; i < N3; i++) {
	            if (data.is_boundary[i]) {
	                size_t rx60 = i % NX;
	                double c60 = data.doping[i];
	                double n060 = (c60 + sqrt(c60 * c60 + 4.0)) / 2.0;
	                double va60 = (rx60 == 0) ? V_bias : 0.0;
                if (r_series84 != 0.0 && rx60 == 0) va60 = V_bias - r_series84 * last_Iamp84 / Vt;   /* patch84: same correction on the retry path (patch60) */
	                data.V_fixed[i]  = va60 + log(n060);
	                data.fn_fixed[i] = va60;
	                data.fp_fixed[i] = va60;
	                U[i]          = data.V_fixed[i];
	                U[i + N3]     = data.fn_fixed[i];
	                U[i + 2 * N3] = data.fp_fixed[i];
	            }
	        }
	        printf(" [patch60] boundaries re-applied at retry bias %.4f Vt\n", V_bias);
	    }
	}
	if (sweep_abort) break;   /* patch45: the retry path never passes through the for-increment */
	if( 0 ){   /* [patch103-P2] superseded: this size_t test was never true; the reachable reload now sits at the top of the failed path */
		int loadResult = 0;
		if(loadDat("lastV.dat",&data,&V_start)){
			loadResult += 1*load3d("lastphi.bin", U,      NX, NY, NZ);
			loadResult += 2*load3d("lastfn.bin",  U+N3,   NX, NY, NZ);
			loadResult += 4*load3d("lastfp.bin",  U+2*N3, NX, NY, NZ);
		}
		if( loadResult != 7){
			printf(" RELOAD FAILED \n");
		}else{
			V_start += V_step;
			printf(" #### RELOAD %.2f step data #### \n",V_start);
			
		}
		failed = 0;
	} 
        /* 3. 新しい電圧の開始時に、古い電圧のアンダーソン履歴をリセット */
                resetAndersonHist(mAndersonHist, G_hist, F_hist,TOTAL_DIM);
                hist_valid = 0;
	/*
        for (m = 0; m < 2; m++) {
            memset(U_hist[m], 0, TOTAL_DIM * sizeof(double));
            memset(F_hist[m], 0, TOTAL_DIM * sizeof(double));
        }
*/
        /* 4. 非線形アウターループ（提示されたメインロジック） */
        converged = 0;
		last_res= 1e37;
        old_res = 1e37;
        min_res = 1e300;
		double eps = data.gamma;
		
//calc_rhs(  U, rho, &data, NX,NY,NX,eps);

// --- 修正箇所: ここから ---
        
        if (V_bias == 0.0 && nl_retries == 0 /*V_start*/) {
            // 【初回 0V ステップの鉄則】
            // 余計なスムーサーを回してSG法との辻褄を壊すのを防ぐため、
            // 完璧な理論上の電荷中性・平衡状態（fn = fp = 0.0）を全空間に強制します。
            #ifdef OMP
                #pragma omp parallel for schedule(static,64)
            #endif
            for (size_t i = 0; i < N3; i++) {
                double C  = data.doping[i];
                double n0 = (C + sqrt(C * C + 4.0)) / 2.0;
                
                if (data.is_boundary[i]) {
                    U[i]          = data.V_fixed[i];
                    U[i + N3]     = data.fn_fixed[i];
                    U[i + 2 * N3] = data.fp_fixed[i];
                } else {
                    U[i]          = log(n0); // 全空間で理想的なビルトイン電位
                    U[i + N3]     = 0.0;     // 完璧なフラット
                    U[i + 2 * N3] = 0.0;     // 完璧なフラット
                }
            }
        } else {
           // 【2ステップ目以降 (バイアス印加時)】
            // 前の電圧ステップの収束解が U に残っているため、それを初期値（継続法）とし、
            // 境界の急激な変化をマイルドにするために、非線形ポアソンを「1回だけ」回して高周波ノイズを消します。
// 絶対やるな。          
//solve_nonlinear_poisson(U, &data, 1.0, 1);  //やるとアウト
 hoge:           
            #ifdef OMP
                #pragma omp parallel for schedule(static,64)
            #endif
            for (size_t i = 0; i < N3; i++) {
                if (data.is_boundary[i]) {
                    U[i]          = data.V_fixed[i];// 境界（電極）は新しい電圧に更新
                    U[i + N3]     = data.fn_fixed[i];
                    U[i + 2 * N3] = data.fp_fixed[i];
                }
                // 内部点の fn, fp は前のステップの解をそのまま引き継ぐ（触らない）
            }
        }
        mcount = 0;
 
        double s_keep = 1.0;   /* ラインサーチ: 前反復で成功した歩幅を引き継ぐ */
        double res_best_step = 1e300;  /* patch18(i): best (lowest) max_res observed in this bias step */
        int    iter_best_step  = -1;   /* patch18(i): ITER that achieved res_best_step */
        double res_step0 = 0.0;      /* patch44: max_res seen at ITER 0 of this bias step (relative-target baseline) */
        int    dg_calls62 = 0, dg_mmax62 = 0, dg_mlast62 = 0;   /* patch62: GMRES counts inside this bias step */
        double dg_msum62 = 0.0, dg_resmax62 = 0.0, dg_resl2_62 = 0.0;
        double dg_est62 = 0.0, dg_beta62 = 0.0, dg_lsstep62 = 1.0, dg_corrmax62 = 0.0;
        int    dg_lsok62 = 0, dg_lsnok62 = 0;                   /* patch62: line-search accept / reject count */

// ########## MAIN iterration LOOP ################## //
		
		
	for (iter = 0; iter < Max_iter; iter++) {
            double max_res = 0.0;
            double res_mx_p = 0.0, res_mx_n = 0.0, res_mx_h = 0.0, res_l2 = 0.0;   /* patch46: residual breakdown by equation block + l2 */
            double tmp_max = 0.0;
            double max_Vdelta = 0.0;
			double max_Ndelta = 0.0;
			double max_Pdelta = 0.0;
            double V_limit = 2.0;   /* 1ステップの許容変化量（対数ダンピングの限度額）: ラインサーチ導入で緩和 */
            double N_limit = 0.5;
            double P_limit = 0.5;
            size_t max_idx = 0;
            size_t minflag = 0;
            double * RES U_next;
            /* 0V ステップだけは平衡解を厳密に要求する（平衡では SG フラックスは恒等的に 0） */
            double res_target = (V_bias == 0.0) ? 1e-5 : 1e-4;   

	    /* patch32: outer target 1e-4 -> 1e-5 (evidence: 1.00 Vt terminal current moved 8.18e-4 
               rel; face-current mismatch (faceMid-face0)/face0 8.18e-4 -> 7.71e-7; V>=5 unchanged below 1e-9; cost +8.8% at 0-50 Vt).
               patch26: equilibrium floor is roundoff-limited (eps*p*4/dx^2 ~ 8e-9); 1e-8 was unreachable -> accept at eps_V~2.5e-9 Vt 
            */

             res_target *= res_tgt80;   /* patch80: mesh/tolerance normalisation knob (default 1.0 -> identical to previous behaviour) */

            if (rel_res > 0.0 && res_step0 > 0.0) {   /* patch44: relative floor; default inert */
                double rr_t = rel_res * res_step0;
                if (rr_t > res_target) res_target = rr_t;
            }			
            ComputeResidual_SG(U, F, &data);
							
	double h2 = data.dx * data.dx;	
	double g  = data.gamma;
	double max_diagV = 0.0;
            /* patch63: the band table below assigns V_step on EVERY attempt, including the retries
               reached through "goto hoge0", so the halving in the failure path (V_step /= 2.0,
               VSTEP_MIN) is erased after one attempt - measured: NX=104 printed "V_step 0.025" 13
               times, NX=120 printed "0.050" 12 times (report section 47.2).  STEP_KEEP=1 keeps the
               smaller (halved) step while a retry is in progress; default 0 = previous behaviour. */
            double step_pre63 = V_step, band_wanted63 = V_step;
            if (stepkeep63 < 0) {
                const char *e63 = getenv("STEP_KEEP");
                stepkeep63 = (e63 != NULL && atoi(e63) != 0) ? 1 : 0;
                printf(" [patch63] STEP_KEEP = %d (%s)\n", stepkeep63, e63 ? "env" : "default 0 = previous behaviour");
            }
			if( V_bias > 40.0){
			if (!(vstep_grow96 > 1.0 && V_step > 0.05)) V_step = 0.05;   /* patch96: the band is a floor unless the step was grown */
				if (stepkeep63 && failed && V_step > step_pre63) { band_wanted63 = V_step; V_step = step_pre63; printf(" [patch63] retry keeps V_step=%.4f (band wanted %.4f at %.2f Vt)\n", V_step, band_wanted63, V_bias); }
				AndersonClip =  0.2;
				V_limit = 0.05;   /* 対数ダンピングの限度額（唯一のブレーキ） */
				N_limit = 0.05;
				P_limit = 0.05;
			}else if( V_bias > 18.0){
			if (!(vstep_grow96 > 1.0 && V_step > 0.05)) V_step = 0.05;   /* patch96: the band is a floor unless the step was grown */
				if (stepkeep63 && failed && V_step > step_pre63) { band_wanted63 = V_step; V_step = step_pre63; printf(" [patch63] retry keeps V_step=%.4f (band wanted %.4f at %.2f Vt)\n", V_step, band_wanted63, V_bias); }
				AndersonClip = 5.0; //1
				V_limit = 0.2;
				N_limit = 1.0;
				P_limit = 1.0;
			}else if( V_bias > 9.0){
			if (!(vstep_grow96 > 1.0 && V_step > 0.1)) V_step = 0.1;   /* patch96: the band is a floor unless the step was grown */
				if (stepkeep63 && failed && V_step > step_pre63) { band_wanted63 = V_step; V_step = step_pre63; printf(" [patch63] retry keeps V_step=%.4f (band wanted %.4f at %.2f Vt)\n", V_step, band_wanted63, V_bias); }
				AndersonClip = 3.0;
				V_limit = 0.2;
				N_limit = 0.2;
				P_limit = 0.2;
			}else if( V_bias > 7.0){
				/* patch17(c): tighten the potential step above 7 Vt (was 2.0) */
				AndersonClip = 1.0;
				V_limit = 0.5;
				N_limit = 0.2;  /* patch18(ii): fn hard cap = 3*0.2 = 0.6 Vt above 7 Vt */
				P_limit = 0.2;  /* patch18(ii): fp hard cap = 3*0.2 = 0.6 Vt above 7 Vt */
			}else{
				AndersonClip = 1.0;
				V_limit = 2.0;
				N_limit = 1.0;
				P_limit = 1.0;
			}
		// ★【修正ポイント①】U_next はここで確実に一括確保する（分岐内でのmalloc漏れを防ぐ）
            U_next = Falloc(TOTAL_DIM); //(double*)malloc(TOTAL_DIM * sizeof(double));


            for (i = 0; i < TOTAL_DIM; i++) {
				size_t g = i % N3;
								if (!data.is_boundary[g]) { 										double sc101 = res_norm101 ? RowScale101(g, &data) : 1.0;   /* patch101 */                                        double fv46 = fabs(F[i]) / sc101; 										if (fv46 > max_res) max_res = fv46; 										if (i < N3)          { if (fv46 > res_mx_p) res_mx_p = fv46; } 										else if (i < 2*N3)   { if (fv46 > res_mx_n) res_mx_n = fv46; } 										else                 { if (fv46 > res_mx_h) res_mx_h = fv46; } 										res_l2 += F[i] * F[i]; 								}
            }
            if (iter == 0) res_step0 = max_res;   /* patch44 */

		
            /* あなたが作成されたフラグ処理 */
            oxc = (max_res <= old_res) ? oxFlag[1] : oxFlag[0];// O : X
            prev_res = old_res;   /* 1つ前の反復の残差（爆発検知はこれと比較する） */
            old_res = max_res;
            
            if (max_res <= min_res) {
                minflag = 1; 
				mcount++;
                min_res = max_res; 
            }else{
				mcount=0;
			}
            /* ---- patch18(i): remember the best iterate of this step, for rollback ---- */
            if (U_best_step == NULL) U_best_step = Falloc(TOTAL_DIM);
            if (max_res < res_best_step) {
                res_best_step = max_res;
                iter_best_step = iter;
                memcpy(U_best_step, U, TOTAL_DIM * sizeof(double));
            }
            
            for (i = 0; i < TOTAL_DIM; i++) {
                if (fabs(F[i]) > tmp_max) { 
                    tmp_max = fabs(F[i]); 
                    max_idx = i; 
                }
            }
            //printf("mdV = %8.3e ", max_diagV);
            /* 格子点位置とフラグの状態表示 */
			size_t mgn;
            if (max_idx < N3){ 
				dispFlag(iter, max_res,last_res,"||Poisson|| ",max_idx,oxc,minFlag[minflag],mcount);
                mgn = max_idx; 
            }else if (max_idx < 2*N3) {
				dispFlag(iter, max_res,last_res,"|[電子連続] 点 ",max_idx-N3,oxc,minFlag[minflag],mcount);
               mgn = max_idx -N3;
            }else {
				dispFlag(iter, max_res,last_res,"|[正孔連続] 点 ",max_idx-2*N3,oxc,minFlag[minflag],mcount);
				mgn = max_idx -2*N3;
			}
			long I,J,K,M;
			M = mgn;
			K = M / (NX*NY); 
			J = (M - K*(NX*NY))/NX;
			I = M-K*(NX*NY)-(J*NX);
			printf(" U[%ld,%ld,%ld] (φ, φn, φp) = %8.3e %8.3e %8.3e\n",
						I,J,K,U[mgn], U[mgn+N3], U[mgn+2*N3]);
            if (jac_diag50) {   /* patch50: the analytic diagonal block at this node */
                size_t gi50 = mgn, ii50 = gi50 % NX;
                double Vw50 = U[gi50], fnw50 = U[gi50 + N3], fpw50 = U[gi50 + 2 * N3];
                double nw50 = fmax(1e-15, fmin(safe_exp(Vw50 - fnw50), 1e12));
                double pw50 = fmax(1e-15, fmin(safe_exp(fpw50 - Vw50), 1e12));
                double cy50 = 1.0/(data.dy*data.dy), cz50 = 1.0/(data.dz*data.dz);
                double cxp50 = 1.0/(data.hx[ii50]        * data.vol[ii50]);
                double cxm50 = 1.0/(data.hx[ii50 ? ii50-1 : 0] * data.vol[ii50]);
                double Vn50[6], cc50[6] = {cxp50, cxm50, cy50, cy50, cz50, cz50};
                double Sn50 = 0.0, Sp50 = 0.0, srh50 = nw50 * pw50 / TauSRH;
                if (srh_sign73) srh50 = -srh50;   /* patch73: same for the JAC_DIAG analytic block */
                int q50;
                Vn50[0] = U[gi50 + 1];          Vn50[1] = U[gi50 - 1];
                Vn50[2] = (J + 1 < (long)NY) ? U[gi50 + NX] : Vw50;
                Vn50[3] = (J > 0)             ? U[gi50 - NX] : Vw50;
                Vn50[4] = (K + 1 < (long)NZ)  ? U[gi50 + NX*NY] : Vw50;
                Vn50[5] = (K > 0)             ? U[gi50 - NX*NY] : Vw50;
                for (q50 = 0; q50 < 6; q50++) {
                    double dV50 = Vw50 - Vn50[q50];
                    Sn50 += cc50[q50] * Bernoulli( dV50);
                    Sp50 += cc50[q50] * Bernoulli(-dV50);
                }
                {
                    double j00 = (-(cxp50 + cxm50) - 2.0*(cy50 + cz50)) - data.gamma * (nw50 + pw50);
                    double j01 =  data.gamma * nw50,  j02 =  data.gamma * pw50;
                    double j11 = -nw50 * Sn50 + srh50, j12 = -srh50;
                    double j21 =  srh50,               j22 =  pw50 * Sp50 - srh50;
                    double det50 = j00 * (j11 * j22 - j12 * j21);
                    double dmin = fabs(j00), dmax = fabs(j00), r50;
                    if (fabs(j11) < dmin) dmin = fabs(j11);
                    if (fabs(j22) < dmin) dmin = fabs(j22);
                    if (fabs(j11) > dmax) dmax = fabs(j11);
                    if (fabs(j22) > dmax) dmax = fabs(j22);
                    r50 = dmin / (dmax > 0.0 ? dmax : 1.0);
                    printf(" [patch50] block i=%ld: J00=%9.3e J11=%9.3e J22=%9.3e | off: Vn=%8.2e Vp=%8.2e np=%8.2e pn=%8.2e\n",
                           (long)ii50, j00, j11, j22, j01, j02, j12, j21);
                    printf(" [patch50]          det=%9.3e  diag_min/diag_max=%.3e  n=%.3e p=%.3e  cxp=%.3e cxm=%.3e\n",
                           det50, r50, nw50, pw50, cxp50, cxm50);
                }
            }   

            /* 修正後：残差が1e-4未満、または残差が1e-1以下かつ解の最大変化量が5e-5未満なら合格 */
            if (max_res < res_target || (res_target > 1e-7 && max_res < res_target &&   /* patch20(a): the 1e-3 (MAXRES) loophole closed */ max_Vdelta < 5e-5 && max_Ndelta < 5e-5 && max_Pdelta < 5e-5 && iter > 5)) {
                 converged = 1;
	   Free(U_next); // 収束脱出時の解放漏れを防ぐ
                 break;
            }

            //* --- 修正後：75,000次・膠着打破精密モード --- */
            // 残差の 5% ではなく、「0.1% (0.001)」という極限の精度まで GMRES に探索を強制します
            data.tol_krylov = 0.1*tol_krylov112;   /* patch20(b): Krylov stop criterion tightened with the outer tolerance; patch112: 0.1x the env-set base */   /* ★C: 初期残差 beta に対する相対（絶対値 0.1 クリップは廃止） */

            if (ew_krylov55) {   /* patch55: Eisenstat-Walker forcing term for the inner solve */
                if (nl_retries > 0) {
                    /* patch58: mode 1 = retry tol, mode 2/3 = 1e-5 */
                    /* patch95: the mode-1 retry tol is env-tunable (EW_RETRY_TOL, default 1e-7 = unchanged) */
                    data.tol_krylov = (ew_krylov55 == 1) ? ew_retry95 : 0.1*tol_krylov112;   /* patch112: ratio kept */
                } else if (iter == 0 || max_res > 1.0) {
                    data.tol_krylov = ew_etamax95;   /* far from the solution: coarse (patch95: bound env-ized) */
                    prev_res95 = max_res;
                } else {
                    double eta55;
                    if (ew_krylov55 == 3) {   /* patch95: classical Eisenstat-Walker eta_k = EW_GAMMA*|F_k|/|F_{k-1}| */
                        eta55 = (prev_res95 > 0.0) ? ew_gamma95 * max_res / prev_res95 : ew_etamax95;
                    } else {
                        eta55 = 0.1 * sqrt(max_res);
                    }
                    if (eta55 < ew_etamin95) eta55 = ew_etamin95;
                    if (eta55 > ew_etamax95) eta55 = ew_etamax95;
                    data.tol_krylov = eta55;
                    prev_res95 = max_res;   /* patch95: chain history for mode 3 (reset at iter==0) */
                }
                if (iter == 0)
                    printf(" [patch55] EW forcing term at %.2f Vt: tol_krylov = %.1e (nonlinear max_res %.3e, retries %lu)\n",
                           V_bias, data.tol_krylov, max_res, (unsigned long)nl_retries);
            }
            memset(dU, 0, TOTAL_DIM * sizeof(double));
            int actual_mJFNK = JFNK_GMRES_20( mJFNK, U, F, dU, &data);

            if (true_res87 > 0) {                                 /* patch87: verify the inner solve against the TRUE residual */
                double fr87 = TrueLinearResidual87(U, F, dU, &data, NULL);
                if (fr87 > data.tol_krylov) {
                    if (r_scratch87 == NULL) {
                        r_scratch87  = (double *)malloc(TOTAL_DIM * sizeof(double));
                        y_scratch87  = (double *)malloc(TOTAL_DIM * sizeof(double));
                        du_scratch87 = (double *)malloc(TOTAL_DIM * sizeof(double));
                    }
                    if (r_scratch87 != NULL && y_scratch87 != NULL && du_scratch87 != NULL) {
                        memcpy(du_scratch87, dU, TOTAL_DIM * sizeof(double));
                        int cyc87 = 0;
                        while (fr87 > data.tol_krylov && cyc87 < true_res87) {
                            TrueLinearResidual87(U, F, du_scratch87, &data, r_scratch87);   /* r = F + J dU_acc */
                            memset(y_scratch87, 0, TOTAL_DIM * sizeof(double));
                            int my87 = JFNK_GMRES_20(mJFNK, U, r_scratch87, y_scratch87, &data);  /* J y = -r */
                            actual_mJFNK += my87;
                            dg_restarts87++;
                            cyc87++;
#ifdef OMP
                            #pragma omp parallel for schedule(static,64)
#endif
                            for (size_t t87c = 0; t87c < TOTAL_DIM; t87c++) du_scratch87[t87c] += y_scratch87[t87c];
                            fr87 = TrueLinearResidual87(U, F, du_scratch87, &data, NULL);
                        }
                        memcpy(dU, du_scratch87, TOTAL_DIM * sizeof(double));
                        printf(" [patch87] true linear residual %.3e / max|F| (Arnoldi estimate %.3e, tol %.1e) after %d restart(s)\n",
                               fr87, diag_gmres_est62, data.tol_krylov, cyc87);
                    }
                }
            }
            /* patch62: per-bias-step diagnostics; DIAG_DAT=0 (default) leaves every path inert */
            if (diag_dat62 < 0) {
                const char *e62 = getenv("DIAG_DAT");
                int v62 = (e62 != NULL) ? atoi(e62) : 0;
                if (v62 < 0 || v62 > 2) v62 = 0;
                diag_dat62 = v62;
                printf(" [patch62] DIAG_DAT = %d (%s)\n", diag_dat62, e62 ? "env" : "default 0 = no .dat diagnostics");
            }
            if (diag_dat62 > 0) {
                dg_calls62++;
                dg_msum62 += (double)actual_mJFNK;
                if (actual_mJFNK > dg_mmax62) dg_mmax62 = actual_mJFNK;
                dg_mlast62 = actual_mJFNK;
                dg_resmax62 = max_res;
                dg_resl2_62 = res_l2;
                dg_est62  = diag_gmres_est62;
                dg_beta62 = diag_gmres_beta62;
            }
            //if( actual_mJFNK == mJFNK)
			//	actual_mJFNK = JFNK_GMRES_20( mJFNK/2, U, F, dU, &data);
            // ★【修正ポイント②】分岐条件の整理とアンダーソンリセット時のメモリ安全書き込み
            if (iter == 0 || (iter % 200 == 0) || (and_delay97 > 0 && (int)iter <= and_delay97)) {   /* patch97: AND_DELAY = pure Newton + fresh history for the first delay iterations of each bias */
				printf("\n Anderson reseted \n");	
#ifdef OMP
    #pragma omp parallel for collapse(1) \
	schedule(static,64)
#endif			
                 for (i = 0; i < TOTAL_DIM; i++) 
					 U_next[i] = U[i] + 1.00 * dU[i];   /* patch30i: Anderson reset ?? 100% ? */
                 for (m = 0; m < mAndersonHist; m++) {
                     memset(G_hist[m], 0, TOTAL_DIM * sizeof(double));
                     memset(F_hist[m], 0, TOTAL_DIM * sizeof(double));
                 }
                 hist_valid = 0;
            } else if(iter > 1 && max_res > prev_res * ExplosionRatio){
				// 残差が直前ステップの10倍以上に爆発した場合、アンダーソンが異常振動したとみなす
					printf("\n [Warning] Residual explosion detected. Resetting Anderson History... \n");
/* 修正前 */
// Apply_Anderson_Acceleration_M2(&data, U, F, dU, U_hist, F_hist, iter, U_next);
/* 修正後 */
#ifdef OMP
    #pragma omp parallel for schedule(static,64)
#endif              // 今回のステップはアンダーソンをスキップし、安全な極小ニュートンステップにする
					for (i = 0; i < TOTAL_DIM; i++) {
                        U_next[i] = U[i] + 0.1 * dU[i]; // 安全な極小ニュートンステップ
					}
                    for (m = 0; m < mAndersonHist; m++) {
                        memset(G_hist[m], 0, TOTAL_DIM * sizeof(double));
                        memset(F_hist[m], 0, TOTAL_DIM * sizeof(double));
                    }
                    hist_valid = 0;

			} else {
					// 通常時はアンダーソン加速を適用
                    Apply_Anderson_Acceleration_Generic(&data, U, F, dU, \
                                        G_hist, F_hist, hist_valid, U_next);
				//	for (i = 0; i < TOTAL_DIM; i++) {
                //        U_next[i] = U[i] + 0.05 * dU[i]; // 安全な極小ニュートンステップ
				//	}
			}
			// 残差の退避（次のステップ用）
			old_res = max_res;
			last_res= max_res;
			// クランプ処理（VSTEP, NSTEP, PSTEP）
						/* ================================================================= *
			 * 2. 【物理制限版】Scharfetter対数ダンピング（バンク制限）の適用
			 *    無理な一律固定チョップを完全に撤廃。
			 *    1ステップの変化量を物理的に安全な特性電圧（限度額）に沿って対数的に減衰。
			 * ================================================================= */
			max_Vdelta = 0.0;
			max_Ndelta = 0.0;
			max_Pdelta = 0.0;
			if (damp_mode56 == 2) {   /* [patch126a] Bank-Rose: alpha = 1/(1 + K*rho), direction preserved */
				double rawMaxV = 0.0, rawMaxN = 0.0, rawMaxP = 0.0;
				double rho26 = 0.0, alpha26 = 1.0;
#ifdef OMP
    #pragma omp parallel for reduction(max:rawMaxV) reduction(max:rawMaxN) reduction(max:rawMaxP) schedule(static,64)
#endif
				for (i = 0; i < N3; i++) {
					double a26, b26, c26;
					if (data.is_boundary[i]) continue;
					a26 = fabs(U_next[i] - U[i]);
					b26 = fabs(U_next[i + N3] - U[i + N3]);
					c26 = fabs(U_next[i + 2 * N3] - U[i + 2 * N3]);
					if (a26 > rawMaxV) rawMaxV = a26;
					if (b26 > rawMaxN) rawMaxN = b26;
					if (c26 > rawMaxP) rawMaxP = c26;
				}
				if (V_limit > 0.0 && rawMaxV / V_limit > rho26) rho26 = rawMaxV / V_limit;
				if (N_limit > 0.0 && rawMaxN / N_limit > rho26) rho26 = rawMaxN / N_limit;
				if (P_limit > 0.0 && rawMaxP / P_limit > rho26) rho26 = rawMaxP / P_limit;
				alpha26 = 1.0 / (1.0 + br_k126 * rho26);          /* rho = 0 -> alpha = 1 (no damping) */
				/* safety: the hard bound of patch17(a) is kept, so an alpha can never leave a
				 * component beyond HardCapK * limit even if K is set very small. */
				if (alpha26 * rawMaxV > HardCapK * V_limit) alpha26 = (rawMaxV > 0.0) ? (HardCapK * V_limit / rawMaxV) : alpha26;
				if (alpha26 * rawMaxN > HardCapK * N_limit) alpha26 = (rawMaxN > 0.0) ? (HardCapK * N_limit / rawMaxN) : alpha26;
				if (alpha26 * rawMaxP > HardCapK * P_limit) alpha26 = (rawMaxP > 0.0) ? (HardCapK * P_limit / rawMaxP) : alpha26;
				if (alpha26 < 1.0) {
					br_applies126++;
#ifdef OMP
    #pragma omp parallel for schedule(static,64)
#endif
					for (i = 0; i < N3; i++) {
						if (data.is_boundary[i]) continue;
						U_next[i]          = U[i]          + alpha26 * (U_next[i]          - U[i]);
						U_next[i + N3]     = U[i + N3]     + alpha26 * (U_next[i + N3]     - U[i + N3]);
						U_next[i + 2 * N3] = U[i + 2 * N3] + alpha26 * (U_next[i + 2 * N3] - U[i + 2 * N3]);
					}
					printf(" [patch126a] Bank-Rose K=%.3f raw(V,fn,fp)=%.3e %.3e %.3e rho=%.4f alpha=%.4f -> max(V,fn,fp)=%.3e %.3e %.3e\n",
					       br_k126, rawMaxV, rawMaxN, rawMaxP, rho26, alpha26,
					       alpha26 * rawMaxV, alpha26 * rawMaxN, alpha26 * rawMaxP);
				}
				max_Vdelta = alpha26 * rawMaxV;
				max_Ndelta = alpha26 * rawMaxN;
				max_Pdelta = alpha26 * rawMaxP;
			}
			else if (damp_mode56) {   /* patch56: direction-preserving global damping (the per-component loop below is skipped) */
				double rawMaxV = 0.0, rawMaxN = 0.0, rawMaxP = 0.0;
				double limV = HardCapK * V_limit, limN = HardCapK * N_limit, limP = HardCapK * P_limit;
				double ratio56 = 0.0, alpha56 = 1.0;
#ifdef OMP
    #pragma omp parallel for reduction(max:rawMaxV) reduction(max:rawMaxN) reduction(max:rawMaxP) schedule(static,64)
#endif
				for (i = 0; i < N3; i++) {
					double a56, b56, c56;
					if (data.is_boundary[i]) continue;
					a56 = fabs(U_next[i] - U[i]);
					b56 = fabs(U_next[i + N3] - U[i + N3]);
					c56 = fabs(U_next[i + 2 * N3] - U[i + 2 * N3]);
					if (a56 > rawMaxV) rawMaxV = a56;
					if (b56 > rawMaxN) rawMaxN = b56;
					if (c56 > rawMaxP) rawMaxP = c56;
				}
				if (limV > 0.0 && rawMaxV / limV > ratio56) ratio56 = rawMaxV / limV;
				if (limN > 0.0 && rawMaxN / limN > ratio56) ratio56 = rawMaxN / limN;
				if (limP > 0.0 && rawMaxP / limP > ratio56) ratio56 = rawMaxP / limP;
				if (ratio56 > 1.0) {
					alpha56 = (1.0 + log(ratio56)) / ratio56;   /* smooth log damping of the whole direction */
					if (alpha56 > 1.0) alpha56 = 1.0;
					if (alpha56 < 1.0 / ratio56) alpha56 = 1.0 / ratio56;   /* never exceed the hard bound */
				}
				if (alpha56 < 1.0) {
#ifdef OMP
    #pragma omp parallel for schedule(static,64)
#endif
					for (i = 0; i < N3; i++) {
						if (data.is_boundary[i]) continue;
						U_next[i]          = U[i]          + alpha56 * (U_next[i]          - U[i]);
						U_next[i + N3]     = U[i + N3]     + alpha56 * (U_next[i + N3]     - U[i + N3]);
						U_next[i + 2 * N3] = U[i + 2 * N3] + alpha56 * (U_next[i + 2 * N3] - U[i + 2 * N3]);
					}
					printf(" [patch56] DAMP_MODE raw(V,fn,fp)=%.3e %.3e %.3e ratio=%.3f alpha=%.4f -> max(V,fn,fp)=%.3e %.3e %.3e\n",
					       rawMaxV, rawMaxN, rawMaxP, ratio56, alpha56,
					       alpha56 * rawMaxV, alpha56 * rawMaxN, alpha56 * rawMaxP);
				}
				max_Vdelta = alpha56 * rawMaxV;
				max_Ndelta = alpha56 * rawMaxN;
				max_Pdelta = alpha56 * rawMaxP;
			}

			{
				/* 高注入領域（40 Vt以上）では非線形性が極限に達するため、
				   ブレーキの感度（制限閾値）を自動でタイトに自動調整します */
				/* 限度額 V_limit / N_limit / P_limit は上の V_bias スイッチで一元的に設定 */

#ifdef OMP
    #pragma omp parallel for reduction(max:max_Vdelta) reduction(max:max_Ndelta) reduction(max:max_Pdelta) schedule(static,64)
#endif
				for (i = damp_mode56 ? N3 : 0; i < N3; i++) {   /* patch56: empty in DAMP_MODE=1 */
					if (data.is_boundary[i]) continue; /* 電極（境界）は固定値のため制限不要 */

					/* --- ① 電位 V の制限 --- */
					double dV = U_next[i] - U[i];
					if (dV > V_limit)       dV = V_limit * (1.0 + log(dV / V_limit));
					else if (dV < -V_limit) dV = -V_limit * (1.0 + log(-dV / V_limit));
					/* patch17(a): log compression alone is NOT a bound (raw dU ~1e17 became 79.5 Vt) */
					if (dV >  HardCapK*V_limit)       dV =  HardCapK*V_limit;
					else if (dV < -HardCapK*V_limit)  dV = -HardCapK*V_limit;
					
					if (fabs(dV) > max_Vdelta) max_Vdelta = fabs(dV);
					U_next[i] = U[i] + dV;

					/* --- ② 電子擬フェルミ準位 fn の制限 --- */
					double dfn = U_next[i + N3] - U[i + N3];
					if (dfn > N_limit)       dfn = N_limit * (1.0 + log(dfn / N_limit));
					else if (dfn < -N_limit) dfn = -N_limit * (1.0 + log(-dfn / N_limit));
					/* patch17(a): log compression alone is NOT a bound (raw dU ~1e17 became 79.5 Vt) */
					if (dfn >  HardCapK*N_limit)       dfn =  HardCapK*N_limit;
					else if (dfn < -HardCapK*N_limit)  dfn = -HardCapK*N_limit;
					
					if (fabs(dfn) > max_Ndelta) max_Ndelta = fabs(dfn);
					U_next[i + N3] = U[i + N3] + dfn;

					/* --- ③ 正孔擬フェルミ準位 fp の制限 --- */
					double dfp = U_next[i + 2 * N3] - U[i + 2 * N3];
					if (dfp > P_limit)       dfp = P_limit * (1.0 + log(dfp / P_limit));
					else if (dfp < -P_limit) dfp = -P_limit * (1.0 + log(-dfp / P_limit));
					/* patch17(a): log compression alone is NOT a bound (raw dU ~1e17 became 79.5 Vt) */
					if (dfp >  HardCapK*P_limit)       dfp =  HardCapK*P_limit;
					else if (dfp < -HardCapK*P_limit)  dfp = -HardCapK*P_limit;
					
					if (fabs(dfp) > max_Pdelta) max_Pdelta = fabs(dfp);
					U_next[i + 2 * N3] = U[i + 2 * N3] + dfp;
				}
			}

            /* 【対策①】ここにあった一律固定チョップ（MAX_VSTEP / MAX_NSTEP / MAX_PSTEP）は、
               直前の対数ダンピングと直列で衝突し、ニュートン法本来の2次収束を微小ステップに
               潰していた（膠着の主因）。ここでは上書きせず、変化量の制限は対数ダンピング1本に
               一本化する。max_Vdelta / max_Ndelta / max_Pdelta はダンピング側で既に計測済み。 */

            if(max_res < res_target)               /* patch20(a): exit gate was res_target*100 = 1e-2 */
                if (max_Vdelta < 1e-5 && max_Ndelta<1e-3 && max_Pdelta<1e-3 && iter > 2) {
                    converged = 1;
                    Free(U_next);
                    break;
                }
            // ★【修正後】過去の履歴を1つずつ奥へずらす（玉突き処理）
            // G_hist[0]が最も古く、G_hist[mAndersonHist-1]が常に「1個前の最新ステップ」。
            // 保存するのは解 U ではなく不動点 G(x_iter) = U_iter + dU_iter である。
            // (dU はこの時点でまだ本反復のニュートン修正量なので、そのまま使える)
            /* ★ラインサーチ: 試行残差が現在残差より小さくなるまで歩幅 s を半減させる。
               多重ダンピング(0.01/0.05/beta/対数)に代わる唯一の安全装置。 */
            {
                /* [patch126b] LS_RESET=1 (有効時 only): 前の反復から減衰した s_keep を引き継ぐと
                 * 平坦面で s が 2^-6 ずつ 0 へ向かい (実測: g50_sor の s 中央値 0.125・最小 0.0005、
                 * line-search イベント 309 件)、patch61 の LS_SMIN で no-descent 扱い -> rollback に
                 * なる。Bank-Rose 形式で歩幅自体が上限付きなら每反復 s=1 から探索してよい。 */
                double s_ls = (ls_mode126 && ls_reset126) ? 1.0 : s_keep;
                double res_best = ls_merit2 ? sqrt(res_l2 / (double)TOTAL_DIM) : max_res;   /* patch46: initial merit */
                int ls_ok = 0;          /* patch18(i): did some s strictly improve the residual? */
                double max_step = 0.0;   /* 歩幅ゼロならラインサーチ不要（残差評価1回分の節約） */
                for (int t = 0; t < TOTAL_DIM; t++) {
                    size_t gg2 = t % N3;
                    if (data.is_boundary[gg2]) continue;
                    double st = fabs(U_next[t] - U[t]);
                    if (st > max_step) max_step = st;
                }
                if (max_step < 1e-14) {
                    s_keep = 1.0;
                    ls_ok = 1;   /* patch18(i): step is zero -> nothing to reject */
                } else
                for (int ls = 0; ls < 6; ls++) {
#ifdef OMP
                    #pragma omp parallel for schedule(static,64)
#endif
                    for (i = 0; i < TOTAL_DIM; i++)
                        U_trial[i] = U[i] + s_ls * (U_next[i] - U[i]);
                    ComputeResidual_SG(U_trial, F_tmp, &data);
                    double res_try = 0.0, res_try2 = 0.0;   /* patch46: l2 for LS_MERIT=1 */
                    for (i = 0; i < TOTAL_DIM; i++) {
                        size_t gg = i % N3;
                    if (!data.is_boundary[gg]) {
                        double fv46 = fabs(F_tmp[i]) / (res_norm101 ? RowScale101(gg, &data) : 1.0);   /* patch101 */
                        if (fv46 > res_try) res_try = fv46;
                        res_try2 += F_tmp[i] * F_tmp[i];   /* patch46 */
                    }
                    }
                    double merit_try46 = ls_merit2 ? sqrt(res_try2 / (double)TOTAL_DIM) : res_try;   /* patch46 */
                    /* [patch126b] LS_MODE=1: 単調減少要求を LS_TOL の相対許容幅だけ緩める。
                     * 基準はあくまでこの反復で見た最良 merit (res_best) なので、受け入れは
                     * 「最大でも res_best*(1+LS_TOL)」に限定され、発散側の開き方は制限される。
                     * res_best は改善時にだけ更新されるため、試行が悪化しても基準は悪化しない。 */
                    double accept126 = ls_mode126 ? res_best * (1.0 + ls_tol126) : res_best;
                    if (merit_try46 < accept126) {          /* patch46 merit switch; default = patch18(i) infinity norm */
                        res_best = merit_try46;   /* patch46 */
                        memcpy(U_next, U_trial, TOTAL_DIM * sizeof(double));
                        s_keep = s_ls;
                        ls_ok = 1;
                        break;
                    }
                    s_ls *= 0.5;
                }
                if (s_keep < 1.0) printf(" [line-search] s=%7.4f  res=%9.3e (was %9.3e)\n", s_keep, res_best, max_res);
                /* patch61: s_keep is initialised once per bias step (see "double s_keep = 1.0")
                   and each Newton iteration restarts the search from the previous value, so on a
                   plateau it decays (up to 6 halvings per iteration) towards 0.  A trial that is
                   still strictly better by a sub-digit amount keeps ls_ok = 1, so the iterate
                   neither meets res_target nor reaches the no-descent path: the outer loop just
                   creeps for hundreds of GMRES solves (measured: NX=120 at 1.50 Vt, ITER 459,
                   max_res stuck at 1.592e-05 with s printed as 0.0000).  LS_SMIN=t>0 treats a
                   decayed s_keep as no descent so patch47 (accept if res <= target*STALL_TOL) and
                   patch18 (rollback + halve V_step) take over.  Default 0 = previous behaviour. */
                if (ls_ok) {
                    static double lsmin61 = -1.0;
                    if (lsmin61 < 0.0) {
                        const char *e61 = getenv("LS_SMIN");
                        lsmin61 = 0.0;
                        if (e61 != NULL) {
                            char *se61 = NULL;
                            double v61 = strtod(e61, &se61);
                            if (se61 != e61 && se61 != NULL && *se61 == 0 && v61 >= 0.0 && v61 <= 1.0) lsmin61 = v61;
                            else printf(" [patch61] LS_SMIN='%s' is out of 0..1; keeping 0\n", e61);
                        }
                        printf(" [patch61] LS_SMIN = %.3g (%s)\n", lsmin61, e61 ? "env" : "default 0 = previous behaviour");
                    }
                    if (lsmin61 > 0.0 && s_keep < lsmin61) {
                        ls_ok = 0;
                        printf(" [patch61] s=%.3g < LS_SMIN %.3g -> no descent (res %.3e)\n", s_keep, lsmin61, max_res);
                    }
                }
                if (diag_dat62 > 0) {          /* patch62: line-search outcome and correction size */
                    dg_lsstep62 = s_keep;
                    dg_corrmax62 = max_step;
                    if (ls_ok) dg_lsok62++; else dg_lsnok62++;
                }
                if (!ls_ok) {
                    /* patch23b: "no descent" is EXPECTED once the iterate already meets the
                       outer criterion (measured: 0.15/0.16 Vt stalled at ITER 0 with
                       residual 1.024e-08 << res_target 1e-4).  Accept it as converged
                       instead of declaring the step a failure. */
                    if (max_res <= res_target * stall_tol47) {   /* patch47a: STALL_TOL (default 1 = patch23b) */
                        printf(" [patch47] no descent but residual %.3e <= target %.3e (STALL_TOL %.2f) -> accept\n", max_res, res_target * stall_tol47, stall_tol47);
                        /* [patch118b] 通常の収束出口 (3663 近傍) は U_next を解放するが、この accept
                         * 出口は解放していなかった。Falloc(TOTAL_DIM) = NX=140 で 672 KB/回 のリーク。
                         * break 後に U_next は使われないので数値挙動は不変。 */
                        Free(U_next);
                        U_next = NULL;
                        converged = 1;
                        break;
                    }
                    /* patch18(i): no step length improves the residual => this Newton direction is not a
                       descent direction here. Continuing pumps a cap-sized error every iteration
                       (measured at 7.19 Vt: max_res 2.8e3 -> 6.5e12 with max_Vdelta pinned at 1.500 and
                       max_Ndelta = max_Pdelta = 3.000). Roll back to the best iterate of this step and
                       end the step as a failure so V_step gets halved (the !converged block below). */
                    printf("\n [patch18] no descent at ITER %d (best trial %.3e >= current %.3e)\n",
                           iter, res_best, max_res);
                    printf(" [patch18] rollback to ITER %d (res %.3e); step aborted -> V_step halved\n",
                           iter_best_step, res_best_step);
                    memcpy(U, U_best_step, TOTAL_DIM * sizeof(double));
                    /* [patch118c] ... visibility only: with STALL_TOL at its default 1.0 the patch47 accept
                     * above does not fire when max_res is slightly above res_target, and the step falls
                     * through to this rollback instead.  The judgement itself is unchanged. */
                    printf(" [patch118] stalled residual would need STALL_TOL >= %.4g here"
                           " (rollback res %.4e / res_target %.4e, ITER %d of this step)\n",
                           (res_target > 0.0) ? (res_best_step / res_target) : 0.0,
                           res_best_step, res_target, iter);
                    /* patch47c: retry fixed-point detector.  When the same stall residual
                       comes back twice the retries cannot help (patch45b restores the same
                       U_ok and the line search picks s=0), so skip the same-bias retries
                       and go straight to halving/re-approach.  Measured on |N|/ni=1.5e4:
                       42 aborts reproducing 2.053e-05 verbatim. */
                    /* [patch103-P3] the detector must compare the state the next attempt is
                       actually restarted from (res_best_step, restored above), not max_res of
                       the failed iterate.  With the rollback restore, one repetition already
                       proves the same-bias retries are stuck at a fixed point, so fire at 1
                       instead of 2 (this run wasted two full retry cycles at 1.20 Vt that
                       could never descend: "best trial 4.401e-02 >= current 4.401e-02"). */
                    if (stall_res47 > 0.0 && fabs(res_best_step - stall_res47) <= 1e-3 * stall_res47) stall_same47++;
                    else stall_same47 = 0;
                    stall_res47 = res_best_step;
                    if (stall_same47 >= 1 && nl_retries < 2) nl_retries = 2;

                    if (iter0_backoff93 && iter == 0 && nl_retries < 2) nl_retries = 2;   /* patch93: no descent at ITER 0 -> do not burn the same-bias retries */
                    Free(U_next);
                    U_next = NULL;
                    converged = 0;
                    break;
                }
            }
            if (hist_valid < mAndersonHist) {
                // 履歴が埋まるまでは順番に格納
#ifdef OMP
                #pragma omp parallel for schedule(static,64)
#endif
                for (i = 0; i < TOTAL_DIM; i++)
                    G_hist[hist_valid][i] = U[i] + s_keep * dU[i];
                memcpy(F_hist[hist_valid], F, TOTAL_DIM * sizeof(double));
                hist_valid++;
            } else {
                // 履歴がいっぱいになったら玉突きシフト
                double *tmp_G = G_hist[0];
                double *tmp_F = F_hist[0];
                for (int h = 0; h < mAndersonHist - 1; h++) {
                    G_hist[h] = G_hist[h + 1];
                    F_hist[h] = F_hist[h + 1];
                }
                G_hist[mAndersonHist - 1] = tmp_G;
                F_hist[mAndersonHist - 1] = tmp_F;
#ifdef OMP
                #pragma omp parallel for schedule(static,64)
#endif
                for (i = 0; i < TOTAL_DIM; i++)
                    G_hist[mAndersonHist - 1][i] = U[i] + s_keep * dU[i];
                memcpy(F_hist[mAndersonHist - 1], F, TOTAL_DIM * sizeof(double));
            }

           // U を次の予測値へ更新
            memcpy(U, U_next, TOTAL_DIM * sizeof(double));
/* 			
 #ifdef OMP
    #pragma omp parallel for schedule(static,64)
#endif              
            for (i = 0; i < N3; i++) {
                if (data.is_boundary[i]) {
                    U[i]          = data.V_fixed[i];
                    U[i + N3]     = data.fn_fixed[i];
                    U[i + 2 * N3] = data.fp_fixed[i];
                }
            }
*/			
			double current_anode =Calculate_Terminal_Current(U,&data);
			printf(" current=%9.3e \n", current_anode);
			double v,vn,vp;
			if(max_idx < N3){
				size_t p = max_idx;
				v = U[p]; vn = U[p+N3]; vp = U[p+2*N3];
				printf(" psi idx=%zu v=%9.3e v-fn=%9.3e fp-v=%9.3e\n",
						p,v, v-vn, vp-v);
			}else if(max_idx < 2*N3){
				size_t p = max_idx - N3;
				v = U[p]; vn = U[p+N3]; vp = U[p+2*N3];
				printf(" electron idx=%zu V=%9.3e v-fn=%9.3e fp-v=%9.3e\n",
						p,v, v-vn, vp-v);
			}else{
				size_t p = max_idx - 2*N3;
				v = U[p]; vn = U[p+N3]; vp = U[p+2*N3];
				printf(" hole idx=%zu V=%9.3e v-fn=%9.3e fp-v=%9.3e\n",
						p,v, v-vn, vp-v);
			}

			printf(" max_res=%9.3e max_delta=%9.3e %9.3e %9.3e\n",
						  max_res,max_Vdelta,max_Ndelta, max_Pdelta);
			printf("        res_mx(P,n,p) = %9.3e %9.3e %9.3e   res_l2 = %9.3e\n", 				        res_mx_p, res_mx_n, res_mx_h, sqrt(res_l2 / (double)TOTAL_DIM));
			putchar('\n');
            /* 修正: U_next は毎反復 Falloc されているので、使用終了のここで解放する。
               (Falloc は _mm_malloc なので解放も必ず Free(=_mm_free)。free() は不適切) */
            Free(U_next);
            U_next = NULL;
            if (!isfinite(current_anode)) {
                printf("!!!!!!!!!!!!!!! CURRENT NAN !!!!!!!!!!!!!!!!!!!!!\n");
                fflush(stdout);
                exit(1);
            }
			void writebin(void);
	//	writebin(); exp の引数
			//Max_iter += 1;
			if( max_res < 1e-1 && Max_iter <300){
				Max_iter += 10;
			}
		}
			
		if (!converged) {
			if (nl_retries >= 2) {   /* patch28Z: keep the sweep grid while still retrying the same bias */
			V_step /= 2.0;
			if( V_step < vstep_min47)            /* patch47b: VSTEP_MIN */
				V_step = vstep_min47;
			}
			printf("\n>>> スイープ中断: Bias = %.2f Vt で収束失敗 V_step %.2f <<<\n", 			V_bias,V_step);
			nl_retries++;                                   /* patch23: retry the SAME bias */
			if (nl_retries <= 2) {
				data.tol_krylov = 1e-3*tol_krylov112;       /* patch23: tighten only the inner linear solve; patch112: 1e-3x the env-set base */
				printf("\n>>> [patch23] same-bias retry %d at %.2f Vt (tol_krylov %.1e) <<<\n",
					   (int)nl_retries, V_bias, data.tol_krylov);
			} else {
				nl_retries = 0;                             /* patch23: give up this bias, move on */
				if (retry_mode) {                           /* patch45: re-approach, do not abandon */
					V_bias = V_last_ok + V_step;            /* V_step was already halved above */
					if (U_ok) memcpy(U, U_ok, TOTAL_DIM * sizeof(double));   /* patch45b: warm start from the last converged state */
					printf(" [patch45] rewind to %.2f Vt + half step (V_step %.3f), state restored%s\n",
					       V_last_ok, V_step, U_ok ? "" : " (no saved state)");
					rewind_cnt++;
					if (rewind_cnt > 12 || V_bias > V_end + 1e-9) {
						printf(" [patch45] sweep aborted: rewinds=%d  V_last_ok=%.2f  V_end=%.2f  V_step=%.3f\n",
						       (int)rewind_cnt, V_last_ok, V_end, V_step);
						sweep_abort = 1;
					}
				} else {
					/* [patch104] the legacy hop must not carry a rolled-back (non-converged)
					   state into the next bias.  Restore the last converged solution and
					   re-approach the failed point from the anchor with the halved step,
					   exactly like the patch45 branch above.  The rewind counter is needed:
					   with V_step clamped at VSTEP_MIN this path would otherwise re-approach
					   the same bias forever. */
					if (U_ok) memcpy(U, U_ok, TOTAL_DIM * sizeof(double));
					V_bias = V_last_ok + V_step;
					printf(" [patch104] legacy hop replaced by rewind to %.2f Vt + half step (V_step %.3f), state restored%s\n",
					       V_last_ok, V_step, U_ok ? "" : " (no saved state)");
					rewind_cnt++;
					if (rewind_cnt > 12) {
						printf(" [patch45] sweep aborted: rewinds=%d  V_last_ok=%.2f  V_end=%.2f  V_step=%.3f\n",
						       (int)rewind_cnt, V_last_ok, V_end, V_step);
						sweep_abort = 1;
					}

					if (rewind_clamp93 && V_bias > V_end + 1e-9) {   /* patch93: the legacy hop must also respect V_end */
						printf(" [patch93] sweep stopped: V_bias %.2f Vt exceeded V_end %.2f (RETRY_MODE=0 path)\n", V_bias, V_end);
						sweep_abort = 1;
					}
				}
			}
			/* [patch111b] fixed-point guard.  Once V_step is clamped at VSTEP_MIN, a rewind that
			 * re-approaches the SAME bias with the SAME step from the SAME anchor cannot make progress,
			 * yet the loop ran 13 of them (measured NX=512 + GRADED_X=4, RES_NORM=0: eleven identical
			 * failures at 0.01 Vt, res 1.351e-04, one Newton iteration each).  Abort on the first repeat
			 * and name the knob that actually has to change. */
			if (V_step <= vstep_min47 + 1e-12 &&
			    fabs(V_bias - fail_bias111) < 1e-12 && fabs(V_step - fail_vstep111) < 1e-12) {
			    printf(" [patch111] aborting: %.2f Vt already failed at V_step %.3f (= VSTEP_MIN) from the same"
			           " state, so rewinds cannot help.  Change a knob instead: GMRES_M, tol_krylov, RES_TGT,"
			           " RES_NORM or TAU_SRH.\n", V_bias, V_step);
			    sweep_abort = 1;
			}
			fail_bias111 = V_bias; fail_vstep111 = V_step;
			printf("	  Bias = %.2f Vt で再開 <<<\n", V_bias);
			failed = 1;	
			goto hoge0;
			break;
		}
		//V_step = V_bias > 18.0 ? 0.05 : V_step;
		
        /* 5. 電圧ステップ完了時の進捗リポート（電流値の確定とデータ保存） */
        {
            /* --- 修正案：電流表示直前の安全策 --- */
            // 電流を計算する直前で、念のため境界のハードプロテクトを最終適用
            for (size_t i = 0; i < N3; i++) {
                if (data.is_boundary[i]) {
                    U[i]          = data.V_fixed[i];
                    U[i + N3]     = data.fn_fixed[i];
                    U[i + 2 * N3] = data.fp_fixed[i];
                }
            }

            // 最新の収束解 U を渡して、中央断面の無次元化電流を確実に取得
            double current_anode = Calculate_Terminal_Current(U, &data);

            /* ----------------------------------------------------------- *
             * 【核心】De Mari 逆スケーリング因子の組み込み
             * シリコンの物理定数 (q, D0, ni, L0) から導出された厳密な係数：
             * I_physical = Current * (q * D0 * ni * L0)
             * 倍精度実数リテラルとして 2.08674e-10 をダイレクトに配備。
             * ----------------------------------------------------------- */
            /* [patch82] 2.08674e-10 A = q*ni*D0*A/lu with ni=1e10 cm^-3, D0=19.0 cm^2/s, A=2.340e-5 cm^2, lu=34.21 um (see the [patch82] block near TauSRH) */
            double I_scale_factor = 2.08674e-10; // アンペア乗算係数
             I_scale_factor = i_scale89;   /* patch89: env I_SCALE (default reproduces the literal above, i.e. no change) */
            double I_physical_amp = current_anode * I_scale_factor;
            if (r_series84 != 0.0) last_Iamp84 = I_physical_amp;   /* patch84: remember the accepted current for the next step */
            double I_physical_na  = I_physical_amp * 1e9; // 視認性の高いナノアンペアに換算

            // B. コンソール出力を実戦仕様に変形。無次元値、本物のアンペア、ナノアンペアを1行で視認させます。
            printf("\n>> [STEP DONE] Bias: %.2f Vt (%.4f V) | Current(Norm): %e | I_real: %e A (%f nA) | Iter: %d <<\n", 
                   V_bias, V_bias * Vt, current_anode, I_physical_amp, I_physical_na, iter);
            
            /* キャリア濃度に直してディスクに自動保存 */
            if (r_series84 != 0.0) printf("   [patch84] R_SERIES=%.4g ohm | I=%.6e A | ohmic drop=%.4f Vt (%.4f V) | anode bias seen by the device=%.4f Vt\n",
                   r_series84, I_physical_amp, r_series84 * I_physical_amp / Vt, r_series84 * I_physical_amp, V_bias - r_series84 * I_physical_amp / Vt);
            Export_Carrier_Densities(U, V_bias, &data,I_physical_na);
            if (res_acc81) {   /* patch81: the loop-measured max_res belongs to the last MEASURED iteration; measure the state that is actually accepted/exported */
                ComputeResidual_SG(U, F, &data);
                double mx81 = 0.0;
                for (size_t i = 0; i < TOTAL_DIM; i++) {
                    size_t g81 = i % N3;
                    if (!data.is_boundary[g81]) { double v81 = fabs(F[i]) / (res_norm101 ? RowScale101(g81, &data) : 1.0); if (v81 > mx81) mx81 = v81; }   /* patch101 */
                }
                dg_resacc81 = mx81;
                printf(" [patch81] accepted-state residual max|F| = %.4e\n", mx81);
            }
            if (diag_dat62 > 0) {              /* patch62: append the step summary to <V>.dat (loadDat reads only line 1) */
                char fn62[64];
                FILE *d62;
                sprintf(fn62, "%.2f.dat", V_bias);
                d62 = fopen(fn62, "a");
                if (d62 != NULL) {
                    fprintf(d62, "#diag62 newton=%d res_max=%.4e res_rms=%.4e gmres_calls=%d gmres_m_sum=%.0f gmres_m_max=%d gmres_m_last=%d gmres_beta=%.4e gmres_est=%.4e gmres_true=%.4e corr_max=%.4e ls_step=%.4f ls_accept=%d ls_reject=%d\n",
                            (int)iter, dg_resmax62,
                            sqrt(dg_resl2_62 / (double)TOTAL_DIM),
                            dg_calls62, dg_msum62, dg_mmax62, dg_mlast62,
                            dg_beta62, dg_est62, diag_gmres_true62,
                            dg_corrmax62, dg_lsstep62, dg_lsok62, dg_lsnok62);
                    if (res_acc81) fprintf(d62, "#diag81 res_accepted=%.4e   (res_max above is the last measured iteration, not the accepted state)\n", dg_resacc81);   /* patch81 */
                    fclose(d62);
                }
            }
			/**生データもセーブ*/
			save3d("lastphi.bin", 1.0, U, NX, NY, NZ);
			save3d("lastfn.bin",  1.0, U+N3, NX, NY, NZ);
			save3d("lastfp.bin",  1.0, U+2*N3, NX, NY, NZ);
			saveDat("lastV.dat",&data,V_bias);   /* patch45: this bias point is good -> rewind anchor */
			V_last_ok = V_bias; rewind_cnt = 0;
			stall_res47 = 0.0; stall_same47 = 0;   /* patch47c */
			fail_bias111 = -1.0; fail_vstep111 = -1.0;   /* patch111b: real progress resets the fixed-point test */
			/* [patch103-P1] save the converged state unconditionally (was gated on retry_mode).
			   A rewind anchor must exist even with RETRY_MODE=0, otherwise the next bias
			   starts from the rolled-back (non-converged) iterate and every later step
			   fails at ITER 0 with a frozen residual. */
			if (U_ok == NULL) U_ok = Falloc(TOTAL_DIM);
			if (U_ok) memcpy(U_ok, U, TOTAL_DIM * sizeof(double));
			if (vstep_grow96 > 1.0 && V_step < vstep_max96) {   /* patch96fix: grow UP toward VSTEP_MAX only - never pull a larger step down (t256 12/20 18:0x: a downward clamp 1.0->0.2 rerouted the sweep and died at 2.2 Vt) */
				V_step *= vstep_grow96;
				if (V_step > vstep_max96) V_step = vstep_max96;
			}
        }

	}
    /* 6. スイープ全体の終了リポートと解放 */
    printf("\n==================================================\n");
    if (V_bias > V_end && !sweep_abort) {   /* patch93: an aborted sweep must NOT claim 100% completion */
        printf("%d*%d*%d \n>>> スイープ計算が100%%正常に完了しました！ <<<\n",NX,NY,NZ);
    }
    printf("==================================================\n");

    Free(U); Free(F); Free(dU); Free(U_trial); Free(F_tmp);
    for (m = 0; m < mAndersonHist; m++) { 
        free(G_hist[m]); free(F_hist[m]); 
	}
    free(G_hist); free(F_hist);          /* [patch115] ポインタ配列自体の解放 (従来はリーク) */
    G_hist = NULL; F_hist = NULL;
    Free(data.doping); free(data.is_boundary);
    Free(data.V_fixed); Free(data.fn_fixed); 
	Free(data.fp_fixed);
    /* =====================================================================
     * [patch120] 終了時の解放漏れを解消し、確保側と解放側を完全に対応させた。
     *   開放漏れ (実測の確保箇所):
     *     data.hx  / data.vol : 1915-1916 で Falloc(NX)  → 解放箇所なし (2,240 B)
     *     U_ok                : 3363 / 4290 で Falloc(TOTAL_DIM) → 解放箇所なし (672,000 B)
     *     rho / diagJ         : 2185-2186 で Falloc(N3) のファイルスコープ global。
     *                           Poisson_Smoother は JFNK5.c から一度も呼ばれておらず
     *                           (28/32 行の extern 宣言のみ、3457 行の呼び出しはコメント化)
     *                           完全に死んだ確保 (NX=140 で 448,000 B)。
     *     fn_nd113/fn_w113/fc_c113 : patch113 (697-699) で malloc → 解放箇所なし (約 11 KB)。
     *                           xs113 は BuildFaceCorr113 の内部で既に解放済み。
     *   確保側と解放側の対応 (Falloc=_mm_malloc→Free, malloc/calloc→free) は既存箇所では
     *   すべて正しかった (is_boundary=calloc→free, G_hist/F_hist と and_* =calloc/malloc→free,
     *   U/F/dU/U_trial/F_tmp/U_next/U_best_step=Falloc→Free, GMRES 配列=malloc/calloc→free)。
     *   下記も同じ規則で揃えている。数値挙動は一切変化しない (終了直後の解放のみ)。
     * ===================================================================== */
    Free(data.hx);  data.hx  = NULL;
    Free(data.vol); data.vol = NULL;
    if (U_ok)   { Free(U_ok);   U_ok   = NULL; }
    if (rho)    { Free(rho);    rho    = NULL; }
    if (diagJ)  { Free(diagJ);  diagJ  = NULL; }
    free(fn_nd113); fn_nd113 = NULL;
    free(fn_w113);  fn_w113  = NULL;
    free(fc_c113);  fc_c113  = NULL;
    free(sor_c121);  sor_c121  = NULL;    /* [patch121d] SOR coefficient cache (malloc) */
    free(sor_a121);  sor_a121  = NULL;
    free(sor_ai121); sor_ai121 = NULL;
    sor_n121 = 0;
    free(pre_scratch92); pre_scratch92 = NULL;   /* [patch121d] patch92 chained-sweep scratch was never freed */
    XLine_Free123();                             /* [patch123a] x-line factor cache (malloc) */
    if (xline_cache123) printf(" [patch123a] x-line factor cache: %d builds, %d applications (redundancy avoided ~%.1fx)\n",
                               xc_rebuilds123, xc_applies123,
                               xc_rebuilds123 ? (double)xc_applies123 / (double)xc_rebuilds123 : 0.0);
    YLine_Free123();                             /* [patch123b] y/z line factor cache (malloc) */
    if (yline_cache123) printf(" [patch123b] y/z line factor cache: %d builds, %d applications (redundancy avoided ~%.1fx)\n",
                               yl_builds123, yl_applies123,
                               yl_builds123 ? (double)yl_applies123 / (double)yl_builds123 : 0.0);
    if (damp_mode56 == 2) printf(" [patch126a] Bank-Rose damping applied in %d Newton iterations (K = %.3f)\n", br_applies126, br_k126);
	JFNK_GMRES_FREE( mJFNK); 
	if (U_best_step) { Free(U_best_step); U_best_step = NULL; }
		/* ★アンダーソン加速用ワークメモリの一括解放 */
	{
		free(and_G_curr); free(and_rhs); free(and_alpha);
		for (int m = 0; m < mAndersonHist; m++) {
			free(and_E[m]); free(and_dF[m]); free(and_dG[m]);
		}
		free(and_E); free(and_dF); free(and_dG);
	}

    return 0;
}
/* END OF main() */

