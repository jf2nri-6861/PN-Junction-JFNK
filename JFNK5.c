/* JFNK5.c   22:55 2026/12/31 JF2NRI (C)2026 MIT LICENSE */
/* JFNK4.c   2026/10/08 */
/* #JFNK.cpp 2026/09/03 18:50:39
// 10/2 1303 Gimini : anderson3 -> 5    */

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
double V_step = 1.0;  /* 電圧ステップ 3だと６でだめ*/


/* 修正前 */
// static const int mAndersonHist = 2;

/* 修正後: 3?5以上の任意の数に変更可能 */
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







/* [patch83] geometry tags of the auxiliary translation units (sub.c, Poisson_Smoother.c) */
extern size_t tcad_tag_sub(void);
extern size_t tcad_tag_ps(void);
/* [patch112] TOL_KRYLOV - the inner (Krylov) stop was a compile-time constant.  Measured on the shipped
 * 0 -> 50 Vt sweep (1367 accepted points): gmres_est/gmres_beta exceeded 1e-4 at 625 of them (46%),
 * up to 3.6e-2, so the linear solve - not the physics - is what limits a graded mesh.  env TOL_KRYLOV
 * scales the WHOLE inner-tolerance ladder by the shipped ratios (initial solve and main loop 0.1x =
 * 1e-5, patch23 same-bias retry 1e-3x = 1e-7), so a run can move the linear accuracy without changing
 * the relative behaviour every previous patch was tuned against.  Range 1e-12..1e-1; unset = 1e-4. */
/* [patch126a] Bank-Rose damping (semiconductor-TCAD de-facto): one global
 *   alpha = 1 / (1 + K * rho),  rho = max_nodes max(|dV|/V_limit, |dfn|/N_limit, |dfp|/P_limit)
 * i.e. the update is scaled by a smooth function of its size MEASURED IN THE LIMIT UNITS, so the
 * direction of the Newton correction is preserved (as in DAMP_MODE=1) but the compression is
 * gentler than (1+ln r)/r for moderate r.  damp_mode56 == 2 selects it.  BR_K = K (default 1).
 * [patch126b] non-monotone line search: LS_MODE=1 accepts a trial while
 *   merit_try <= merit_best * (1 + LS_TOL)  instead of requiring a strict decrease, and
 *   LS_RESET=1 restarts every Newton iteration's search from s=1 (the Bank-Rose alpha already
 *   bounds the step).  Defaults LS_MODE=0 / LS_TOL=0 / LS_RESET=0 = shipped behaviour. */
#define NX_MAX_PRECOND 512    /* patch53: block-preconditioner scratch size, i.e. the NX ceiling with it ON.
                               * [patch108] raised 256 -> 512: above this ceiling the x-line block
                               * preconditioner is silently DISABLED (L818), which is the real obstacle to a
                               * fine / graded mesh, not memory.  Thread stack cost = 4*[n][3][3] doubles
                               * ~= 288 bytes/node => 512 nodes = 147 KB per OpenMP thread. */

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

#include "JFNK5_internal.h"  /* [patch128] */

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
void preset_putenv109(const char *kv)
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

