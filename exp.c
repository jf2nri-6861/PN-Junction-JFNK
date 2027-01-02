#include <stdio.h>
#include <math.h>


/* [patch130] the static inline B_pair that used to live here was never called from this
 * file (all live calls bind to the external B_pair in sub.c) and used "ex" without setting
 * it.  It has been removed; sub.c now provides the single implementation. */


#include "exp.h"

/* [patch132] The Bernoulli pair used by the Scharfetter-Gummel fluxes and by the
 * block preconditioner.  Bernoulli() came from sub.c, dBernoulli() from JFNK5_residual.c;
 * the general branch now uses expm1() so the denominator keeps full relative accuracy
 * down to |x| = 1e-4 (the Taylor branch below handles anything smaller). */
/* ================================================================= *
 * 【数学・物理 統一版】完全安定化ベルヌーイ関数 (41 Vt 以上の膠着打破)
 * ================================================================= */
double Bernoulli(double x)
{
    /* 1. 極小領域 (分母ゼロ・数落ち対策): ホーナー法によるマクローリン展開近似 */
    /*    JFNKの微小摂動（1e-7）に対して、完璧に滑らかで連続な傾きを返します */
    if (fabs(x) < 1e-4) {
        return 1.0 - x * (0.5 - x * (1.0 / 12.0 - x * x * (1.0 / 720.0)));
    }

    /* 2. 大きな正の領域 (アンダーフロー対策): B(x) ≒ 0 に滑らかに飽和 */
    /*    閾値を 40.0 から 80.0 に引き上げ、高バイアス時の段差ノイズを完全消滅させます */
    if (x > 80.0) {
        return 0.0;
    }

    /* 3. 大きな負の領域 (オーバーフロー対策): B(x) ≒ -x に直線飽和 */
    if (x < -80.0) {
        return -x;
    }

    /* 4. 通常領域: 標準 exp ではなく、分母分子の一貫性を保つため明示的に計算 */
    return x / expm1(x);   /* [patch132] expm1: no cancellation in the denominator */
}

double dBernoulli(double x)
{
    double ex, d;
    if (fabs(x) < 1e-4) return -0.5 + x / 6.0 - x * x * x / 180.0;   /* [patch144] the x^3 coefficient is 1/180 = d/dx(-x^4/720), not 1/360. Verified with exact Bernoulli numbers (build171/check_bernoulli.py): B(x)=1-x/2+x^2/12-x^4/720+..., B'(x)=-1/2+x/6-x^3/180+x^5/5040. Old value erred 2.8e-15 absolute at x=1e-4. */
    if (x >  50.0)      return -x * exp(-x);
    if (x < -50.0)      return -1.0;
    ex = exp(x);
    d  = expm1(x);   /* [patch132] ex-1 without cancellation */
    return (d - x * ex) / (d * d);
}
