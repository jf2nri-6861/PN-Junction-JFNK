/* exp.h */
#include <stdio.h>
#include <math.h>


static inline double safe_exp(double  x);
static inline double safe_exp(double  x)
{
	// return JFNK_exp_accurate(x);

    /* クランプは 40 だと |V-fn|>40 で n の微分が厳密に 0 になり、JFNK の差分商が
       その領域の傾きを見失う（高バイアス膠着の主因）。e^200 でも倍精度の範囲内なので、
       折れ点を外側へ退かせて実際の解の範囲では常に真の傾きを出す。 */
    if (x > 200.0)  x = 200.0;
    else if (x < -200.0) x = -200.0;
 
    return exp(x); //JFNK_exp_accurate(x);

}


/* [patch132] Bernoulli functions (defined in exp.c) */
double Bernoulli(double x);
double dBernoulli(double x);
