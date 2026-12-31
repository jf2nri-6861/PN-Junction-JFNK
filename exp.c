#include <stdio.h>
#include <math.h>


static inline void B_pair(double x,
                          double *Bp,
                          double *Bm)
{
    double ex;
    double Bx;
    double x2;
    double x4;

    if (fabs(x) < 1.0e-3) {

        x2 = x*x;
        x4 = x2*x2;

        *Bp = 1.0
            - 0.5*x
            + x2/12.0
            - x4/720.0;

        *Bm = 1.0
            + 0.5*x
            + x2/12.0
            - x4/720.0;

        return;
    }

    /* 大正方向 */

    if (x > 40.0) {

        *Bp = x * exp(-x); /* ?0 */
        *Bm = x;

        return;
    }

    /* 大負方向 */

    if (x < -40.0) {

        *Bp = -x;
        *Bm = (-x) * exp(x); /* ?0 */

        return;
    }

//    ex = exp(x);

//    Bx = x / (ex - 1.0);
	Bx = x / expm1(x);
    *Bp = Bx;
    *Bm = ex * Bx;
}						  

