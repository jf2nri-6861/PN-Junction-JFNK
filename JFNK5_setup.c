/* JFNK5_setup.c - [patch128] split of JFNK5.c (original lines 2781..3212) */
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
