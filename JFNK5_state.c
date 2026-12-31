/* JFNK5_state.c - [patch128] definitions of the state that was file-scope in JFNK5.c */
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

double *and_G_curr = NULL;
double **and_E = NULL;
double *and_rhs = NULL;
double *and_alpha = NULL;
double **and_dF = NULL;
double **and_dG = NULL;
double V_start = 0.0;
double V_end = 50.0;
int mJFNK = 300;
int mAndersonHist = 7;//5; //3;
double AndersonClip = 10.0;
double ExplosionRatio = 10.0;
double HardCapK = 3.0;
double *U_best_step = NULL;
double diag_gmres_est62 = 0.0;
double diag_gmres_beta62 = 0.0;
double diag_gmres_true62 = -1.0;
int    diag_dat62 = -1;
int    stepkeep63 = -1;
int ramp_done = 0;
double TauSRH = 1e6;
size_t Max_iter = 500;
double vstep0_93 = 1.0;
int    iter0_backoff93 = 0;
int    rewind_clamp93 = 1;
int    graded_strict93 = 0;
double ew_retry95  = 1e-7;
double ew_etamin95 = 1e-5;
double ew_etamax95 = 1e-2;
double ew_gamma95  = 1.0;
double prev_res95  = 0.0;
double vstep_grow96 = 1.0;
double vstep_max96  = 1.0;
int    and_delay97  = 0;
int    prec_yz92 = 0;
double *pre_scratch92 = NULL;
int    true_res87 = 0;
double *r_scratch87 = NULL;
double *y_scratch87 = NULL;
double *du_scratch87 = NULL;
long     dg_restarts87 = 0;
double i_scale89 = 2.08674e-10;
double d_ratio85 = 1.0;
double r_series84 = 0.0;
double last_Iamp84 = 0.0;
size_t tag_geom83 = 0;
double res_tgt80 = 1.0;
int    res_acc81 = 0;
double dg_resacc81 = 0.0;
int    srh_sign73 = 1;
int    and_hist73 = -1;
int    cur_fix72 = 1;
int    prec_offdiag54 = 0;
int    ew_krylov55 = 0;
double tol_krylov112 = 1e-4;
int    damp_mode56 = 0;
double br_k126    = 1.0;
int    ls_mode126 = 0;
double ls_tol126  = 0.0;
int    ls_reset126 = 0;
int    br_applies126 = 0;
int    row_eq51 = 0;
size_t nl_retries = 0;
const double MAXRES = 1e-3;
int     hx_corr113 = 0;
int    *fn_nd113   = NULL;
double *fn_w113    = NULL;
double *fc_c113    = NULL;
int    res_norm101 = 0;
int    res_norm_set111 = 0;
double mesh_hratio111 = 1.0;
double mesh_sref111   = 1.0;
int     yline_cache123 = 0;
double *yl_dg123[2] = { NULL, NULL };
double *yl_up123[2] = { NULL, NULL };
double *yl_t123[2] = { NULL, NULL };
int    *yl_idx123[2] = { NULL, NULL };
int *yl_cnt123[2] = { NULL, NULL };
size_t  yl_lines123[2] = { 0, 0 };
size_t yl_len123[2] = { 0, 0 };
int     yl_valid123[2] = { 0, 0 };
int     yl_builds123 = 0;
int yl_applies123 = 0;
double line_w121 = 1.0;
int    sor_sweeps121 = 0;
double sor_omega121  = 1.0;
int     sor_order121 = 0;
int     sor_fullblock121 = 0;
int     gummel122 = 0;
double  gs_weight122 = 1.0;
double *sor_c121  = NULL;
double *sor_a121  = NULL;
double *sor_ai121 = NULL;
size_t  sor_n121  = 0;
int     xline_cache123 = 0;
double *xc_ai123 = NULL;
double *xc_bb123 = NULL;
double *xc_e123 = NULL;
int    *xc_idx123 = NULL;
int *xc_cnt123 = NULL;
double *xc_u123 = NULL;
size_t  xc_n123 = 0;
int     xc_valid123 = 0;
int     xc_rebuilds123 = 0;
int xc_applies123 = 0;
