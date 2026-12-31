// sub.h : 9:01 2026年8月5日
//        18:36 2026年8月7日 
//		  21:04 2026年9月19日

#include <stdio.h>
#include <math.h>
#include "JFNK.h"

struct PARAM{
	size_t Nx, Ny, Nz;
	double bias; //right end plane.
	double h;    // = 2e-4 ;//1e-4;       // 格子間隔
    double dt;   // = 5e-6;         // 8;50x40x5疑似時間ステップ（連続式の安定化用）𝑑𝑡 ≲ ℎ^2/2𝐷
	double eps;

	double psi_omega;			// 1.82
	int    psi_max_iter;		// #define ITER_POISSON 1
	double psi_tol;
	double n_implicit_omega;    // = 1.07;
    int    n_implicit_max_iter; // = 8;
    double n_implicit_tol;      // = 1e-3;
	double p_implicit_omega;    // = 1.05; //20^3
    int    p_implicit_max_iter; // = 12;
    double p_implicit_tol ;     // = 1e-3;
	
	double alpha;				// = 0.2;   // psi 20% だけ新しい解に近づく
	double DUMP_n;				// = 0.2;  // nを更新する際の割合
	double DUMP_p;				// = 0.2;  // pを更新する際の割合   
	
// 収束判定；	
	double tol_psi; // = 1e-5;
	double tol_n  ; // = 5e-3;
	double tol_p  ; // = 5e-3;
};

double *Falloc( size_t N);
void Free( void * p);
void getmem( size_t N);
void freemem( void);
void debug_check_threads(void);
int load3d(const char *fname, double *a, size_t nx, size_t ny, size_t nz);
void save3d(const char *fname, double scale, double *a, size_t nx, size_t ny, size_t nz);
int loadDat(const char* fname_d, AppData *data,double *Vrestart);
void saveDat(const char* fname_d, AppData *data,double Vbias);
// ---- SG 用のベルヌーイ関数（数値安全版） ----
extern double B(double x);
void B_pair(double x, double *Bp, double *Bm);
double Bernoulli(double x);



 
