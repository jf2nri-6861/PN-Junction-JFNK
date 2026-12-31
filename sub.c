// sub.c 
#include <stdio.h>

#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <malloc.h>   // ★ MinGW/MSVC ではこれが必要
#include <mm_malloc.h>
#include <omp.h>

#include "exp.h"
#include "JFNK.h"

/* [patch83] compile-time geometry tag. sub.c sizes its arrays from the NX/NY/NZ of the JFNK.h it was
 * compiled with; if that differs from JFNK4.c's, the exported profile files are silently written with
 * the wrong dimensions. main() calls this and refuses to run on a mismatch (see the [patch83] check). */
size_t tcad_tag_sub(void) { return ((size_t)NX << 40) | ((size_t)NY << 20) | (size_t)NZ; }


extern const double Vt; // JFNK.c

double *Falloc(size_t N)
{
    size_t Nbytes = N * sizeof(double);
    double *ptr = (double*)_mm_malloc(Nbytes, 32); // 32B に変更
    if (!ptr) {
        fprintf(stderr, "Falloc: _mm_malloc failed\n");
        exit(1);
    }
    return ptr;
}

void  Free(void *ptr)
{
    _mm_free(ptr);
}








// static inline double JFNK_exp_accurate(double); // exp.c
//   指数関数     gemini が書いた高速exp()の初期化ルーチン
/*
 絶対値40の範囲（\([-40, 40]\)）に限定し、汎用ライブラリ（標準の exp）を超える精度と、
 大幅な高速化を両立することは「完全に可能」です。[1, 2]
 現代のCPUアーキテクチャの特性を逆手に取り、半導体シミュレーション（TCAD）のこの制約に特化すれば、
 天才たちが作った汎用ライブラリを凌駕する専用関数を創り出すことができます。
 その企みを成功させるための数学的根拠と、具体的な設計戦略を解説します。
 
 なぜ「超高精度」と「超高速化」が両立できるのか？
 
 標準の exp（math.h）が遅い最大の理由は、「全宇宙のあらゆる入力（\[\pm 10^{308}\] などの
 巨大な数、非数 NaN、アンダーフロー、オーバーフロー）に対して、破綻せずにエラー処理を通すための膨大な分岐
 （if 文）と、全域をカバーするための高次多項式（10?20次以上）が裏側で動いているから」です。
 
 しかし、今回の企みでは以下の圧倒的なアドバンテージがあります。
 範囲が \([-40, 40]\) と極めて狭い範囲を制限できるため、多項式の次数を劇的に減らす
 （4?5次程度にする）ことができます。
 CPUの「分岐予測ミス」をゼロにできる高速化の最大の敵は、if 文によるCPUのパイプラインの乱れ（分岐予測ミス）です。
 
 範囲外のガード（\[\pm 40\]）を頭で1回行うだけで、内部の計算からは if 文を完全に排除（Branchless）
 できます。
 指数関数の大局的性質（\(e^{x+y} = e^x \cdot e^y\)）の利用入力を「整数部」と「小数部」に高速に
 分解し、整数部はテーブル引き（一瞬）、小数部は4次の多項式で補間すれば、標準の exp よりも圧倒的に少ない
 計算量（クロック数）で、機械精度（double の限界である有効数字15?17桁）に達する超高精度を叩き出せます。
 
 天才を上回る「インデックス分離型パデ近似（Pade Approximation）」の設計図
 
 テーブルの要素数を何万個も用意すると、今度はCPUのキャッシュメモリを圧迫して逆に遅くなります。
 最も賢いアプローチは、「小さなテーブル（100要素程度）」と「有理関数近似（パデ近似）」の組み合わせです。
 
 1. 入力 \[x\] を「整数部 \[M\]」と「残差 \[dx\]」に超高速に分解する
 
 \[x\] を 1.0 刻み、あるいは 0.5 刻みの区間に分解します。
 \[x=M+dx\quad (-0.5\le dx<0.5)\]
 
 この分解は、C言語のキャスト演算（(int)）または浮動小数点の組み込み関数で数クロックで実行できます。
 
 2. 整数部 \[M\] はテーブルから引く
 
 あらかじめ Table[M] に \(\exp(M)\) の厳密な値を計算しておきます。
 範囲は \([-40, 40]\) なので、テーブルのサイズはわずか 81要素 です。
 CPUの L1 キャッシュ（最も高速なメモリ）に完全に常駐するため、アクセス速度は実質ゼロです。
 
 3. 残差 \[dx\] に対して「5次パデ近似」を適用する
 
 ここが天才を上回る核心です。
 通常のテーラー展開（\(1 + dx + dx^2/2 \dots\)）は収束が遅いですが、分母と分子に多項式を
 配するパデ近似は、極めて少ない次数で恐ろしいほどの精度を出します。
 
 区間を \([-0.5, 0.5]\) という極小の範囲に限定すれば、わずか4次?5次の有理式で、
 double 型の限界（1e-16）に達する精度が得られます。
 
 最終的な計算式は以下のようになります。
 \[\exp (x)=\text{Table}[M]\times \frac{P(dx)}{Q(dx)}\]
 
 （ ※ \(P, Q\) は dx の低次多項式） 
 
 ?この企みが JFNK 法に与える絶大なメリット
 
 この方法で創られた exp は、
 数学的に \[C^{\infty }\] 連続（無限回微分可能） です。
 前回のビット操作ルーチンのようにグラフが階段状にガタガタしないため、JFNK法が最も大切にする
 「\[10^{-7}\] の微小摂動に対する正しい傾き（ヤコビアンの方向）」を完璧に綺麗に返すことができます。
 
 お腹を壊す（JFNKが発散する）原因を完璧に排除したまま、計算速度だけを数倍へと加速させることが理論上、
 完全に保証されます。
 
 
 起動時に1回だけ Table[81] を標準 exp で自動初期化する構造
 ＜＜例えば init_fast_exp() に対する AI モードの回答起動時に1回だけテーブルを
 自動初期化する init_fast_exp() の構造と、それを利用して if 文（分岐）を一切使わずに 
 double 型の入力を「整数部」と「小数部（残差）」へ超高速に分解するメカニズム を組み立てました。
 ?この設計では、テーブルサイズを \([-40, 40]\) の範囲に対応する 81要素 とします。
 配列の添字（インデックス）は負の数にできないため、配列内では 0 から 80 のインデックスに
 マッピング（オフセット +40）させます。
 ??? 1. テーブル初期化と超高速・無分岐 exp の実装コードJFNKソルバーのグローバル領域、
 または sub.cpp（あるいは exp.c）に以下の構造を実装します。
 */
 


 


/*
?? 2. このコードが「天才（汎用ライブラリ）」を凌駕する仕組み

① floor() による「完全にフラットなパイプライン」拾ってきたコードのようにビットをガチャガチャ動かすと、
正の数と負の数でビットマスクが反転するため、どうしても if (x < 0) のような条件分岐が必要になり、
CPUの分岐予測ミス（大きなタイムロス）を引き起こしていました。
上記のコードでは、数学的関数 floor() を使うことで、正の数（3.4 -> 3.0, dx=0.4）でも
負の数（-3.4 -> -4.0, dx=0.6）でも、完全に同じ一本道の計算ルートで dx が [0.0, 1.0) の
正の範囲に美しくシームレスに分解 されます。

if 文が消え去るため、CPUのパイプラインは最高速度で駆け抜けます。

② わずか数次の計算で「標準ライブラリと同等以上の精度」を出すマジックなぜ分母と分子に分ける「パデ近似」なのか。もしこれを通常のテーラー展開（多項式だけの足し算）で double の精度（有効数字15桁以上）まで追い込もうとすると、10次以上の膨大な掛け算が必要になり、速度が落ちます。しかし、パデ近似は「関数の極（無限大に向かう性質）」を分母で表現できるため、分子3次・分母3次のわずか数回の乗除算だけで、標準の exp と1ビットの狂いもない、理論上の限界精度（1e-16）に一瞬で到達します。

?? 実装テストへの手順main 関数の最も頭（メッシュの確保などを行う前）で、init_fast_exp(); を一回だけ呼び出すように配置してください。これまで safe_exp の中で exp(x) を呼び出していた部分を、この JFNK_exp_accurate(x) に置き換えます。この設計であれば、お腹を壊す原因（不連続な段差ノイズ）は完全にゼロであり、かつ汎用 exp の重いエラー処理のオーバーヘッドをすべてバイパスできます。「超高精度」と「高速化」の企みが綺麗に両立するコードです。

*/
 

// ベルヌーイ関数 B(x) = x / (exp(x) - 1)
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
    return x / (exp(x) - 1.0);
}



void B_pair(double x, double *Bp, double *Bm)
{
    double ex; 
    double Bx;
    double ax = fabs(x);

    // 0 付近はテイラー展開（高精度・高速）
    if (ax < 0.5) {
        double x2 = x*x;
        double x4 = x2*x2;
        double Bx = 1.0 - 0.5*x + x2/12.0 - x4/720.0;  // 4次まで
        *Bp = Bx;
        *Bm = Bx;  // x が小さいときは B(x) ? B(-x)
        return;
    }

    // 極限のクリップ（SG の安定性に必須）
    if (x > 30.0) {
        *Bp = 1.0;
        *Bm = 0.0;
        return;
    }
    if (x < -30.0) {
        *Bp = 0.0;
        *Bm = 1.0;
        return;
    }

    // exp は 1 回だけ
    ex = exp(x);
    Bx = x / (ex - 1.0);

    *Bp = Bx;
    *Bm = Bx / ex;   // B(-x) = B(x)/exp(x)
}

/* ================================================================= *
 * 2. 既存の3次元バイナリ出力ルーチン (C89・BCC32適合版)
 * ================================================================= */
void save3d(const char *fname, double scale, double *a, size_t nx, size_t ny, size_t nz)
 {
    size_t N = nx * ny * nz;
    size_t I;
    double *tmp = (double*)malloc(N * sizeof(double)); /* Falloc0を通常のmallocに変更 */
    FILE *fp = fopen(fname, "wb");
    if (!fp) {
        printf("Can't open file '%s' @ save3d\n", fname);
        free(tmp);
        return;
    }
#ifdef OMP
    #pragma omp parallel for schedule(static,64)
#endif
    for (I = 0; I < N; I++) {
        tmp[I] = scale * a[I];
    }
	/* size infomation */
    fwrite(&nx, sizeof(size_t), 1, fp);
    fwrite(&ny, sizeof(size_t), 1, fp);
    fwrite(&nz, sizeof(size_t), 1, fp);
	/* data */
    fwrite(tmp, sizeof(double), N, fp);

    fclose(fp);
    free(tmp);
}

int load3d(const char *fname, double *a, size_t nx, size_t ny, size_t nz)
{
	size_t N = nx * ny * nz;
	size_t x,y,z;
	
	FILE *fp = fopen(fname,"rb");
	if( !fp){
		printf("Can't open file '%s' @ load3d\n",fname);
		return 0;
	}
	fread( &x,sizeof(size_t),1,fp);
	fread( &y,sizeof(size_t),1,fp);
	fread( &z,sizeof(size_t),1,fp);
	if( x!=nx || y!=ny || z != nz){
		printf("load3d: size error true[%zu %zu %zu] false[%zu %zu %u] %s\n",
				nx,ny,nz, x,y,z, fname);
		fclose(fp);
		return 0;
	}
	fread( a,sizeof(double),N,fp);
	fclose(fp);
	return 1;
}


void saveDat(const char* fname_d, AppData *data,double Vbias)
{
	size_t nx, ny, nz;		//Wide Height Depth
    double dx, dy, dz;
    double gamma;         // ポアソン方程式の無次元電荷係数
    double tol_krylov;    // GMRESの許容残差
	FILE *fp = fopen(fname_d,"wt");
	fprintf(fp,"%.2f\n",Vbias);
	fclose(fp);
}
int loadDat(const char* fname_d, AppData *data,double *Vrestart)
{
	char s[128]; //　脆弱性の塊
	FILE *fp = fopen(fname_d,"rt");
	if(!fp){
		printf("loadDat %s did not found\n",fname_d);
		return 0;
	}
	fgets(s,127,fp);
	*Vrestart = atof( s);
	if( isnan(*Vrestart) || isinf(*Vrestart))
		return 0;
	printf("Vrestart at %f\n",*Vrestart);
	fclose(fp);
	return 1;
	
}
/*###############################################################*/

// 1. 濃度（\(n, p\)）に変換して保存するエクスポート関数
//無次元化された未知数から、濃度への逆変換公式（ボルツマン統計）は以下でした
//。\(\hat{n} = \exp(\hat{V} - \hat{\phi}_n)\)\(\hat{p} = \exp(\hat{\phi}_p - \hat{V})\)
//これを \(40^{3}\) の全格子点に対してOpenMPで超高速に変換処理を行い、
//save3d を呼び出すC言語の関数です。

// 電位系（V, fn, fp）から濃度（n, p）に逆変換して save3d に引き渡す関数
/* C89準拠：電位系（V, fn, fp）から濃度（n, p）に逆変換して save3d に引き渡す関数 */
void Export_Carrier_Densities(double *U, double V_bias, AppData *data,double nA)
{
	char fname_V[64];
    char fname_n[64];
    char fname_p[64];
	char fname_d[64]; // AppData: data

    double *tmp_n;
    double *tmp_p;
    double *V_ptr;
    double *fn_ptr;
    double *fp_ptr;
    double scale_concentration;
    int k, j, i; /* C89規則：変数の宣言は必ずブロックの先頭で行う */
    int no_bin100 = (getenv("NO_BIN") != NULL) ? atoi(getenv("NO_BIN")) : 0;   /* [patch100] 1 = skip per-bias *_phi/_n/_p.bin */

    /* ファイル名の生成 */
	sprintf(fname_V, "%.2f_phi.bin", V_bias);
    sprintf(fname_n, "%.2f_n.bin",   V_bias);
    sprintf(fname_p, "%.2f_p.bin",   V_bias);
	sprintf(fname_d, "%.2f.dat",      V_bias);

    /* 濃度変換用の一時バッファをメモリ確保 */
	
    tmp_n = (double*)malloc(N3 * sizeof(double));
    tmp_p = (double*)malloc(N3 * sizeof(double));

    /* Variable-major 構造から各ポインタの先頭アドレスを特定 */
    V_ptr  = U;
    fn_ptr = U + N3;
    fp_ptr = U + 2 * N3;

    /* スケール因子（無次元数のまま保存する場合は 1.0） */
    scale_concentration = 1.0; 

    /* 3重ループによる濃度の一括変換処理（C89準拠） */
    for (k = 0; k < NZ; k++) {
        for (j = 0; j < NY; j++) {
            for (i = 0; i < NX; i++) {
                /* 多次元配列のインデックス計算 */
                int idx = i + j * NX + k * NX * NY;
				
                /* ボルツマン統計に基づく濃度逆算 */
                tmp_n[idx] = safe_exp(V_ptr[idx] - fn_ptr[idx]);
                tmp_p[idx] = safe_exp(fp_ptr[idx] - V_ptr[idx]);
            }
        }
    }

    /* 既存の save3d ルーチンを呼び出してバイナリ保存 */
    /* [patch100] report sec 89.2 #4: the per-bias *_phi/_n/_p.bin dumps are the only unbounded
     * output of a sweep (~1.5 MB per bias point at NX=256) and no code path reads them back;
     * last*.bin / lastV.dat are the continuation state and stay untouched.
     * NO_BIN is unset by default -> old behaviour.  The per-bias <V>.dat file and the IV line
     * are written in both cases, so the IV record and the diagnostics never depend on NO_BIN. */
    if (no_bin100) {
        printf(" [patch100] NO_BIN=%d at V=%.2f: per-bias *_phi/_n/_p.bin skipped (%.2f.dat and IV still written)\n", no_bin100, V_bias, V_bias);
    } else {
	save3d(fname_V, Vt, V_ptr,NX,NY,NZ);
    save3d(fname_n, scale_concentration, tmp_n, NX, NY, NZ);
    save3d(fname_p, scale_concentration, tmp_p, NX, NY, NZ);
    }
	saveDat(fname_d, data,V_bias);
	FILE *fp = fopen("IV","a+t");
	if(!fp){
		printf("Can not open IV file\n");
	}else{
		fprintf( fp, "%.2f %.6f\n",V_bias, nA);
		fclose( fp);
	}
    /* 一時バッファの解放 */
    free(tmp_n);
    free(tmp_p);
}
