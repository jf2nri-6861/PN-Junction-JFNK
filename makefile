# export OMP_NUM_THREDS=4
# export OMP_PROC_BIND=true #fix thread on a core
# export OMP_PACES=cores    #set thread on a physical core of CPU
# export OMP_DISPLAY_ENV=VERBOSE   # show ALL OpenMP configuration
# export OMP_DISPLAY_AFFINITY=TRUE # show which physical core ,each thread on   

#set VSTEP0=0.0005
#set VSTEP_MAX=0.01
#set VSTEP_GROW=1.0
#set RES_TGT=1.0
#set RES_NORM=1
#set AND_DELAY=20
#set mJFNK=100
#set V_START=0.0
#set V_END=20.0
#set V_STEP=0.0005



CC = gcc

TARGET = a.out

CFLAGS = -O3 -march=native -mtune=native \
          -fno-semantic-interposition \
         -fopenmp \
          -flto \
          -fstrict-aliasing \
          -g -fprefetch-loop-arrays\
          -fopt-info-vec-optimized \
          -funroll-loops -finline-functions \
	  -fopt-info-omp
#		  -fopt-info-loop -fopt-info-vec -fopt-info-inline \
		  -fopt-info-loop-optimized-missed \
		  -fopt-info-vec-optimized-missed

LDFLAGS = -lm -fopenmp -flto -fopt-info-vec-optimized

OBJS = JFNK5.o JFNK5_state.o JFNK5_current.o JFNK5_residual.o JFNK5_precond_lines.o JFNK5_precond_sor.o JFNK5_precond_block.o JFNK5_gmres.o JFNK5_setup.o JFNK5_anderson.o sub.o Poisson_Smoother.o exp.o #SG.o #MG.o

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(OBJS)
	$(CC) -o $@ $^ $(LDFLAGS)

%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

JFNK5.o: JFNK.h JFNK5_internal.h
JFNK5_state.o: JFNK.h JFNK5_internal.h
JFNK5_current.o: JFNK.h JFNK5_internal.h
JFNK5_residual.o: JFNK.h JFNK5_internal.h
JFNK5_precond_lines.o: JFNK.h JFNK5_internal.h
JFNK5_precond_sor.o: JFNK.h JFNK5_internal.h
JFNK5_precond_block.o: JFNK.h JFNK5_internal.h
JFNK5_gmres.o: JFNK.h JFNK5_internal.h
JFNK5_setup.o: JFNK.h JFNK5_internal.h
JFNK5_anderson.o: JFNK.h JFNK5_internal.h
sub.o: JFNK.h
MG.o: JFNK.h MG.h
Poisson_Smoother.o: JFNK.h
exp.o : exp.h

clean:
	rm -f $(OBJS) $(TARGET)
	
