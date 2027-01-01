# makefile 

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

OBJS = JFNK5.o JFNK5_state.o JFNK5_current.o JFNK5_residual.o JFNK5_precond_lines.o JFNK5_precond_sor.o JFNK5_precond_block.o JFNK5_gmres.o JFNK5_setup.o JFNK5_anderson.o sub.o Poisson_Smoother.o exp.o 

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
Poisson_Smoother.o: JFNK.h
exp.o : exp.h

clean:
	rm -f $(OBJS) $(TARGET)
	
