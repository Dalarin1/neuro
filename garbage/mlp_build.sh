gfortran -O2 -fbounds-check -c my_funcs.f90
gfortran -O2 -fbounds-check -c mnist_reader.f90
gfortran -O2 -fbounds-check -c mlp.f90
gfortran -O2 -fbounds-check my_funcs.o mnist_reader.o mlp.o -o mlp
