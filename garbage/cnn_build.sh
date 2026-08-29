gfortran -O2 -fbounds-check -c my_funcs.f90
gfortran -O2 -fbounds-check -c mnist_reader.f90
gfortran -O2 -fbounds-check -c cnn.f90
gfortran -O2 -fbounds-check my_funcs.o mnist_reader.o cnn.o -o cnn
