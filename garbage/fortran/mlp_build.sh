#!/bin/bash

OUT="${1:-mlp}"

gfortran -O2 -fbounds-check -c src/my_funcs.f90 -o obj/my_funcs.o
gfortran -O2 -fbounds-check -c src/mnist_reader.f90 -o obj/mnist_reader.o
gfortran -O2 -fbounds-check -c src/mlp.f90 -o obj/mlp.o
gfortran -O2 -fbounds-check obj/my_funcs.o obj/mnist_reader.o obj/mlp.o -o exec/"$OUT"