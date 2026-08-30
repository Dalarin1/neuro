#!/bin/bash

OUT="${1:-cnn}"

gfortran -O2 -fbounds-check -c src/my_funcs.f90 -o obj/my_funcs.o
gfortran -O2 -fbounds-check -c src/mnist_reader.f90 -o obj/mnist_reader.o
gfortran -O2 -fbounds-check -c src/cnn.f90 -o obj/cnn.o
gfortran -O2 -fbounds-check obj/my_funcs.o obj/mnist_reader.o obj/cnn.o -o exec/"$OUT"