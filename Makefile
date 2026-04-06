cpu:
	clang++ -std=c++17 -g main.cpp ops/ops.cpp -o main

cuda:
	nvcc -std=c++17 -g main.cu ops/ops.cpp kernels/kernels.cu -o main_cu

clean:
	rm -f main main_cu ops/*.o kernels/*.o
