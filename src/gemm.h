#ifndef GEMM_H
#define GEMM_H

void gemm_ref(const float *A, const float *B, float *C, int M, int N, int K);

void gemm_sve_naive(const float *A, const float *B, float *C,
                    int M, int N, int K);

void gemm_sve_tiled(const float *A, const float *B, float *C,
                    int M, int N, int K, int MC, int NC, int KC);

#endif
