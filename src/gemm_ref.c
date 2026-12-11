#include "gemm.h"

void gemm_ref(const float *A, const float *B, float *C, int M, int N, int K)
{
    for (int i = 0; i < M; i++)
        for (int j = 0; j < N; j++)
            C[(long)i * N + j] = 0.0f;

    for (int i = 0; i < M; i++) {
        for (int k = 0; k < K; k++) {
            const float a = A[(long)i * K + k];
            const float *brow = &B[(long)k * N];
            float *crow = &C[(long)i * N];
            for (int j = 0; j < N; j++)
                crow[j] += a * brow[j];
        }
    }
}
