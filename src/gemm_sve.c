#include "gemm.h"
#include <arm_sve.h>

void gemm_sve_naive(const float *A, const float *B, float *C,
                    int M, int N, int K)
{
    const int vl = svcntw();
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j += vl) {
            svbool_t pg = svwhilelt_b32(j, N);
            svfloat32_t acc = svdup_f32(0.0f);
            for (int k = 0; k < K; k++) {
                svfloat32_t b = svld1_f32(pg, &B[(long)k * N + j]);
                acc = svmla_f32_x(pg, acc, b, svdup_f32(A[(long)i * K + k]));
            }
            svst1_f32(pg, &C[(long)i * N + j], acc);
        }
    }
}

#define MR 4

static inline void micro_4xvl(const float *A, const float *B, float *C,
                              int N, int K, int i, int j,
                              int kc0, int kb, svbool_t pg)
{
    svfloat32_t c0 = svld1_f32(pg, &C[(long)(i + 0) * N + j]);
    svfloat32_t c1 = svld1_f32(pg, &C[(long)(i + 1) * N + j]);
    svfloat32_t c2 = svld1_f32(pg, &C[(long)(i + 2) * N + j]);
    svfloat32_t c3 = svld1_f32(pg, &C[(long)(i + 3) * N + j]);
    for (int k = kc0; k < kc0 + kb; k++) {
        svfloat32_t b = svld1_f32(pg, &B[(long)k * N + j]);
        c0 = svmla_f32_x(pg, c0, b, svdup_f32(A[(long)(i + 0) * K + k]));
        c1 = svmla_f32_x(pg, c1, b, svdup_f32(A[(long)(i + 1) * K + k]));
        c2 = svmla_f32_x(pg, c2, b, svdup_f32(A[(long)(i + 2) * K + k]));
        c3 = svmla_f32_x(pg, c3, b, svdup_f32(A[(long)(i + 3) * K + k]));
    }
    svst1_f32(pg, &C[(long)(i + 0) * N + j], c0);
    svst1_f32(pg, &C[(long)(i + 1) * N + j], c1);
    svst1_f32(pg, &C[(long)(i + 2) * N + j], c2);
    svst1_f32(pg, &C[(long)(i + 3) * N + j], c3);
}

static inline void micro_1xvl(const float *A, const float *B, float *C,
                              int N, int K, int i, int j,
                              int kc0, int kb, svbool_t pg)
{
    svfloat32_t c0 = svld1_f32(pg, &C[(long)i * N + j]);
    for (int k = kc0; k < kc0 + kb; k++) {
        svfloat32_t b = svld1_f32(pg, &B[(long)k * N + j]);
        c0 = svmla_f32_x(pg, c0, b, svdup_f32(A[(long)i * K + k]));
    }
    svst1_f32(pg, &C[(long)i * N + j], c0);
}

void gemm_sve_tiled(const float *A, const float *B, float *C,
                    int M, int N, int K, int MC, int NC, int KC)
{
    const int vl = svcntw();
    for (long t = 0; t < (long)M * N; t++) C[t] = 0.0f;

    for (int kc = 0; kc < K; kc += KC) {
        int kb = (K - kc < KC) ? (K - kc) : KC;
        for (int ic = 0; ic < M; ic += MC) {
            int ib = (M - ic < MC) ? (M - ic) : MC;
            for (int jc = 0; jc < N; jc += NC) {
                int jb = (N - jc < NC) ? (N - jc) : NC;
                int jend = jc + jb;
                int i = ic;
                for (; i + MR <= ic + ib; i += MR) {
                    for (int j = jc; j < jend; j += vl) {
                        svbool_t pg = svwhilelt_b32(j, jend);
                        micro_4xvl(A, B, C, N, K, i, j, kc, kb, pg);
                    }
                }
                for (; i < ic + ib; i++) {
                    for (int j = jc; j < jend; j += vl) {
                        svbool_t pg = svwhilelt_b32(j, jend);
                        micro_1xvl(A, B, C, N, K, i, j, kc, kb, pg);
                    }
                }
            }
        }
    }
}
