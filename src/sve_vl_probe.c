#include <stdio.h>
#include <stdint.h>
#include <arm_sve.h>

int main(void) {
    uint64_t bytes = svcntb();
    uint64_t f32_lanes = svcntw();
    printf("SVE vector length: %llu bytes = %llu bits (%llu float32 lanes)\n",
           (unsigned long long)bytes,
           (unsigned long long)(bytes * 8),
           (unsigned long long)f32_lanes);

    const int N = 100;
    float a[N];
    for (int i = 0; i < N; i++) a[i] = (float)i;

    svfloat32_t acc = svdup_f32(0.0f);
    for (int i = 0; i < N; i += svcntw()) {
        svbool_t pg = svwhilelt_b32(i, N);
        acc = svadd_f32_m(pg, acc, svld1_f32(pg, &a[i]));
    }
    float total = svaddv_f32(svptrue_b32(), acc);
    printf("SVE reduction sum(0..%d) = %.1f (expected %.1f)\n",
           N - 1, total, (float)(N * (N - 1) / 2));
    return 0;
}
