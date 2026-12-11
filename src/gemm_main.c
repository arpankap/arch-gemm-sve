#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "gemm.h"

#ifdef USE_M5
#include <gem5/m5ops.h>
#endif

static float *alloc_mat(long n)
{
    void *p = NULL;
    if (posix_memalign(&p, 64, (size_t)n * sizeof(float)) != 0) {
        fprintf(stderr, "alloc failed for %ld floats\n", n);
        exit(1);
    }
    return (float *)p;
}

static void fill(float *m, long n, unsigned seed)
{
    srand(seed);
    for (long i = 0; i < n; i++)
        m[i] = (float)(rand() % 17 - 8) * 0.125f;
}

int main(int argc, char **argv)
{
    if (argc < 5) {
        fprintf(stderr,
            "usage: %s <ref|naive|tiled> M N K "
            "[--mc MC --nc NC --kc KC] [--verify] [--reps R] [--seed S]\n",
            argv[0]);
        return 2;
    }
    const char *kernel = argv[1];
    int M = atoi(argv[2]), N = atoi(argv[3]), K = atoi(argv[4]);
    int MC = 64, NC = 256, KC = 256, reps = 1, seed = 1, verify = 0;

    for (int i = 5; i < argc; i++) {
        if      (!strcmp(argv[i], "--mc") && i + 1 < argc) MC = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--nc") && i + 1 < argc) NC = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--kc") && i + 1 < argc) KC = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--reps") && i + 1 < argc) reps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) seed = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--verify")) verify = 1;
        else { fprintf(stderr, "unknown arg: %s\n", argv[i]); return 2; }
    }

    float *A = alloc_mat((long)M * K);
    float *B = alloc_mat((long)K * N);
    float *C = alloc_mat((long)M * N);
    fill(A, (long)M * K, seed);
    fill(B, (long)K * N, seed + 1);

    void (*run)(void) = NULL;

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
#ifdef USE_M5
    m5_reset_stats(0, 0);
#endif
    for (int r = 0; r < reps; r++) {
        if      (!strcmp(kernel, "ref"))   gemm_ref(A, B, C, M, N, K);
        else if (!strcmp(kernel, "naive")) gemm_sve_naive(A, B, C, M, N, K);
        else if (!strcmp(kernel, "tiled")) gemm_sve_tiled(A, B, C, M, N, K, MC, NC, KC);
        else { fprintf(stderr, "unknown kernel: %s\n", kernel); return 2; }
    }
#ifdef USE_M5
    m5_dump_stats(0, 0);
#endif
    clock_gettime(CLOCK_MONOTONIC, &t1);
    (void)run;

    double checksum = 0.0;
    for (long t = 0; t < (long)M * N; t++) checksum += C[t];

    double secs = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) * 1e-9;
    double gflops = (2.0 * M * N * K * reps) / (secs * 1e9);

    printf("kernel=%s M=%d N=%d K=%d MC=%d NC=%d KC=%d reps=%d checksum=%.3f\n",
           kernel, M, N, K, MC, NC, KC, reps, checksum);
    printf("wall=%.4fs  (%.2f GFLOP/s host; gem5 cycles are the real metric)\n",
           secs, gflops);

    if (verify) {
        float *Cref = alloc_mat((long)M * N);
        gemm_ref(A, B, Cref, M, N, K);
        double maxabs = 0.0, maxrel = 0.0;
        for (long t = 0; t < (long)M * N; t++) {
            double d = fabs((double)C[t] - (double)Cref[t]);
            if (d > maxabs) maxabs = d;
            double denom = fabs((double)Cref[t]);
            if (denom > 1e-6 && d / denom > maxrel) maxrel = d / denom;
        }
        printf("verify: max_abs_diff=%.3e max_rel_diff=%.3e -> %s\n",
               maxabs, maxrel, (maxabs <= 1e-3) ? "PASS" : "FAIL");
        free(Cref);
        if (maxabs > 1e-3) return 1;
    }

    free(A); free(B); free(C);
#ifdef USE_M5
    m5_exit(0);
#endif
    return 0;
}
