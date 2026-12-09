
#include <stdio.h>
#include <stdlib.h>
#include <windows.h>

#include "matrix.h"

double get_time(void) {
    static LARGE_INTEGER frequency;
    LARGE_INTEGER counter;

    if (frequency.QuadPart == 0) {
        QueryPerformanceFrequency(&frequency);
    }

    QueryPerformanceCounter(&counter);

    return (double)counter.QuadPart /
           (double)frequency.QuadPart;
}


int main(int argc, char* argv[]) {

    if (argc < 5) {
        printf("Usage: main n m k p [filename]\n");
        return 1;
    }

    int n = atoi(argv[1]);
    int m = atoi(argv[2]);
    int k = atoi(argv[3]);
    int p = atoi(argv[4]);

    const char* filename = NULL;

    if (k == 0 && argc == 6) {
        filename = argv[5];
    }

    if (n <= 0 || m < 0 || k < 0 || k > 4 ||
        p <= 0 || p > n) {
        printf("Incorrect values!\n");
        return 1;
    }

    if ((k == 0 && argc != 6) ||
        (k != 0 && argc != 5)) {
        printf("Incorrect arguments!\n");
        return 1;
    }

    double* A;

    if (k == 0) {
        A = read_matrix(filename, n);
    } else {
        A = create_matrix(n);

        if (A) {
            fill_matrix(A, n, k);
        }
    }

    double* A_inv = create_matrix(n);
    double* tmp = create_matrix(n);

    int* col_perm =
        (int*)malloc((size_t)n * sizeof(int));

    if (!A || !A_inv || !tmp || !col_perm) {
        printf("Memory error!\n");

        free(A);
        free(A_inv);
        free(tmp);
        free(col_perm);

        return 1;
    }

    printf("------ Original matrix ------\n");
    print_matrix(A, n, n, m);

    printf("\nMatrix size: %d x %d\n", n, n);
    printf("Number of threads: %d\n", p);

    /* Измерение времени */

    double start = get_time();

    int res = gauss_invert_parallel(A, A_inv, col_perm, tmp, n, p);

    double end = get_time();

    if (res != 0) {
        free(A);
        free(A_inv);
        free(tmp);
        free(col_perm);

        return 1;
    }

    double time_spent = end - start;

    printf("\n------ Inverse matrix ------\n");
    print_matrix(A_inv, n, n, m);

    printf("\nAlgorithm execution time: %.6f sec\n",
           time_spent);

    if (k != 0) {
        fill_matrix(A, n, k);
    } else {
        double* original = read_matrix(filename, n);

        if (!original) {
            free(A);
            free(A_inv);
            free(tmp);
            free(col_perm);

            return 1;
        }

        free(A);
        A = original;
    }
    
    double norm = norm_of_the_diff(A, A_inv, n);

    printf("Discrepancy norm: %.6e\n", norm);

    /* Освобождение памяти */

    free(A);
    free(A_inv);
    free(tmp);
    free(col_perm);

    return 0;
}
