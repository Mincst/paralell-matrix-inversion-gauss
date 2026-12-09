#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <pthread.h>

#include "matrix.h"
#include "numbers.h"

#define BLOCK_B 16
#define TILE_NB 32

double* create_matrix(int n){
    if (n <= 0 ||
        (size_t)n > SIZE_MAX / (size_t)n / sizeof(double)){
        return NULL;
    }

    return (double*)malloc((size_t)n * n * sizeof(double));
}

void fill_matrix(double* A, int n, int k){
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            A[i * n + j] = f(k, n, i, j);
        }
    }
}

double* read_matrix(const char* filename, int n){
    FILE* f_in = fopen(filename, "r");

    if (!f_in){
        printf("Ошибка! Невозможно открыть файл!\n");
        return NULL;
    }

    double* A = create_matrix(n);

    if (!A){
        fclose(f_in);
        return NULL;
    }

    for (int i = 0; i < n; i++){
        for (int j = 0; j < n; j++){
            if (fscanf(f_in, "%lf", &A[i * n + j]) != 1){
                printf("Ошибка считывания информации из файла!\n");
                free(A);
                fclose(f_in);
                return NULL;
            }
        }
    }

    double trash;

    if (fscanf(f_in, "%lf", &trash) == 1){
        printf("Лишние данные в файле!\n");
        free(A);
        fclose(f_in);
        return NULL;
    }

    fclose(f_in);
    return A;
}

double* create_identity_matrix(int n){
    double* E = create_matrix(n);

    if (!E){
        return NULL;
    }

    for (int i = 0; i < n; i++){
        for (int j = 0; j < n; j++){
            E[i * n + j] = (i == j) ? 1.0 : 0.0;
        }
    }

    return E;
}

void print_matrix(const double* A, int rows, int cols, int max_N){
    if (!A){
        printf("Где матрица, бро?\n");
        return;
    }

    int p_rows = (rows < max_N) ? rows : max_N;
    int p_cols = (cols < max_N) ? cols : max_N;

    for (int i = 0; i < p_rows; i++){
        for (int j = 0; j < p_cols; j++){
            printf(" %10.3e", A[i * cols + j]);
        }

        printf("\n");
    }
}

int gauss_invert(double* A, double* A_inv, int* col_perm, double* tmp, int n){
    const double eps = 1e-15;

    for (int i = 0; i < n; i++){
        col_perm[i] = i;

        for (int j = 0; j < n; j++){
            A_inv[i * n + j] = (i == j) ? 1.0 : 0.0;
        }
    }

    for (int k = 0; k < n; k++){
        double max_element = fabs(A[k * n + k]);
        int max_col = k;

        for (int j = k + 1; j < n; j++){
            if (fabs(A[k * n + j]) > max_element){
                max_element = fabs(A[k * n + j]);
                max_col = j;
            }
        }

        if (max_element < eps){
            printf("singular matrix!\n");
            return -1;
        }

        if (max_col != k){
            for (int i = 0; i < n; i++){
                double value = A[i * n + k];
                A[i * n + k] = A[i * n + max_col];
                A[i * n + max_col] = value;
            }

            int value = col_perm[k];
            col_perm[k] = col_perm[max_col];
            col_perm[max_col] = value;
        }

        double norm_coeff = A[k * n + k];

        for (int j = 0; j < n; j++){
            A[k * n + j] /= norm_coeff;
            A_inv[k * n + j] /= norm_coeff;
        }

        for (int i = 0; i < n; i++){
            if (i == k){
                continue;
            }

            int row_i = i * n;
            int row_k = k * n;

            double value = A[row_i + k];

            if (fabs(value) < eps){
                continue;
            }

            for (int j = 0; j < n; j++){
                A[row_i + j] -= value * A[row_k + j];
                A_inv[row_i + j] -= value * A_inv[row_k + j];
            }
        }
    }

    for (int i = 0; i < n; i++){
        for (int j = 0; j < n; j++){
            tmp[col_perm[i] * n + j] = A_inv[i * n + j];
        }
    }

    for (int i = 0; i < n * n; i++){
        A_inv[i] = tmp[i];
    }

    return 0;
}

typedef struct{
    double* A;
    double* A_inv;
    double* tmp;
    int* col_perm;

    int n;
    int kb;
    int bs;
    int swaps[BLOCK_B];

    pthread_barrier_t barrier;
    pthread_mutex_t start_mutex;
    pthread_cond_t start_cond;

    int start_state;
    int stop;
    int restore_perm;
}ThreadData;

typedef struct{
    ThreadData* shared;
    int row_start;
    int row_end;
}WorkerArg;

static void update_panel_gemm(double* target, const double* panel, const double* A_full, int n, int kb, int bs, int r_beg, int r_end, int col_start, int col_end, double* restrict pack_buf){
    for (int jc = col_start; jc < col_end; jc += TILE_NB){
        int nb = (jc + TILE_NB <= col_end) ? TILE_NB : (col_end - jc);

        for (int t = 0; t < bs; t++){
            const double* src = panel + (size_t)t * (size_t)n + (size_t)jc;
            double* dst = pack_buf + (size_t)t * (size_t)nb;
            memcpy(dst, src, (size_t)nb * sizeof(double));
        }

        int i = r_beg;
        for (; i + 3 < r_end; i += 4){
            const double* f0_ptr = A_full + (size_t)(i + 0) * (size_t)n + (size_t)kb;
            const double* f1_ptr = A_full + (size_t)(i + 1) * (size_t)n + (size_t)kb;
            const double* f2_ptr = A_full + (size_t)(i + 2) * (size_t)n + (size_t)kb;
            const double* f3_ptr = A_full + (size_t)(i + 3) * (size_t)n + (size_t)kb;

            double* r0 = target + (size_t)(i + 0) * (size_t)n + (size_t)jc;
            double* r1 = target + (size_t)(i + 1) * (size_t)n + (size_t)jc;
            double* r2 = target + (size_t)(i + 2) * (size_t)n + (size_t)jc;
            double* r3 = target + (size_t)(i + 3) * (size_t)n + (size_t)jc;

            int j = 0;
            for (; j + 3 < nb; j += 4){
                double c00 = 0.0, c01 = 0.0, c02 = 0.0, c03 = 0.0;
                double c10 = 0.0, c11 = 0.0, c12 = 0.0, c13 = 0.0;
                double c20 = 0.0, c21 = 0.0, c22 = 0.0, c23 = 0.0;
                double c30 = 0.0, c31 = 0.0, c32 = 0.0, c33 = 0.0;

                const double* p = pack_buf + j;
                for (int t = 0; t < bs; t++, p += nb){
                    double p0 = p[0], p1 = p[1], p2 = p[2], p3 = p[3];
                    double f0 = f0_ptr[t];
                    double f1 = f1_ptr[t];
                    double f2 = f2_ptr[t];
                    double f3 = f3_ptr[t];

                    c00 += f0 * p0; c01 += f0 * p1; c02 += f0 * p2; c03 += f0 * p3;
                    c10 += f1 * p0; c11 += f1 * p1; c12 += f1 * p2; c13 += f1 * p3;
                    c20 += f2 * p0; c21 += f2 * p1; c22 += f2 * p2; c23 += f2 * p3;
                    c30 += f3 * p0; c31 += f3 * p1; c32 += f3 * p2; c33 += f3 * p3;
                }

                r0[j + 0] -= c00; r0[j + 1] -= c01; r0[j + 2] -= c02; r0[j + 3] -= c03;
                r1[j + 0] -= c10; r1[j + 1] -= c11; r1[j + 2] -= c12; r1[j + 3] -= c13;
                r2[j + 0] -= c20; r2[j + 1] -= c21; r2[j + 2] -= c22; r2[j + 3] -= c23;
                r3[j + 0] -= c30; r3[j + 1] -= c31; r3[j + 2] -= c32; r3[j + 3] -= c33;
            }

            for (; j < nb; j++){
                double c0 = 0.0, c1 = 0.0, c2 = 0.0, c3 = 0.0;
                const double* p = pack_buf + j;
                for (int t = 0; t < bs; t++, p += nb){
                    double pv = *p;
                    c0 += f0_ptr[t] * pv;
                    c1 += f1_ptr[t] * pv;
                    c2 += f2_ptr[t] * pv;
                    c3 += f3_ptr[t] * pv;
                }
                r0[j] -= c0;
                r1[j] -= c1;
                r2[j] -= c2;
                r3[j] -= c3;
            }
        }

        for (; i < r_end; i++){
            const double* f_ptr = A_full + (size_t)i * (size_t)n + (size_t)kb;
            double* r = target + (size_t)i * (size_t)n + (size_t)jc;

            int j = 0;
            for (; j + 3 < nb; j += 4){
                double c0 = 0.0, c1 = 0.0, c2 = 0.0, c3 = 0.0;
                const double* p = pack_buf + j;
                for (int t = 0; t < bs; t++, p += nb){
                    double ft = f_ptr[t];
                    c0 += ft * p[0];
                    c1 += ft * p[1];
                    c2 += ft * p[2];
                    c3 += ft * p[3];
                }
                r[j + 0] -= c0; r[j + 1] -= c1; r[j + 2] -= c2; r[j + 3] -= c3;
            }

            for (; j < nb; j++){
                double c0 = 0.0;
                const double* p = pack_buf + j;
                for (int t = 0; t < bs; t++, p += nb){
                    c0 += f_ptr[t] * (*p);
                }
                r[j] -= c0;
            }
        }
    }
}

static void process_row_range(double* A, double* A_inv, int n, int kb, int bs, const int* swaps, int r_beg, int r_end, double eps, double* pack_buf){
    if (r_beg >= r_end){
        return;
    }

    int b_end = kb + bs;

    for (int i = r_beg; i < r_end; i++){
        double* rowA = A + (size_t)i * (size_t)n;

        for (int t = 0; t < bs; t++){
            int c1 = kb + t;
            int c2 = swaps[t];
            if (c2 != c1){
                double v = rowA[c1];
                rowA[c1] = rowA[c2];
                rowA[c2] = v;
            }
        }

        for (int t = 0; t < bs; t++){
            double ft = rowA[kb + t];
            if (fabs(ft) < eps){
                rowA[kb + t] = 0.0;
                continue;
            }
            const double* pA = A + (size_t)(kb + t) * (size_t)n;
            for (int c = t + 1; c < bs; c++){
                rowA[kb + c] -= ft * pA[kb + c];
            }
        }
    }

    if (b_end < n){
        update_panel_gemm(A, A + (size_t)kb * (size_t)n, A, n, kb, bs, r_beg, r_end, b_end, n, pack_buf);
    }

    update_panel_gemm(A_inv, A_inv + (size_t)kb * (size_t)n, A, n, kb, bs, r_beg, r_end, 0, b_end, pack_buf);

    for (int i = r_beg; i < r_end; i++){
        memset(A + (size_t)i * (size_t)n + (size_t)kb, 0, (size_t)bs * sizeof(double));
    }
}

static int factor_panel(double* A, double* A_inv, int* col_perm, int* swaps, int n, int kb, int bs, double eps){
    int b_end = kb + bs;

    for (int k = kb; k < b_end; k++){
        size_t row_k = (size_t)k * (size_t)n;
        double max_element = fabs(A[row_k + (size_t)k]);
        int max_col = k;

        for (int j = k + 1; j < n; j++){
            double value = fabs(A[row_k + (size_t)j]);
            if (value > max_element){
                max_element = value;
                max_col = j;
            }
        }

        if (max_element < eps){
            printf("singular matrix!\n");
            return -1;
        }

        swaps[k - kb] = max_col;

        if (max_col != k){
            int perm_tmp = col_perm[k];
            col_perm[k] = col_perm[max_col];
            col_perm[max_col] = perm_tmp;

            for (int r = kb; r < b_end; r++){
                size_t base = (size_t)r * (size_t)n;
                double v = A[base + (size_t)k];
                A[base + (size_t)k] = A[base + (size_t)max_col];
                A[base + (size_t)max_col] = v;
            }
        }

        double inv_pivot = 1.0 / A[row_k + (size_t)k];
        A[row_k + (size_t)k] = 1.0;

        for (int j = k + 1; j < n; j++){
            A[row_k + (size_t)j] *= inv_pivot;
        }
        for (int j = 0; j <= k; j++){
            A_inv[row_k + (size_t)j] *= inv_pivot;
        }

        const double* pA = A + row_k;
        const double* pI = A_inv + row_k;

        for (int r = kb; r < b_end; r++){
            if (r == k){
                continue;
            }
            double* rowA = A + (size_t)r * (size_t)n;
            double factor = rowA[k];
            rowA[k] = 0.0;
            if (fabs(factor) < eps){
                continue;
            }

            double* rowI = A_inv + (size_t)r * (size_t)n;
            for (int j = k + 1; j < n; j++){
                rowA[j] -= factor * pA[j];
            }
            for (int j = 0; j <= k; j++){
                rowI[j] -= factor * pI[j];
            }
        }
    }

    return 0;
}

static void* parallel_worker(void* arg){
    WorkerArg* worker = (WorkerArg*)arg;
    ThreadData* data = worker->shared;
    const double eps = 1e-15;
    const int n = data->n;
    const int row_start = worker->row_start;
    const int row_end = worker->row_end;

    pthread_mutex_lock(&data->start_mutex);

    while (data->start_state == 0){
        pthread_cond_wait(&data->start_cond, &data->start_mutex);
    }

    int abort_start = (data->start_state == -1);

    pthread_mutex_unlock(&data->start_mutex);

    if (abort_start){
        return NULL;
    }

    double pack_buf[BLOCK_B * TILE_NB];

    for (int i = row_start; i < row_end; i++){
        data->col_perm[i] = i;
        double* rowInv = data->A_inv + (size_t)i * (size_t)n;
        memset(rowInv, 0, (size_t)n * sizeof(double));
        rowInv[i] = 1.0;
    }

    pthread_barrier_wait(&data->barrier);

    while (1){
        pthread_barrier_wait(&data->barrier);

        if (data->stop){
            break;
        }

        int kb = data->kb;
        int bs = data->bs;
        int b_end = kb + bs;

        int r1_end = (row_end < kb) ? row_end : kb;
        if (row_start < r1_end){
            process_row_range(data->A, data->A_inv, n, kb, bs, data->swaps, row_start, r1_end, eps, pack_buf);
        }

        int r2_beg = (row_start > b_end) ? row_start : b_end;
        if (r2_beg < row_end){
            process_row_range(data->A, data->A_inv, n, kb, bs, data->swaps, r2_beg, row_end, eps, pack_buf);
        }

        pthread_barrier_wait(&data->barrier);
    }

    if (data->restore_perm){
        for (int i = row_start; i < row_end; i++){
            const double* src = data->A_inv + (size_t)i * (size_t)n;
            double* dst = data->tmp + (size_t)data->col_perm[i] * (size_t)n;
            memcpy(dst, src, (size_t)n * sizeof(double));
        }

        pthread_barrier_wait(&data->barrier);

        for (int i = row_start; i < row_end; i++){
            const double* src = data->tmp + (size_t)i * (size_t)n;
            double* dst = data->A_inv + (size_t)i * (size_t)n;
            memcpy(dst, src, (size_t)n * sizeof(double));
        }
    }

    return NULL;
}

int gauss_invert_parallel(double* A, double* A_inv, int* col_perm, double* tmp, int n, int num_threads){
    if (!A || !A_inv || !col_perm || !tmp ||
        n <= 0 || num_threads <= 0 ||
        num_threads > n){
        return -1;
    }

    const double eps = 1e-15;
    const int B = (n < 128) ? 16 : BLOCK_B;

    if (num_threads == 1){
        double pack_buf[BLOCK_B * TILE_NB];
        int swaps[BLOCK_B];

        for (int i = 0; i < n; i++){
            col_perm[i] = i;
            double* rowInv = A_inv + (size_t)i * (size_t)n;
            memset(rowInv, 0, (size_t)n * sizeof(double));
            rowInv[i] = 1.0;
        }

        for (int kb = 0; kb < n; kb += B){
            int bs = (kb + B <= n) ? B : (n - kb);
            int b_end = kb + bs;

            if (factor_panel(A, A_inv, col_perm, swaps, n, kb, bs, eps) != 0){
                return -1;
            }

            if (kb > 0){
                process_row_range(A, A_inv, n, kb, bs, swaps, 0, kb, eps, pack_buf);
            }
            if (b_end < n){
                process_row_range(A, A_inv, n, kb, bs, swaps, b_end, n, eps, pack_buf);
            }
        }

        for (int i = 0; i < n; i++){
            memcpy(tmp + (size_t)col_perm[i] * (size_t)n,
                   A_inv + (size_t)i * (size_t)n,
                   (size_t)n * sizeof(double));
        }
        memcpy(A_inv, tmp, (size_t)n * (size_t)n * sizeof(double));

        return 0;
    }

    pthread_t* threads = malloc((size_t)num_threads * sizeof(pthread_t));
    WorkerArg* args = malloc((size_t)num_threads * sizeof(WorkerArg));

    if (!threads || !args){
        free(threads);
        free(args);
        return -1;
    }

    ThreadData data;

    data.A = A;
    data.A_inv = A_inv;
    data.tmp = tmp;
    data.col_perm = col_perm;
    data.n = n;
    data.kb = 0;
    data.bs = 0;
    data.stop = 0;
    data.restore_perm = 0;
    data.start_state = 0;

    if (pthread_mutex_init(&data.start_mutex, NULL) != 0){
        free(threads);
        free(args);
        return -1;
    }

    if (pthread_cond_init(&data.start_cond, NULL) != 0){
        pthread_mutex_destroy(&data.start_mutex);
        free(threads);
        free(args);
        return -1;
    }

    if (pthread_barrier_init(&data.barrier, NULL, (unsigned)num_threads + 1) != 0){
        pthread_cond_destroy(&data.start_cond);
        pthread_mutex_destroy(&data.start_mutex);
        free(threads);
        free(args);
        return -1;
    }

    int created = 0;

    for (int t = 0; t < num_threads; t++){
        args[t].shared = &data;
        args[t].row_start = (int)((long long)n * t / num_threads);
        args[t].row_end = (int)((long long)n * (t + 1) / num_threads);

        if (pthread_create(&threads[t], NULL, parallel_worker, &args[t]) != 0){
            pthread_mutex_lock(&data.start_mutex);
            data.start_state = -1;
            pthread_cond_broadcast(&data.start_cond);
            pthread_mutex_unlock(&data.start_mutex);

            for (int j = 0; j < created; j++){
                pthread_join(threads[j], NULL);
            }

            pthread_barrier_destroy(&data.barrier);
            pthread_cond_destroy(&data.start_cond);
            pthread_mutex_destroy(&data.start_mutex);
            free(threads);
            free(args);
            return -1;
        }

        created++;
    }

    pthread_mutex_lock(&data.start_mutex);
    data.start_state = 1;
    pthread_cond_broadcast(&data.start_cond);
    pthread_mutex_unlock(&data.start_mutex);

    pthread_barrier_wait(&data.barrier);

    int result = 0;

    for (int kb = 0; kb < n; kb += B){
        int bs = (kb + B <= n) ? B : (n - kb);

        if (factor_panel(A, A_inv, col_perm, data.swaps, n, kb, bs, eps) != 0){
            result = -1;
            break;
        }

        data.kb = kb;
        data.bs = bs;

        pthread_barrier_wait(&data.barrier);
        pthread_barrier_wait(&data.barrier);
    }

    data.restore_perm = (result == 0) ? 1 : 0;
    data.stop = 1;
    pthread_barrier_wait(&data.barrier);

    if (result == 0){
        pthread_barrier_wait(&data.barrier);
    }

    for (int t = 0; t < num_threads; t++){
        pthread_join(threads[t], NULL);
    }

    pthread_barrier_destroy(&data.barrier);
    pthread_cond_destroy(&data.start_cond);
    pthread_mutex_destroy(&data.start_mutex);

    free(threads);
    free(args);

    return result;
}

typedef struct{
    const double* A;
    const double* A_inv;
    int n;
    int row_start;
    int row_end;
    double local_max;
}NormWorkerArg;

static void* norm_worker(void* arg){
    NormWorkerArg* w = (NormWorkerArg*)arg;
    const double* A = w->A;
    const double* A_inv = w->A_inv;
    const int n = w->n;

    double* row_buf = (double*)malloc((size_t)n * sizeof(double));
    if (!row_buf){
        w->local_max = -1.0;
        return NULL;
    }

    double max_row_sum = 0.0;

    for (int i = w->row_start; i < w->row_end; i++){
        for (int j = 0; j < n; j++){
            row_buf[j] = 0.0;
        }

        const double* rowA = A + (size_t)i * (size_t)n;
        for (int k = 0; k < n; k++){
            double a_ik = rowA[k];
            if (a_ik == 0.0){
                continue;
            }
            const double* rowInvK = A_inv + (size_t)k * (size_t)n;
            for (int j = 0; j < n; j++){
                row_buf[j] += a_ik * rowInvK[j];
            }
        }

        row_buf[i] -= 1.0;

        double row_sum = 0.0;
        for (int j = 0; j < n; j++){
            row_sum += fabs(row_buf[j]);
        }

        if (row_sum > max_row_sum){
            max_row_sum = row_sum;
        }
    }

    free(row_buf);
    w->local_max = max_row_sum;
    return NULL;
}

double norm_of_the_diff_parallel(const double* A, const double* A_inv, int n, int num_threads){
    if (!A || !A_inv || n <= 0){
        return -1.0;
    }

    if (num_threads <= 0){
        num_threads = 1;
    }
    if (num_threads > n){
        num_threads = n;
    }

    pthread_t* threads = (pthread_t*)malloc((size_t)num_threads * sizeof(pthread_t));
    NormWorkerArg* args = (NormWorkerArg*)malloc((size_t)num_threads * sizeof(NormWorkerArg));

    if (!threads || !args){
        free(threads);
        free(args);
        return -1.0;
    }

    int created = 0;
    for (int t = 0; t < num_threads; t++){
        args[t].A = A;
        args[t].A_inv = A_inv;
        args[t].n = n;
        args[t].row_start = (int)((long long)n * t / num_threads);
        args[t].row_end = (int)((long long)n * (t + 1) / num_threads);
        args[t].local_max = 0.0;

        if (pthread_create(&threads[t], NULL, norm_worker, &args[t]) != 0){
            break;
        }
        created++;
    }

    double global_max = 0.0;
    for (int t = 0; t < created; t++){
        pthread_join(threads[t], NULL);
        if (args[t].local_max < 0.0){
            global_max = -1.0;
        } else if (global_max >= 0.0 && args[t].local_max > global_max){
            global_max = args[t].local_max;
        }
    }

    if (created < num_threads && global_max >= 0.0){
        NormWorkerArg tail;
        tail.A = A;
        tail.A_inv = A_inv;
        tail.n = n;
        tail.row_start = args[created].row_start;
        tail.row_end = n;
        tail.local_max = 0.0;
        norm_worker(&tail);
        if (tail.local_max < 0.0){
            global_max = -1.0;
        } else if (tail.local_max > global_max){
            global_max = tail.local_max;
        }
    }

    free(threads);
    free(args);

    return global_max;
}

double norm_of_the_diff(const double* A, const double* A_inv, int n) {
    return norm_of_the_diff_parallel(A, A_inv, n, 4);
}