#include "matrix.h"
#include <stddef.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <math.h>

Matrix matrix_create(int rows, int cols){
    Matrix m;
    m.rows = rows;
    m.cols = cols;
    m.data = (float *)calloc((size_t)(rows*cols), sizeof(float));
    if(!m.data){
        fprintf(
            stderr,
            "err : memory allocation for matrix failed [%dx%d]\n",
            rows, cols
        );
        exit(EXIT_FAILURE);
    }
    return m;
}

void matrix_free(Matrix *m){
    if(m == NULL) return;
    if(m != NULL && m->data){
        free(m->data);
        m->data = NULL;
    }
    m->rows = m->cols = 0;
    return;
}

void matrix_zero(Matrix *m){
    memset(m->data, 0, (size_t)m->rows*m->cols*sizeof(float));
}

void matrix_print(const Matrix *m, const char *name) {
    printf("Matrix %s (%dx%d):\n", name, m->rows, m->cols);
    for (int i = 0; i < m->rows; i++) {
        for (int j = 0; j < m->cols; j++) {
            printf("%7.3f ", m->data[i * m->cols + j]);
        }
        printf("\n");
    }
}

void matrix_fill_random(Matrix *m, float scale){
    int total = m->rows * m->cols;
    for(int i = 0; i < total; i++){
        float x = ((float)rand()/(float)RAND_MAX)*2.0f-1.0f;
        m->data[i] = x*scale;
    }
}

void matrix_add_bias(Matrix *Z, const Matrix *b){
    for(int i = 0; i < Z->rows; i++){
        for(int j = 0; j < Z->cols; j++){
            Z->data[i * Z->cols + j] += b->data[j];
        }
    }
}

void matrix_mul(Matrix *c, const Matrix *A, const Matrix *B){
    int colA = A->cols;
    int rowB = B->rows;
    if(colA != rowB || c->rows != A->rows || c->cols != B->cols) {
        fprintf(
            stderr,
            "err : matrix multiplication size mismatch"
        );
        exit(EXIT_FAILURE);
    }
    matrix_zero(c);
    for(int i = 0; i < A->rows; i++){
        for(int j = 0; j < A->cols; j++){
            float val = A->data[i*A->cols+j];
            for(int k = 0; k < B->cols; k++){
                c->data[i*c->cols+k] += val*B->data[j*B->cols+k];
            }
        }
    }
}


// A^T * B
void matrix_mul_tn(Matrix *c, const Matrix *A, const Matrix *B){
    if(A->rows != B->rows || c->rows != A->cols || c->cols != B->cols) {
        fprintf(
            stderr,
            "err : matrix multiplication size mismatch"
        );
        exit(EXIT_FAILURE);
    }
    matrix_zero(c);
    for (int k = 0; k < A->rows; k++) {
        for (int i = 0; i < A->cols; i++) {
            float a_val = A->data[k * A->cols + i]; // sama dengan A^T[i, k]
            for (int j = 0; j < B->cols; j++) {
                c->data[i * c->cols + j] += a_val * B->data[k * B->cols + j];
            }
        }
    }
}

void matrix_mul_nt(Matrix *c, const Matrix *A, const Matrix *B) {
    if(A->cols != B->cols || c->rows != A->rows || c->cols != B->rows) {
        fprintf(
            stderr,
            "err : matrix multiplication size mismatch"
        );
        exit(EXIT_FAILURE);
    }
    matrix_zero(c);
    for (int i = 0; i < A->rows; i++) {
        for (int j = 0; j < B->rows; j++) {
            float sum = 0.0f;
            for (int k = 0; k < A->cols; k++) {
                sum += A->data[i * A->cols + k] * B->data[j * B->cols + k]; // B^T[k, j]
            }
            c->data[i * c->cols + j] = sum;
        }
    }
}