#ifndef MATRIX_H
#define MATRIX_H

// 1d matrix array (l1 optimization)
/*
    instead of using 2d array (inneficient memory)
    we are using 1d array manipulation
    index = r * cols + c

    example if we have a 2x3 matrix
    row[0] -> data[0], data[1], data[2]; 
    row[1] -> data[3], data[4], data[5]

    why ? because when we access the matrix,
    computer will automatically 
    load it into L1 cpu cache
*/
typedef struct Matrix {
    int rows;
    int cols;
    float *data;
} Matrix;

// create & memory management
Matrix matrix_create(int rows, int cols);
void matrix_free(Matrix *m);
void matrix_zero(Matrix *m);

//init & utility funcs
void matrix_fill_random(Matrix *m , float scale);
void matrix_add_bias(Matrix *Z, const Matrix *b);
void matrix_print(const Matrix *m, const char *name);

//multiplication
// c = a*b
void matrix_mul(Matrix *c, const Matrix *A, const Matrix *B); 
// c = A^T * B
void matrix_mul_tn(Matrix *c, const Matrix *A, const Matrix *B);
// c = A * B^T
void matrix_mul_nt(Matrix *c, const Matrix *A, const Matrix *B);
#endif