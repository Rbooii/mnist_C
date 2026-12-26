#include "nn.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

// helper -> relu + softmax forward
static void ReLU_forward(Matrix *A, const Matrix *Z){
    int total = Z->cols * Z->rows;
    for(int i = 0; i < total; i++){
        A->data[i] = (Z->data[i] > 0.0f) ? Z->data[i] : 0.0f;
    }
}

static void SoftMax_forward(Matrix *A, const Matrix *Z){
    for(int i = 0; i < Z->rows; i++){
        float *z_row = &Z->data[i*Z->cols];
        float *a_row = &A->data[i*A->cols];

        float max_z = z_row[0];
        for(int j = 1; j < Z->cols; j++){
            if(z_row[j] > max_z) max_z = z_row[j];
        }

        float sum = 0.0f;
        for (int j = 0; j < Z->cols; j++) {
            a_row[j] = expf(z_row[j] - max_z);
            sum += a_row[j];
        }

        for (int j = 0; j < Z->cols; j++) {
            a_row[j] /= sum;
        }
    }
}