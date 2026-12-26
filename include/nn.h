#ifndef NN_H
#define NN_H

#include "matrix.h"

typedef struct {
    int input_size; //image matrix size
    int hidden_size; //128 neuron per layer
    int output_size; //output digit 0-9
    int batch_size; //e.g 64 

    //weight & bias
    Matrix w1,b1;
    Matrix w2,b2;

    //forward pass
    Matrix z1,a1;
    Matrix z2,a2;

    //backprop buffer
    Matrix dZ2, dW2, db2;
    Matrix dA1, dZ1, dW1, db1;
} Network;

//memory suff
Network nn_create(int input_size, int hidden_size, int output_size, int batch_size);
void nn_free(Network *net);

// Forward, Loss, Backward, Update
void nn_forward(Network *net, const Matrix *X);
float nn_compute_loss(const Network *net, const Matrix *Y);
void nn_backward(Network *net, const Matrix *X, const Matrix *Y);
void nn_update(Network *net, float learning_rate);

// Evaluasi & Simpan/Muat Model
int nn_predict_row(const Matrix *A2, int row);
void nn_save(const Network *net, const char *path);
void nn_load(Network *net, const char *path);

#endif