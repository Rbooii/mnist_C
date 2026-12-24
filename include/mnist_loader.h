#ifndef MNIST_LOADER_H
#define MNIST_LOADER_H

#include "matrix.h"

typedef struct {
    Matrix images;
    Matrix labels;
    int count;
} Dataset;

Dataset mnist_load(const char *img_path, const char *label_path);
void mnist_free(Dataset *x);
void mnist_print_sample(const Dataset *x, int index);
#endif