#include "nn.h"
#include <stdio.h>
#include <stdlib.h>
#include <matrix.h>
#include <math.h>

// Helper Aktivasi Internal (static) 

// ReLU(z1) = max(0, z1)
static void relu_forward(Matrix *A, const Matrix *Z) {
    int total = Z->rows * Z->cols;
    for (int i = 0; i < total; i++) {
        A->data[i] = (Z->data[i] > 0.0f) ? Z->data[i] : 0.0f;
    }
}

// Softmax(z2) per baris dengan stabilitas numerik (kurangi max_z)
static void softmax_forward(Matrix *A, const Matrix *Z) {
    for (int i = 0; i < Z->rows; i++) {
        float *z_row = &Z->data[i * Z->cols];
        float *a_row = &A->data[i * A->cols];

        float max_z = z_row[0];
        for (int j = 1; j < Z->cols; j++) {
            if (z_row[j] > max_z) max_z = z_row[j];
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

Network nn_create(int input_size, int hidden_size, int output_size, int batch_size) {
    Network net = {0};
    net.input_size  = input_size;
    net.hidden_size = hidden_size;
    net.output_size = output_size;
    net.batch_size  = batch_size;

    // Alokasi bobot & bias
    net.w1 = matrix_create(input_size, hidden_size);
    net.b1 = matrix_create(1, hidden_size);
    net.w2 = matrix_create(hidden_size, output_size);
    net.b2 = matrix_create(1, output_size);

    // He initialization untuk ReLU: scale = sqrt(2 / n_in)
    float scale1 = sqrtf(2.0f / (float)input_size);
    float scale2 = sqrtf(2.0f / (float)hidden_size);
    matrix_fill_random(&net.w1, scale1);
    matrix_fill_random(&net.w2, scale2);
    // b1 dan b2 tetap 0 (dari calloc di matrix_create)

    // Alokasi cache forward pass
    net.z1 = matrix_create(batch_size, hidden_size);
    net.a1 = matrix_create(batch_size, hidden_size);
    net.z2 = matrix_create(batch_size, output_size);
    net.a2 = matrix_create(batch_size, output_size);

    // Alokasi buffer backpropagation
    net.dZ2 = matrix_create(batch_size, output_size);
    net.dW2 = matrix_create(hidden_size, output_size);
    net.db2 = matrix_create(1, output_size);

    net.dA1 = matrix_create(batch_size, hidden_size);
    net.dZ1 = matrix_create(batch_size, hidden_size);
    net.dW1 = matrix_create(input_size, hidden_size);
    net.db1 = matrix_create(1, hidden_size);

    return net;
}

void nn_free(Network *net) {
    matrix_free(&net->w1); matrix_free(&net->b1);
    matrix_free(&net->w2); matrix_free(&net->b2);

    matrix_free(&net->z1); matrix_free(&net->a1);
    matrix_free(&net->z2); matrix_free(&net->a2);

    matrix_free(&net->dZ2); matrix_free(&net->dW2); matrix_free(&net->db2);
    matrix_free(&net->dA1); matrix_free(&net->dZ1); matrix_free(&net->dW1); matrix_free(&net->db1);
}

//Forward Pass
void nn_forward(Network *net, const Matrix *X) {
    // 1. z1 = X * w1 + b1
    matrix_mul(&net->z1, X, &net->w1);
    matrix_add_bias(&net->z1, &net->b1);

    // 2. A1 = ReLU(z1)
    relu_forward(&net->a1, &net->z1);

    // 3. z2 = A1 * w2 + b2
    matrix_mul(&net->z2, &net->a1, &net->w2);
    matrix_add_bias(&net->z2, &net->b2);

    // 4. A2 = Softmax(z2)
    softmax_forward(&net->a2, &net->z2);
}

//Cross-Entropy Loss
float nn_compute_loss(const Network *net, const Matrix *Y) {
    float total_loss = 0.0f;
    const float eps = 1e-7f;
    int N = net->batch_size;
    int C = net->output_size;

    for (int i = 0; i < N; i++) {
        for (int c = 0; c < C; c++) {
            float y_val = Y->data[i * C + c];
            if (y_val > 0.0f) { // Karena Y one hot encoding, jadi hanya 1 kelas bernilai 1.0
                float prob = net->a2.data[i * C + c];
                total_loss -= y_val * logf(prob + eps);
            }
        }
    }
    return total_loss / (float)N;
}

//Backpropagation
void nn_backward(Network *net, const Matrix *X, const Matrix *Y) {
    int N = net->batch_size;
    float inv_N = 1.0f / (float)N;

    // 1. dz2 = (1/N) * (A2 - Y)
    int out_total = N * net->output_size;
    for (int i = 0; i < out_total; i++) {
        net->dZ2.data[i] = (net->a2.data[i] - Y->data[i]) * inv_N;
    }

    // 2. dw2 = A1^T * dz2
    matrix_mul_tn(&net->dW2, &net->a1, &net->dZ2);

    // db2 = sum(dz2) per kolom
    matrix_zero(&net->db2);
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < net->output_size; j++) {
            net->db2.data[j] += net->dZ2.data[i * net->output_size + j];
        }
    }

    // 3. dA1 = dz2 * w2^T
    matrix_mul_nt(&net->dA1, &net->dZ2, &net->w2);

    // dz1 = dA1 ⊙ ReLU'(z1)
    int hid_total = N * net->hidden_size;
    for (int i = 0; i < hid_total; i++) {
        net->dZ1.data[i] = (net->z1.data[i] > 0.0f) ? net->dA1.data[i] : 0.0f;
    }

    // 4. dw1 = X^T * dz1
    matrix_mul_tn(&net->dW1, X, &net->dZ1);

    // db1 = sum(dz1) per kolom
    matrix_zero(&net->db1);
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < net->hidden_size; j++) {
            net->db1.data[j] += net->dZ1.data[i * net->hidden_size + j];
        }
    }
}

// Update Bobot (SGD) (totally not singaporean dollar lol)

static void sgd_step(Matrix *W, const Matrix *dW, float lr) {
    int total = W->rows * W->cols;
    for (int i = 0; i < total; i++) {
        W->data[i] -= lr * dW->data[i];
    }
}

void nn_update(Network *net, float learning_rate) {
    sgd_step(&net->w1, &net->dW1, learning_rate);
    sgd_step(&net->b1, &net->db1, learning_rate);
    sgd_step(&net->w2, &net->dW2, learning_rate);
    sgd_step(&net->b2, &net->db2, learning_rate);
}

// Prediksi & Persistensi Model

int nn_predict_row(const Matrix *A2, int row) {
    int best_class = 0;
    float max_prob = A2->data[row * A2->cols];
    for (int c = 1; c < A2->cols; c++) {
        float prob = A2->data[row * A2->cols + c];
        if (prob > max_prob) {
            max_prob = prob;
            best_class = c;
        }
    }
    return best_class;
}

void nn_save(const Network *net, const char *path) {
    FILE *fp = fopen(path, "wb");
    if (!fp) {
        fprintf(stderr, "err: gagal membuka %s untuk menyimpan model\n", path);
        return;
    }
    fwrite(net->w1.data, sizeof(float), (size_t)net->w1.rows * net->w1.cols, fp);
    fwrite(net->b1.data, sizeof(float), (size_t)net->b1.rows * net->b1.cols, fp);
    fwrite(net->w2.data, sizeof(float), (size_t)net->w2.rows * net->w2.cols, fp);
    fwrite(net->b2.data, sizeof(float), (size_t)net->b2.rows * net->b2.cols, fp);
    fclose(fp);
    printf("Model tersimpan ke %s\n", path);
}

static int read_matrix(Matrix *m, FILE *fp) {
    size_t n = (size_t)m->rows * m->cols;
    return fread(m->data, sizeof(float), n, fp) == n;
}

int nn_load(Network *net, const char *path) {
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        fprintf(stderr, "err: gagal membuka %s untuk memuat model\n", path);
        return 0;
    }
    int ok = read_matrix(&net->w1, fp)
          && read_matrix(&net->b1, fp)
          && read_matrix(&net->w2, fp)
          && read_matrix(&net->b2, fp);
    fclose(fp);
    if (!ok) {
        fprintf(stderr, "err: file model %s tidak lengkap\n", path);
        return 0;
    }
    printf("Model dimuat dari %s\n", path);
    return 1;
}