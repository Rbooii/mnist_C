#include "matrix.h"
#include "mnist_loader.h"
#include "nn.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

// Mengacak urutan indeks data (Fisher-Yates shuffle) agar model tidak menghafal urutan
static void shuffle_indices(int *indices, int n) {
    for (int i = n - 1; i > 0; i--) {
        int j = rand() % (i + 1);
        int tmp = indices[i];
        indices[i] = indices[j];
        indices[j] = tmp;
    }
}

// Menyalin 1 mini-batch baris dari Dataset ke matriks X dan Y
static void fill_batch(const Dataset *ds, const int *indices, int start, int batch_size,
                       Matrix *X, Matrix *Y) {
    int img_size = ds->images.cols; // 784
    int num_classes = ds->labels.cols; // 10

    for (int i = 0; i < batch_size; i++) {
        int idx = indices[start + i];
        memcpy(&X->data[i * img_size],
               &ds->images.data[idx * img_size],
               (size_t)img_size * sizeof(float));
        memcpy(&Y->data[i * num_classes],
               &ds->labels.data[idx * num_classes],
               (size_t)num_classes * sizeof(float));
    }
}

// Menghitung akurasi & rata-rata loss pada seluruh Dataset (tanpa update bobot)
static float evaluate(Network *net, const Dataset *ds, Matrix *X, Matrix *Y, float *out_loss) {
    int batch_size = net->batch_size;
    int num_batches = ds->count / batch_size;
    int correct = 0;
    int total = num_batches * batch_size;
    float loss_sum = 0.0f;

    int img_size = ds->images.cols;
    int num_classes = ds->labels.cols;

    for (int b = 0; b < num_batches; b++) {
        int start = b * batch_size;
        memcpy(X->data, &ds->images.data[start * img_size],
               (size_t)batch_size * img_size * sizeof(float));
        memcpy(Y->data, &ds->labels.data[start * num_classes],
               (size_t)batch_size * num_classes * sizeof(float));

        nn_forward(net, X);
        loss_sum += nn_compute_loss(net, Y);

        for (int i = 0; i < batch_size; i++) {
            int pred = nn_predict_row(&net->a2, i);
            int target = nn_predict_row(Y, i); // Karena one-hot, argmax = label asli
            if (pred == target) correct++;
        }
    }

    if (out_loss) *out_loss = loss_sum / (float)num_batches;
    return (float)correct / (float)total * 100.0f;
}

int main(void) {
    // Seed angka acak untuk inisialisasi bobot & shuffling
    srand((unsigned int)time(NULL));

    // 1. Hyperparameter
    const int input_size    = 784;
    const int hidden_size   = 128;
    const int output_size   = 10;
    const int batch_size    = 64;
    const int epochs        = 10;
    const float lr          = 0.1f;

    // 2. Muat dataset MNIST
    printf("Memuat dataset MNIST...\n");
    Dataset train = mnist_load("data/train-images-idx3-ubyte", "data/train-labels-idx1-ubyte");
    Dataset test  = mnist_load("data/t10k-images-idx3-ubyte",  "data/t10k-labels-idx1-ubyte");
    printf("Selesai: %d train, %d test\n\n", train.count, test.count);

    // 3. Buat neural network & buffer mini-batch
    Network net = nn_create(input_size, hidden_size, output_size, batch_size);
    Matrix X_batch = matrix_create(batch_size, input_size);
    Matrix Y_batch = matrix_create(batch_size, output_size);

    // Array indeks untuk shuffling tiap epoch
    int *indices = (int *)malloc((size_t)train.count * sizeof(int));
    if (!indices) {
        fprintf(stderr, "Error: gagal alokasi array indices\n");
        return EXIT_FAILURE;
    }
    for (int i = 0; i < train.count; i++) indices[i] = i;

    int num_batches = train.count / batch_size;

    // 4. Training loop
    printf("Mulai training (%d epoch, batch_size=%d, lr=%.2f)...\n", epochs, batch_size, lr);
    for (int epoch = 1; epoch <= epochs; epoch++) {
        shuffle_indices(indices, train.count);
        float epoch_loss = 0.0f;

        for (int b = 0; b < num_batches; b++) {
            fill_batch(&train, indices, b * batch_size, batch_size, &X_batch, &Y_batch);

            nn_forward(&net, &X_batch);
            epoch_loss += nn_compute_loss(&net, &Y_batch);
            nn_backward(&net, &X_batch, &Y_batch);
            nn_update(&net, lr);
        }

        float train_loss = epoch_loss / (float)num_batches;
        float test_loss = 0.0f;
        float test_acc = evaluate(&net, &test, &X_batch, &Y_batch, &test_loss);

        printf("Epoch %2d/%d | Train Loss: %.4f | Test Loss: %.4f | Test Acc: %.2f%%\n",
               epoch, epochs, train_loss, test_loss, test_acc);
    }

    // 5. Simpan model ke folder models/
    nn_save(&net, "models/mnist_mlp.bin");

    // 6. Demo prediksi 1 sampel dari test set
    printf("\nContoh prediksi pada sampel test #0:\n");
    mnist_print_sample(&test, 0);
    memcpy(X_batch.data, test.images.data, (size_t)input_size * sizeof(float));
    nn_forward(&net, &X_batch);
    int pred = nn_predict_row(&net.a2, 0);
    printf("Prediksi model: %d (probabilitas: %.2f%%)\n",
           pred, net.a2.data[pred] * 100.0f);

    // 7. Bersihkan seluruh memori
    free(indices);
    matrix_free(&X_batch);
    matrix_free(&Y_batch);
    nn_free(&net);
    mnist_free(&train);
    mnist_free(&test);

    return EXIT_SUCCESS;
}