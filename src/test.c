#include <stdio.h>
//#include "matrix.h"
#include "mnist_loader.h"


int main(void) {
    Dataset train = mnist_load("data/train-images-idx3-ubyte", "data/train-labels-idx1-ubyte");
    printf("Berhasil memuat %d gambar!\n\n", train.count);

    mnist_print_sample(&train, 0); // Harus tampil angka 5

    mnist_free(&train);
    return 0;
}

/*
gcc -std=c17 -Wall -Wextra -Iinclude src/test.c src/matrix.c -lm -o build/test
gcc -std=c17 -Wall -Wextra -Iinclude src/test.c src/mnist_loader.c src/matrix.c -lm -o build/test
 */

// int main(void){
//     Matrix a = matrix_create(2, 2);
//     a.data[0 * a.cols + 0] = 2.0f;   
//     a.data[1 * a.cols + 0] = 1.0f;   
//     a.data[1 * a.cols + 1] = 2.0f;   
//     a.data[0 * a.cols + 1] = 1.0f;  
// 
//     Matrix b = matrix_create(2, 1);
//     b.data[0 * b.cols + 0] = 1.0f;   
//     b.data[1 * b.cols + 0] = 2.0f; 
// 
//     Matrix c = matrix_create(2, 1);
//     matrix_mul(&c, &a, &b);
//     matrix_print(&c, "c");
// 
//     matrix_free(&a);
//     matrix_free(&b);
//     matrix_free(&c);
//     return 0;
// }