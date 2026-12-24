#include <stdio.h>
#include "matrix.h"

/*
gcc -std=c17 -Wall -Wextra -Iinclude src/test.c src/matrix.c -lm -o build/test
 */

int main(void){
    Matrix a = matrix_create(2, 2);
    a.data[0 * a.cols + 0] = 2.0f;   
    a.data[1 * a.cols + 0] = 1.0f;   
    a.data[1 * a.cols + 1] = 2.0f;   
    a.data[0 * a.cols + 1] = 1.0f;  

    Matrix b = matrix_create(2, 1);
    b.data[0 * b.cols + 0] = 1.0f;   
    b.data[1 * b.cols + 0] = 2.0f; 

    Matrix c = matrix_create(2, 1);
    matrix_mul(&c, &a, &b);
    matrix_print(&c, "c");

    matrix_free(&a);
    matrix_free(&b);
    matrix_free(&c);
    return 0;
}