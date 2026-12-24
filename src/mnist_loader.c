#include "mnist_loader.h"
#include "matrix.h"
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>

// Helper internal (static): membalik 4 byte dari Big-Endian ke Little-Endian
static uint32_t reverse_int(uint32_t val) {
    return ((val & 0xFF000000) >> 24) |
           ((val & 0x00FF0000) >> 8)  |
           ((val & 0x0000FF00) << 8)  |
           ((val & 0x000000FF) << 24);
}

static uint32_t read_uint32_be(FILE *fp) {
    uint32_t val = 0;
    if (fread(&val, sizeof(uint32_t), 1, fp) != 1) {
        fprintf(stderr, "err: mnist header read fail\n");
        exit(EXIT_FAILURE);
    }
    return reverse_int(val);
}

Dataset mnist_load(const char *img_path, const char *label_path){
    FILE *img_fp = fopen(img_path, "rb");
    FILE *label_fp = fopen(label_path, "rb");

    if(!img_fp || !label_fp){
        fprintf(stderr, "err: failed to open mnist file (%s / %s)\n", img_path, label_path);
        exit(EXIT_FAILURE);
    }

    //read header gambar
    uint32_t img_magic = read_uint32_be(img_fp);
    uint32_t num_img = read_uint32_be(img_fp);
    uint32_t rows = read_uint32_be(img_fp);
    uint32_t cols = read_uint32_be(img_fp);

    //read label header
    uint32_t lbl_magic = read_uint32_be(label_fp);
    uint32_t num_labels = read_uint32_be(label_fp);

    //checker
    if (img_magic != 2051 || lbl_magic != 2049 || num_img != num_labels) {
        fprintf(stderr, "err: not a valid format of MNIST Dataset!\n");
        exit(EXIT_FAILURE);
    }

    int count = (int)num_img;
    int img_size = (int)(rows*cols);

    Dataset ds;
    ds.count = count;
    ds.images = matrix_create(count, img_size);
    ds.labels = matrix_create(count, 10);

    //image reading
    unsigned char *img_buf = (unsigned char *)malloc(img_size);
    unsigned char *label_buf = (unsigned char *)malloc(count);
    if(!img_buf || !label_buf){
        fprintf(stderr, "err: mnist buffer allocation failed\n");
        exit(EXIT_FAILURE);
    }

    //read all label and convert to 1-hot-encoding
    if(fread(label_buf, sizeof(unsigned char), count, label_fp) != (size_t)count){
        fprintf(stderr, "err: failed to read label data\n");
        exit(EXIT_FAILURE);
    }

    for(int i = 0; i < count; i++){
        ds.labels.data[i * 10 + label_buf[i]] = 1.0f;
    }

    //scan all image and normalize from 0-255 -> 0.0f-1.0f
    for(int i = 0; i < count; i++){
        if (fread(img_buf, sizeof(unsigned char), img_size, img_fp) != (size_t)img_size) {
            fprintf(stderr, "err: fail to read image-%d\n", i);
            exit(EXIT_FAILURE);
        }
        for (int p = 0; p < img_size; p++) {
            ds.images.data[i * img_size + p] = (float)img_buf[p] / 255.0f;
        }
    } 

    //free memories
    free(img_buf);
    free(label_buf);
    fclose(img_fp);
    fclose(label_fp);

    return ds;
}