# MNIST Neural Network in Pure C

Implementasi *Multi-Layer Perceptron* (MLP) untuk pengenalan digit tulisan tangan (dataset MNIST) yang ditulis 100% dari nol menggunakan bahasa C, tanpa library eksternal (murni `stdio.h`, `stdlib.h`, `math.h`, dan `string.h`).

---

## 1. Peta File: Apa yang Harus Ada & Tujuannya

### `include/matrix.h` & `src/matrix.c`
**Goal:** Menyediakan fondasi matematika aljabar linear (tanpa BLAS) yang ramah *cache* CPU dan bebas *memory leak*.

| Yang Harus Ada | Fungsi / Tujuan |
| :--- | :--- |
| `struct Matrix { int rows, cols; float *data; }` | Menyimpan matriks 2D sebagai array 1D *contiguous* (`data[r * cols + c]`) agar akses memori cepat. |
| `mat_create()` / `mat_free()` | Alokasi (`calloc`) dan dealokasi (`free`) memori matriks di *heap*. |
| `mat_mul()` | Perkalian matriks standar $C = A \times B$ dengan urutan loop `i -> k -> j` agar *cache-friendly*. |
| `mat_mul_tn()` / `mat_mul_nt()` | Perkalian dengan *transpose* ($A^T B$ dan $A B^T$) yang wajib ada untuk *backpropagation*. |
| `mat_add_bias()` / `mat_fill_random()` | Menambahkan vektor bias ke setiap baris/kolom dan inisialisasi bobot acak (*He initialization*). |

### `include/mnist_loader.h` & `src/mnist_loader.c`
**Goal:** Mengubah file biner mentah MNIST (`.idx*-ubyte`) menjadi struktur data `Matrix` yang siap dilatih.

| Yang Harus Ada | Fungsi / Tujuan |
| :--- | :--- |
| `struct Dataset { Matrix images; Matrix labels; int count; }` | Wadah satu paket untuk gambar (ukuran `N x 784`) dan label (*one-hot* ukuran `N x 10`). |
| `reverse_int()` (*static helper*) | Menukar urutan byte (*byte swap*) karena header file MNIST berformat **big-endian**. |
| `load_mnist_images()` | Membaca header gambar, membaca piksel `0–255`, lalu menormalisasi ke `float` `0.0–1.0`. |
| `load_mnist_labels()` | Membaca label digit `0–9` dan mengubahnya ke *one-hot encoding* (misal angka 3 → `[0,0,0,1,0,0,0,0,0,0]`). |
| `dataset_free()` | Membebaskan memori gambar dan label setelah selesai digunakan. |

### `include/nn.h` & `src/nn.c`
**Goal:** Mengelola arsitektur jaringan saraf, proses belajar (*forward*, *loss*, *backward*, *update*), dan penyimpanan model.

| Yang Harus Ada | Fungsi / Tujuan |
| :--- | :--- |
| `struct Network` | Menyimpan bobot & bias (`W1, b1, W2, b2`), serta gradien/cache sementara (`Z1, A1, Z2, A2`). |
| `nn_create()` / `nn_free()` | Membuat jaringan dengan ukuran layer tertentu (misal `784 -> 128 -> 10`) dan menginisialisasi bobotnya. |
| `relu()` & `relu_deriv()` | Fungsi aktivasi *hidden layer* dan turunannya. |
| `softmax()` | Mengubah *logits* output menjadi probabilitas (wajib kurangi dengan `max_z` agar tidak *overflow*). |
| `cross_entropy_loss()` | Menghitung seberapa besar error prediksi terhadap label asli. |
| `nn_forward()` | Menjalankan *forward pass* dari input sampai probabilitas output. |
| `nn_backward()` | Menghitung gradien (`dW2, db2, dW1, db1`) dari output mundur ke input. |
| `nn_update()` | Memperbarui bobot dengan SGD: $W = W - \eta \cdot dW$. |
| `nn_save()` / `nn_load()` | Menyimpan/memuat bobot ke file biner di folder `models/` agar tidak perlu training ulang. |

### `src/main.c`
**Goal:** Menjadi konduktor utama yang menghubungkan loader, jaringan, dan loop pelatihan.

| Yang Harus Ada | Fungsi / Tujuan |
| :--- | :--- |
| Pengaturan *hyperparameter* | `epochs`, `batch_size`, `learning_rate`, `hidden_size`. |
| *Training loop* & *shuffling* | Mengacak urutan indeks data di setiap epoch, lalu memanggil `forward -> backward -> update`. |
| *Logging* & evaluasi | Menampilkan *loss* serta akurasi pada *training set* dan *test set* di tiap epoch. |
| Pembersihan memori | Memanggil `dataset_free()` dan `nn_free()` sebelum `return 0;`. |

---

## 2. Panduan Belajar: Peran & Aturan Penulisan `.h` vs `.c`

Saat membangun proyek C multi-file, pola pikir utamanya adalah memisahkan **Antarmuka (*Interface*)** dan **Implementasi (*Implementation*)**.

### A. Aturan File Header (`.h`) — "Kontrak Publik"
1. **Selalu pakai *Include Guard*** supaya compiler tidak membaca definisi yang sama dua kali:
   ```c
   #ifndef NAMA_FILE_H
   #define NAMA_FILE_H
   // ... deklarasi struct & fungsi ...
   #endif