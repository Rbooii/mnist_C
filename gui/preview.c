// this is a program to view current data, written in C/SDL3 libary for ease
// even tho this GUI program uses external library, 
// the NN/Mnist digit recognition code 100% guaranteed remain clean from any external ML libraries

#include <SDL3/SDL.h>
#include <SDL3/SDL_main.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "mnist_loader.h"

#define IMG_W 28
#define IMG_H 28
#define SCALE 10
#define WIN_W 360
#define WIN_H 360

enum { BTN_FIRST, BTN_PREV, BTN_NEXT, BTN_LAST, BTN_RAND, BTN_COUNT };
static const char *BTN_LABEL[BTN_COUNT] = {"<<", "<", ">", ">>", "Rand"};

static int sample_label(const Dataset *ds, int idx) {
    const float *row = &ds->labels.data[idx * ds->labels.cols];
    for (int j = 0; j < 10; j++)
        if (row[j] > 0.5f) return j;
    return -1;
}

static void update_texture(SDL_Texture *tex, Uint32 *px,
                           const Dataset *ds, int idx) {
    const float *row = &ds->images.data[idx * ds->images.cols];
    for (int p = 0; p < IMG_W * IMG_H; p++) {
        Uint8 g = (Uint8)(row[p] * 255.0f + 0.5f);
        px[p] = (0xFFu << 24) | ((Uint32)g << 16) | ((Uint32)g << 8) | g;
    }
    SDL_UpdateTexture(tex, NULL, px, IMG_W * sizeof(Uint32));
}

static void layout_buttons(SDL_FRect *btns) {
    for (int i = 0; i < BTN_COUNT; i++) {
        btns[i].x = 8.0f + i * 70.0f;
        btns[i].y = 310.0f;
        btns[i].w = 64.0f;
        btns[i].h = 34.0f;
    }
}

static bool point_in_rect(float x, float y, const SDL_FRect *r) {
    return x >= r->x && x <= r->x + r->w && y >= r->y && y <= r->y + r->h;
}

static void move_index(int *idx, int delta, int count) {
    *idx = ((*idx + delta) % count + count) % count;
}

static void apply_button(int btn, int *idx, int count) {
    switch (btn) {
        case BTN_FIRST: *idx = 0; break;
        case BTN_PREV:  move_index(idx, -1, count); break;
        case BTN_NEXT:  move_index(idx, +1, count); break;
        case BTN_LAST:  *idx = count - 1; break;
        case BTN_RAND:  *idx = rand() % count; break;
    }
}

int main(int argc, char **argv) {
    const char *img_path = argc > 1 ? argv[1] : "data/train-images-idx3-ubyte";
    const char *label_path = argc > 2 ? argv[2] : "data/train-labels-idx1-ubyte";

    Dataset ds = mnist_load(img_path, label_path);
    if (ds.count <= 0) {
        fprintf(stderr, "err: dataset kosong\n");
        mnist_free(&ds);
        return 1;
    }
    srand((unsigned)time(NULL));

    if (!SDL_Init(SDL_INIT_VIDEO)) {
        fprintf(stderr, "SDL_Init: %s\n", SDL_GetError());
        mnist_free(&ds);
        return 1;
    }

    SDL_Window *win = SDL_CreateWindow("MNIST Preview", WIN_W, WIN_H, 0);
    if (!win) {
        fprintf(stderr, "SDL_CreateWindow: %s\n", SDL_GetError());
        SDL_Quit();
        mnist_free(&ds);
        return 1;
    }

    SDL_Renderer *ren = SDL_CreateRenderer(win, NULL);
    if (!ren) {
        fprintf(stderr, "SDL_CreateRenderer: %s\n", SDL_GetError());
        SDL_DestroyWindow(win);
        SDL_Quit();
        mnist_free(&ds);
        return 1;
    }

    SDL_Texture *tex = SDL_CreateTexture(ren, SDL_PIXELFORMAT_ARGB8888,
                                         SDL_TEXTUREACCESS_STREAMING,
                                         IMG_W, IMG_H);
    if (!tex) {
        fprintf(stderr, "SDL_CreateTexture: %s\n", SDL_GetError());
        SDL_DestroyRenderer(ren);
        SDL_DestroyWindow(win);
        SDL_Quit();
        mnist_free(&ds);
        return 1;
    }
    SDL_SetTextureScaleMode(tex, SDL_SCALEMODE_NEAREST);

    Uint32 px[IMG_W * IMG_H];
    SDL_FRect img_rect = {40.0f, 8.0f, IMG_W * SCALE, IMG_H * SCALE};
    SDL_FRect btns[BTN_COUNT];
    layout_buttons(btns);

    int idx = 0, shown = -1;
    bool running = true;

    while (running) {
        SDL_Event ev;
        while (SDL_PollEvent(&ev)) {
            if (ev.type == SDL_EVENT_QUIT) {
                running = false;
            } else if (ev.type == SDL_EVENT_KEY_DOWN) {
                switch (ev.key.key) {
                    case SDLK_ESCAPE:   running = false; break;
                    case SDLK_RIGHT:    move_index(&idx, +1, ds.count); shown = -1; break;
                    case SDLK_LEFT:     move_index(&idx, -1, ds.count); shown = -1; break;
                    case SDLK_PAGEDOWN: move_index(&idx, +100, ds.count); shown = -1; break;
                    case SDLK_PAGEUP:   move_index(&idx, -100, ds.count); shown = -1; break;
                    case SDLK_HOME:     idx = 0; shown = -1; break;
                    case SDLK_END:      idx = ds.count - 1; shown = -1; break;
                    case SDLK_R:        idx = rand() % ds.count; shown = -1; break;
                    default: break;
                }
            } else if (ev.type == SDL_EVENT_MOUSE_BUTTON_DOWN &&
                       ev.button.button == SDL_BUTTON_LEFT) {
                for (int b = 0; b < BTN_COUNT; b++) {
                    if (point_in_rect(ev.button.x, ev.button.y, &btns[b])) {
                        apply_button(b, &idx, ds.count);
                        shown = -1;
                        break;
                    }
                }
            } else if (ev.type == SDL_EVENT_MOUSE_WHEEL) {
                int step = ev.wheel.y > 0 ? -1 : 1;
                move_index(&idx, step, ds.count);
                shown = -1;
            }
        }

        if (shown != idx) {
            update_texture(tex, px, &ds, idx);
            shown = idx;
        }

        SDL_SetRenderDrawColor(ren, 24, 24, 28, 255);
        SDL_RenderClear(ren);
        SDL_RenderTexture(ren, tex, NULL, &img_rect);

        for (int b = 0; b < BTN_COUNT; b++) {
            SDL_SetRenderDrawColor(ren, 70, 90, 140, 255);
            SDL_RenderFillRect(ren, &btns[b]);

            float tw = (float)strlen(BTN_LABEL[b]) * SDL_DEBUG_TEXT_FONT_CHARACTER_SIZE;
            SDL_SetRenderDrawColor(ren, 235, 235, 240, 255);
            SDL_RenderDebugText(ren,
                btns[b].x + (btns[b].w - tw) / 2.0f,
                btns[b].y + (btns[b].h - SDL_DEBUG_TEXT_FONT_CHARACTER_SIZE) / 2.0f,
                BTN_LABEL[b]);
        }

        SDL_SetRenderDrawColor(ren, 220, 220, 225, 255);
        SDL_RenderDebugTextFormat(ren, 40.0f, 292.0f,
            "Index %d/%d  Label: %d", idx, ds.count, sample_label(&ds, idx));

        SDL_RenderPresent(ren);
        SDL_Delay(16);
    }

    SDL_DestroyTexture(tex);
    SDL_DestroyRenderer(ren);
    SDL_DestroyWindow(win);
    SDL_Quit();
    mnist_free(&ds);
    return 0;
}