#include <SDL3/SDL.h>
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "nn.h"
#include "text.h"

#define WIN_W 1280
#define WIN_H 800
#define SRC_PX 280
#define GRID 28
#define HIDDEN_N 128
#define OUTPUT_N 10
#define BRUSH_MIN 8.0f
#define BRUSH_MAX 30.0f
#define MODEL_PATH "models/mnist_mlp.bin"
#define FONT_DIR "assets/fonts"

#define HIDDEN_X 740.0f
#define HIDDEN_Y0 176.0f
#define HIDDEN_PITCH 4.0f
#define HIDDEN_BAR_H 3.0f

#define OUT_X 928.0f
#define OUT_Y0 292.0f
#define OUT_DY 33.0f
#define OUT_BAR_X 960.0f
#define OUT_BAR_H 10.0f
#define OUT_SEGS 13
#define OUT_SEG_W 9.0f
#define OUT_SEG_GAP 3.0f

#define IN_X0 470.0f
#define IN_Y0 196.0f
#define IN_COLS 8
#define IN_ROWS 98
#define IN_PITCH_X 5.0f
#define IN_PITCH_Y 4.0f
#define IN_NODE_W 4.0f
#define IN_NODE_H 3.0f
#define IN_WIDTH  (IN_COLS * IN_PITCH_X - 1.0f)
#define IN_HEIGHT (IN_ROWS * IN_PITCH_Y - 1.0f)

#define MAX_FLOWS 32

#define FX_SPLIT_DELAY       0.42f
#define FX_SPLIT_FLIGHT      0.42f
#define FX_SPLIT_END         1.00f
#define FX_INPUT_ZONE_START  0.30f
#define FX_HIDDEN_START      0.95f
#define FX_OUTPUT_START      1.75f
#define FX_RESULT_START      2.55f
#define FX_DIGIT_START       2.90f
#define FX_END               3.60f

static const SDL_Color C_BG       = {12, 17, 22, 255};
static const SDL_Color C_PANEL    = {19, 27, 35, 255};
static const SDL_Color C_PANEL_HI = {27, 38, 48, 255};
static const SDL_Color C_TRACK    = {23, 32, 41, 255};
static const SDL_Color C_LINE     = {38, 52, 64, 255};
static const SDL_Color C_TEXT     = {230, 237, 242, 255};
static const SDL_Color C_MUTED    = {124, 139, 153, 255};
static const SDL_Color C_MINT     = {111, 231, 210, 255};
static const SDL_Color C_AMBER    = {255, 200, 87, 255};
static const SDL_Color C_ERR      = {255, 130, 130, 255};

typedef struct {
    float v[SRC_PX * SRC_PX];
    bool has_ink;
    bool tex_dirty;
} Canvas;

typedef struct {
    int from_layer;
    int from_idx;
    int to_idx;
    float strength;
    float birth;
} Flow;

typedef struct {
    float hidden[HIDDEN_N];
    float probs[OUTPUT_N];
    float input[GRID * GRID];
    float raw28[GRID * GRID];
    int pred;
    float hidden_max;
    bool has_pred;
    bool stale;
    bool animating;
    Uint64 anim_start;
    Flow flows[MAX_FLOWS];
    int nflow;
    float input_src[GRID * GRID];
} Inference;

typedef struct {
    SDL_FRect canvas;
    SDL_FRect clear_btn;
    SDL_FRect predict_btn;
    SDL_FRect input_grid;
} Layout;

typedef struct {
    Canvas canvas;
    Inference inf;
    Network net;
    Matrix x;
    TextRenderer *text;
    bool model_ok;

    float brush;
    bool dragging;
    bool has_last;
    float last_cx, last_cy;
    float mouse_x, mouse_y;

    const char *hint;
    SDL_Color hint_col;

    SDL_Texture *canvas_tex;
    Uint32 *canvas_px;
} App;

typedef enum {
    ZONE_CANVAS,
    ZONE_INPUT,
    ZONE_HIDDEN,
    ZONE_OUTPUT,
    ZONE_RESULT
} Zone;

static void set_color(SDL_Renderer *r, SDL_Color c) {
    SDL_SetRenderDrawColor(r, c.r, c.g, c.b, c.a);
}

static SDL_Color mix_color(SDL_Color a, SDL_Color b, float t) {
    if (t < 0.0f) t = 0.0f;
    if (t > 1.0f) t = 1.0f;
    SDL_Color out = {
        (Uint8)lroundf(a.r + (b.r - a.r) * t),
        (Uint8)lroundf(a.g + (b.g - a.g) * t),
        (Uint8)lroundf(a.b + (b.b - a.b) * t),
        (Uint8)lroundf(a.a + (b.a - a.a) * t)
    };
    return out;
}

static SDL_Color fade_color(SDL_Color c, float amount) {
    return mix_color(C_BG, c, amount);
}

static void fill_rect(SDL_Renderer *r, float x, float y, float w, float h, SDL_Color c) {
    set_color(r, c);
    SDL_FRect rect = {x, y, w, h};
    SDL_RenderFillRect(r, &rect);
}

static void frame_rect(SDL_Renderer *r, float x, float y, float w, float h, SDL_Color c) {
    set_color(r, c);
    SDL_FRect rect = {x, y, w, h};
    SDL_RenderRect(r, &rect);
}

static void fill_px(SDL_Renderer *r, float cx, float cy, float size, SDL_Color c) {
    int s = (int)lroundf(size);
    if (s < 1) s = 1;
    float x = roundf(cx - (float)s * 0.5f);
    float y = roundf(cy - (float)s * 0.5f);
    fill_rect(r, x, y, (float)s, (float)s, c);
}

static void ring_circle(SDL_Renderer *r, float cx, float cy, float rad, SDL_Color c) {
    set_color(r, c);
    const int segs = 40;
    float px = cx + rad;
    float py = cy;
    const float tau = 6.2831853f;
    for (int i = 1; i <= segs; i++) {
        float a = (float)i / (float)segs * tau;
        float x = cx + cosf(a) * rad;
        float y = cy + sinf(a) * rad;
        SDL_RenderLine(r, px, py, x, y);
        px = x;
        py = y;
    }
}

static bool in_rect(SDL_FRect r, float x, float y) {
    return x >= r.x && x < r.x + r.w && y >= r.y && y < r.y + r.h;
}

static Layout make_layout(void) {
    Layout lo = {0};
    lo.canvas = (SDL_FRect){48.0f, 148.0f, 336.0f, 336.0f};
    lo.clear_btn = (SDL_FRect){48.0f, 504.0f, 150.0f, 52.0f};
    lo.predict_btn = (SDL_FRect){212.0f, 504.0f, 172.0f, 52.0f};
    lo.input_grid = (SDL_FRect){IN_X0, IN_Y0, IN_WIDTH, IN_HEIGHT};
    return lo;
}

static float hidden_row_y(int idx) {
    return HIDDEN_Y0 + (float)idx * HIDDEN_PITCH;
}

static float out_row_y(int i) {
    return OUT_Y0 + (float)i * OUT_DY;
}

static bool canvas_pos(const Layout *lo, float mx, float my, float *cx, float *cy) {
    SDL_FRect c = lo->canvas;
    if (mx < c.x || mx >= c.x + c.w || my < c.y || my >= c.y + c.h) return false;
    *cx = (mx - c.x) * (float)SRC_PX / c.w;
    *cy = (my - c.y) * (float)SRC_PX / c.h;
    return true;
}

static void canvas_stamp(App *app, float cx, float cy, float radius) {
    int x0 = (int)floorf(cx - radius - 1.0f);
    int x1 = (int)ceilf(cx + radius + 1.0f);
    int y0 = (int)floorf(cy - radius - 1.0f);
    int y1 = (int)ceilf(cy + radius + 1.0f);
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    if (x1 > SRC_PX - 1) x1 = SRC_PX - 1;
    if (y1 > SRC_PX - 1) y1 = SRC_PX - 1;

    bool touched = false;
    for (int y = y0; y <= y1; y++) {
        for (int x = x0; x <= x1; x++) {
            float dx = (x + 0.5f) - cx;
            float dy = (y + 0.5f) - cy;
            float d = sqrtf(dx * dx + dy * dy);
            float edge = radius - d;
            if (edge <= 0.0f) continue;
            float a = edge >= 1.5f ? 1.0f : edge / 1.5f;
            float *slot = &app->canvas.v[y * SRC_PX + x];
            if (a > *slot) {
                *slot = a;
                touched = true;
            }
        }
    }
    if (touched) {
        app->canvas.has_ink = true;
        app->canvas.tex_dirty = true;
    }
}

static void canvas_line(App *app, float x0, float y0, float x1, float y1) {
    float dx = x1 - x0;
    float dy = y1 - y0;
    float dist = sqrtf(dx * dx + dy * dy);
    float step = fmaxf(1.5f, app->brush * 0.2f);
    int n = (int)(dist / step);
    if (n < 1) n = 1;
    for (int i = 0; i <= n; i++) {
        float t = (float)i / (float)n;
        canvas_stamp(app, x0 + dx * t, y0 + dy * t, app->brush);
    }
}

static void canvas_upload(App *app) {
    Uint32 *px = app->canvas_px;
    for (int i = 0; i < SRC_PX * SRC_PX; i++) {
        float v = app->canvas.v[i];
        if (v < 0.0f) v = 0.0f;
        if (v > 1.0f) v = 1.0f;
        Uint8 rr = (Uint8)lroundf(9.0f + (205.0f - 9.0f) * v);
        Uint8 gg = (Uint8)lroundf(13.0f + (244.0f - 13.0f) * v);
        Uint8 bb = (Uint8)lroundf(18.0f + (236.0f - 18.0f) * v);
        px[i] = (0xFFu << 24) | ((Uint32)rr << 16) | ((Uint32)gg << 8) | bb;
    }
    SDL_UpdateTexture(app->canvas_tex, NULL, px, SRC_PX * (int)sizeof(Uint32));
    app->canvas.tex_dirty = false;
}

static void app_clear(App *app) {
    memset(app->canvas.v, 0, sizeof(app->canvas.v));
    app->canvas.has_ink = false;
    app->canvas.tex_dirty = true;
    memset(&app->inf, 0, sizeof(app->inf));
    app->dragging = false;
    app->has_last = false;
    app->hint = NULL;
}

static float sample_box(const float *v, float x0, float y0, float x1, float y1) {
    int ix0 = (int)floorf(x0);
    int ix1 = (int)ceilf(x1);
    int iy0 = (int)floorf(y0);
    int iy1 = (int)ceilf(y1);
    if (ix0 < 0) ix0 = 0;
    if (iy0 < 0) iy0 = 0;
    if (ix1 > SRC_PX) ix1 = SRC_PX;
    if (iy1 > SRC_PX) iy1 = SRC_PX;

    double sum = 0.0;
    double wsum = 0.0;
    for (int y = iy0; y < iy1; y++) {
        float oy = fminf((float)y + 1.0f, y1) - fmaxf((float)y, y0);
        if (oy <= 0.0f) continue;
        for (int x = ix0; x < ix1; x++) {
            float ox = fminf((float)x + 1.0f, x1) - fmaxf((float)x, x0);
            if (ox <= 0.0f) continue;
            float w = ox * oy;
            sum += (double)v[y * SRC_PX + x] * (double)w;
            wsum += (double)w;
        }
    }
    if (wsum <= 0.0) return 0.0f;
    return (float)(sum / wsum);
}

static bool preprocess_canvas(const Canvas *cv, float *raw28, float *out28) {
    for (int gy = 0; gy < GRID; gy++) {
        for (int gx = 0; gx < GRID; gx++) {
            float sum = 0.0f;
            for (int y = 0; y < 10; y++) {
                for (int x = 0; x < 10; x++) {
                    sum += cv->v[(gy * 10 + y) * SRC_PX + gx * 10 + x];
                }
            }
            raw28[gy * GRID + gx] = sum / 100.0f;
        }
    }

    int minx = SRC_PX, miny = SRC_PX, maxx = -1, maxy = -1;
    for (int y = 0; y < SRC_PX; y++) {
        for (int x = 0; x < SRC_PX; x++) {
            if (cv->v[y * SRC_PX + x] > 0.04f) {
                if (x < minx) minx = x;
                if (x > maxx) maxx = x;
                if (y < miny) miny = y;
                if (y > maxy) maxy = y;
            }
        }
    }
    if (maxx < 0) return false;

    int w = maxx - minx + 1;
    int h = maxy - miny + 1;
    float scale = 20.0f / (float)(w > h ? w : h);
    int dw = (int)lroundf((float)w * scale);
    int dh = (int)lroundf((float)h * scale);
    if (dw < 1) dw = 1;
    if (dh < 1) dh = 1;
    if (dw > 20) dw = 20;
    if (dh > 20) dh = 20;

    float tmp[GRID * GRID];
    memset(tmp, 0, sizeof(tmp));
    int ox = (GRID - dw) / 2;
    int oy = (GRID - dh) / 2;
    for (int dy = 0; dy < dh; dy++) {
        float sy0 = (float)miny + (float)dy * (float)h / (float)dh;
        float sy1 = (float)miny + (float)(dy + 1) * (float)h / (float)dh;
        for (int dx = 0; dx < dw; dx++) {
            float sx0 = (float)minx + (float)dx * (float)w / (float)dw;
            float sx1 = (float)minx + (float)(dx + 1) * (float)w / (float)dw;
            float val = sample_box(cv->v, sx0, sy0, sx1, sy1);
            if (val > 1.0f) val = 1.0f;
            tmp[(oy + dy) * GRID + (ox + dx)] = val;
        }
    }

    float mass = 0.0f;
    float mx = 0.0f;
    float my = 0.0f;
    for (int y = 0; y < GRID; y++) {
        for (int x = 0; x < GRID; x++) {
            float val = tmp[y * GRID + x];
            if (val > 0.01f) {
                mass += val;
                mx += ((float)x + 0.5f) * val;
                my += ((float)y + 0.5f) * val;
            }
        }
    }

    int shift_x = 0;
    int shift_y = 0;
    if (mass > 0.0f) {
        shift_x = (int)lroundf(14.0f - mx / mass);
        shift_y = (int)lroundf(14.0f - my / mass);
    }

    memset(out28, 0, GRID * GRID * sizeof(float));
    for (int y = 0; y < GRID; y++) {
        for (int x = 0; x < GRID; x++) {
            int sx = x - shift_x;
            int sy = y - shift_y;
            if (sx < 0 || sx >= GRID || sy < 0 || sy >= GRID) continue;
            out28[y * GRID + x] = tmp[sy * GRID + sx];
        }
    }
    return true;
}

static void mark_edited(App *app) {
    if (!app->inf.has_pred) return;
    app->inf.stale = true;
    app->inf.animating = false;
    app->hint = "Gambar berubah. Tekan Prediksi lagi.";
    app->hint_col = C_AMBER;
}

static float clampf(float v, float lo, float hi);

static void build_flows(App *app) {
    Inference *inf = &app->inf;
    inf->nflow = 0;
    memset(inf->input_src, 0, sizeof(inf->input_src));

    float best_c[HIDDEN_N];
    int best_i[HIDDEN_N];
    float max_c = 0.0f;
    for (int j = 0; j < HIDDEN_N; j++) {
        best_c[j] = 0.0f;
        best_i[j] = -1;
        if (inf->hidden[j] <= 0.001f) continue;
        float best = 0.0f;
        int bi = -1;
        for (int i = 0; i < GRID * GRID; i++) {
            float inp = inf->input[i];
            if (inp <= 0.001f) continue;
            float w = app->net.w1.data[i * HIDDEN_N + j];
            if (w <= 0.0f) continue;
            float c = inp * w;
            if (c > best) {
                best = c;
                bi = i;
            }
        }
        best_c[j] = best;
        best_i[j] = bi;
        if (best > max_c) max_c = best;
    }

    bool used_h[HIDDEN_N] = {0};
    if (max_c > 0.0f) {
        for (int k = 0; k < 10 && inf->nflow < MAX_FLOWS; k++) {
            int best = -1;
            float best_act = -1.0f;
            for (int j = 0; j < HIDDEN_N; j++) {
                if (used_h[j] || best_i[j] < 0) continue;
                if (best < 0 || inf->hidden[j] > best_act) {
                    best = j;
                    best_act = inf->hidden[j];
                }
            }
            if (best < 0) break;
            used_h[best] = 1;
            float rel = clampf(best_c[best] / max_c, 0.0f, 1.0f);
            float strength = clampf(sqrtf(rel), 0.18f, 1.0f);
            inf->flows[inf->nflow++] = (Flow){
                0, best_i[best], best, strength, FX_HIDDEN_START
            };
            if (strength > inf->input_src[best_i[best]]) {
                inf->input_src[best_i[best]] = strength;
            }
        }
    }

    float max_out = 0.0f;
    for (int j = 0; j < HIDDEN_N; j++) {
        float act = inf->hidden[j];
        if (act <= 0.001f) continue;
        for (int c = 0; c < OUTPUT_N; c++) {
            float w = app->net.w2.data[j * OUTPUT_N + c];
            if (w <= 0.0f) continue;
            float v = act * w;
            if (v > max_out) max_out = v;
        }
    }

    if (max_out > 0.0f) {
        bool used_pair[HIDDEN_N][OUTPUT_N] = {{0}};
        for (int k = 0; k < 8 && inf->nflow < MAX_FLOWS; k++) {
            int bj = -1;
            float bv = 0.0f;
            for (int j = 0; j < HIDDEN_N; j++) {
                if (used_pair[j][inf->pred]) continue;
                float act = inf->hidden[j];
                if (act <= 0.001f) continue;
                float w = app->net.w2.data[j * OUTPUT_N + inf->pred];
                if (w <= 0.0f) continue;
                float v = act * w;
                if (v > bv) {
                    bv = v;
                    bj = j;
                }
            }
            if (bj < 0 || bv <= 0.0f) break;
            used_pair[bj][inf->pred] = true;
            float rel = clampf(bv / max_out, 0.0f, 1.0f);
            float strength = clampf(sqrtf(rel), 0.22f, 1.0f);
            inf->flows[inf->nflow++] = (Flow){
                1, bj, inf->pred, strength, FX_OUTPUT_START
            };
        }

        for (int k = 0; k < 8 && inf->nflow < MAX_FLOWS; k++) {
            int bj = -1;
            int bc = -1;
            float bv = 0.0f;
            for (int j = 0; j < HIDDEN_N; j++) {
                float act = inf->hidden[j];
                if (act <= 0.001f) continue;
                for (int c = 0; c < OUTPUT_N; c++) {
                    if (c == inf->pred || used_pair[j][c]) continue;
                    float w = app->net.w2.data[j * OUTPUT_N + c];
                    if (w <= 0.0f) continue;
                    float v = act * w;
                    if (v > bv) {
                        bv = v;
                        bj = j;
                        bc = c;
                    }
                }
            }
            if (bj < 0 || bv <= max_out * 0.02f) break;
            used_pair[bj][bc] = true;
            float rel = clampf(bv / max_out, 0.0f, 1.0f);
            float strength = clampf(sqrtf(rel), 0.18f, 0.85f);
            inf->flows[inf->nflow++] = (Flow){
                1, bj, bc, strength, FX_OUTPUT_START
            };
        }
    }
}

static void app_predict(App *app) {
    if (!app->model_ok) {
        app->hint = "Model belum siap. Jalankan make run dulu.";
        app->hint_col = C_ERR;
        return;
    }
    if (!app->canvas.has_ink) {
        app->hint = "Gambar digit dulu sebelum prediksi.";
        app->hint_col = C_MUTED;
        return;
    }

    float raw[GRID * GRID];
    float in[GRID * GRID];
    if (!preprocess_canvas(&app->canvas, raw, in)) {
        app->hint = "Gambar digit dulu sebelum prediksi.";
        app->hint_col = C_MUTED;
        return;
    }

    memcpy(app->inf.raw28, raw, sizeof(raw));
    memcpy(app->inf.input, in, sizeof(in));
    memcpy(app->x.data, in, sizeof(in));

    nn_forward(&app->net, &app->x);

    memcpy(app->inf.hidden, app->net.a1.data, sizeof(app->inf.hidden));
    memcpy(app->inf.probs, app->net.a2.data, sizeof(app->inf.probs));

    float hmax = 0.0f;
    for (int i = 0; i < HIDDEN_N; i++) {
        if (app->inf.hidden[i] > hmax) hmax = app->inf.hidden[i];
    }
    if (hmax < 1e-6f) hmax = 1e-6f;
    app->inf.hidden_max = hmax;

    int best = 0;
    for (int c = 1; c < OUTPUT_N; c++) {
        if (app->inf.probs[c] > app->inf.probs[best]) best = c;
    }
    app->inf.pred = best;
    app->inf.has_pred = true;
    app->inf.stale = false;
    app->inf.animating = true;
    app->inf.anim_start = SDL_GetTicks();
    build_flows(app);
    app->hint = NULL;
}

static void app_skip_intro(App *app) {
    if (app->inf.has_pred && !app->inf.stale && app->inf.animating) {
        app->inf.anim_start = SDL_GetTicks() - (Uint64)((FX_END + 0.1f) * 1000.0f);
        app->inf.animating = false;
    }
}

static float clampf(float v, float lo, float hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

static float ease_out(float t) {
    t = clampf(t, 0.0f, 1.0f);
    float u = 1.0f - t;
    return 1.0f - u * u * u;
}

static float ease_out_back(float t) {
    t = clampf(t, 0.0f, 1.0f);
    const float c1 = 1.70158f;
    const float c3 = c1 + 1.0f;
    float u = t - 1.0f;
    return 1.0f + c3 * u * u * u + c1 * u * u;
}

static float ease_in_out(float t) {
    t = clampf(t, 0.0f, 1.0f);
    if (t < 0.5f) return 4.0f * t * t * t;
    float u = -2.0f * t + 2.0f;
    return 1.0f - u * u * u * 0.5f;
}

static float intro_elapsed(App *app, Uint64 now) {
    if (!app->inf.has_pred) return 0.0f;
    float e = (float)(now - app->inf.anim_start) / 1000.0f;
    if (app->inf.animating && e >= FX_END + 0.05f) app->inf.animating = false;
    return e;
}

static float hidden_intro(App *app, float elapsed, int idx) {
    if (!app->inf.has_pred || app->inf.stale) return app->inf.has_pred ? 1.0f : 0.0f;
    float delay = ((float)idx / (float)(HIDDEN_N - 1)) * 0.45f;
    return clampf((elapsed - (FX_HIDDEN_START + delay)) / 0.30f, 0.0f, 1.0f);
}

static float row_intro(App *app, float elapsed, int row) {
    if (!app->inf.has_pred || app->inf.stale) return app->inf.has_pred ? 1.0f : 0.0f;
    float delay = 0.12f + (float)row * 0.018f;
    return clampf((elapsed - (FX_OUTPUT_START + delay)) / 0.30f, 0.0f, 1.0f);
}

static float seg_intro(App *app, float elapsed, int row, int k) {
    if (!app->inf.has_pred || app->inf.stale) return 1.0f;
    float delay = 0.12f + (float)row * 0.018f + (float)k * 0.016f;
    return clampf((elapsed - (FX_OUTPUT_START + delay)) / 0.22f, 0.0f, 1.0f);
}

static float result_intro(App *app, float elapsed) {
    if (!app->inf.has_pred || app->inf.stale) return app->inf.has_pred ? 1.0f : 0.0f;
    return clampf((elapsed - FX_DIGIT_START) / 0.45f, 0.0f, 1.0f);
}

static Zone active_zone(float elapsed) {
    if (elapsed < FX_INPUT_ZONE_START) return ZONE_CANVAS;
    if (elapsed < FX_HIDDEN_START) return ZONE_INPUT;
    if (elapsed < FX_OUTPUT_START) return ZONE_HIDDEN;
    if (elapsed < FX_RESULT_START) return ZONE_OUTPUT;
    return ZONE_RESULT;
}

static float zone_brightness(App *app, float elapsed, Zone z) {
    if (!app->inf.has_pred || app->inf.stale) return 1.0f;
    if (elapsed >= FX_END) return 1.0f;
    return active_zone(elapsed) == z ? 1.0f : 0.55f;
}

static bool zone_active(App *app, float elapsed, Zone z) {
    if (!app->inf.has_pred || app->inf.stale) return false;
    if (elapsed >= FX_END) return false;
    return active_zone(elapsed) == z;
}

static void draw_section_label(SDL_Renderer *r, App *app, const char *s,
                               float x, float y, float dim, bool active) {
    TextRenderer *tr = app->text;
    SDL_Color c = active ? C_MINT : fade_color(C_MUTED, dim);
    text_draw(r, tr, TXT_SECTION, s, x, y, c);
    if (active) {
        float w = text_width(tr, TXT_SECTION, s);
        float h = text_height(tr, TXT_SECTION, s);
        fill_rect(r, x, y + h + 2.0f, w, 2.0f, C_MINT);
    }
}

static void draw_flow_dots(SDL_Renderer *r, float x0, float y0, float x1, float y1, SDL_Color c) {
    float dx = x1 - x0;
    float dy = y1 - y0;
    float dist = sqrtf(dx * dx + dy * dy);
    if (dist < 12.0f) return;
    int n = (int)(dist / 7.0f);
    for (int k = 1; k < n; k++) {
        float t = (float)k / (float)n;
        fill_px(r, x0 + dx * t, y0 + dy * t, 2.0f, c);
    }
}

static void texture_tint(SDL_Renderer *r, SDL_Texture *tex, const SDL_FRect *dst, float bright) {
    Uint8 v = (Uint8)lroundf(255.0f * clampf(bright, 0.0f, 1.0f));
    SDL_SetTextureColorMod(tex, v, v, v);
    SDL_SetTextureAlphaMod(tex, 255);
    SDL_RenderTexture(r, tex, NULL, dst);
    SDL_SetTextureColorMod(tex, 255, 255, 255);
}

static float hidden_bar_w(float b) {
    b = clampf(b, 0.0f, 1.0f);
    return 3.0f + 9.0f * b;
}

static void flow_points(App *app, const Layout *lo, const Flow *f, float tsec,
                        float *x0, float *y0, float *x1, float *y1) {
    (void)lo;
    (void)tsec;
    if (f->from_layer == 0) {
        int row = f->from_idx / IN_COLS;
        *x0 = IN_X0 + IN_WIDTH + 6.0f;
        *y0 = IN_Y0 + (float)row * IN_PITCH_Y + IN_NODE_H * 0.5f;
        *x1 = HIDDEN_X;
        *y1 = hidden_row_y(f->to_idx) + HIDDEN_BAR_H * 0.5f;
    } else {
        float b = clampf(sqrtf(app->inf.hidden[f->from_idx] / app->inf.hidden_max), 0.0f, 1.0f);
        *x0 = HIDDEN_X + hidden_bar_w(b) + 2.0f;
        *y0 = hidden_row_y(f->from_idx) + HIDDEN_BAR_H * 0.5f;
        *x1 = OUT_X - 14.0f;
        *y1 = out_row_y(f->to_idx) + 8.0f;
    }
}

static SDL_Color input_neuron_color(float v, float dim) {
    v = clampf(v, 0.0f, 1.0f);
    SDL_Color hot = mix_color(C_MINT, C_TEXT, 0.25f);
    SDL_Color base = mix_color(C_BG, C_TRACK, 0.85f);
    SDL_Color c;
    if (v <= 0.008f) c = base;
    else c = mix_color(C_TRACK, hot, powf(v, 0.85f));
    return fade_color(c, dim);
}

static void draw_input_layer(SDL_Renderer *r, App *app, const Layout *lo,
                             bool alive, float elapsed, float tsec, float input_dim) {
    if (!alive) {
        for (int idx = 0; idx < GRID * GRID; idx++) {
            int col = idx % IN_COLS;
            int row = idx / IN_COLS;
            float x = IN_X0 + (float)col * IN_PITCH_X;
            float y = IN_Y0 + (float)row * IN_PITCH_Y;
            SDL_Color c;
            if (!app->inf.has_pred) {
                float tw = 0.55f + 0.25f * sinf(tsec * 1.5f + (float)row * 0.18f);
                c = fade_color(mix_color(C_BG, C_TRACK, 0.85f), tw);
            } else {
                c = input_neuron_color(app->inf.input[idx], input_dim);
            }
            fill_rect(r, x, y, IN_NODE_W, IN_NODE_H, c);
        }
        return;
    }

    if (elapsed < FX_SPLIT_END) {
        SDL_FRect c = lo->canvas;
        float cw = c.w / (float)GRID;
        float ch = c.h / (float)GRID;
        for (int idx = 0; idx < GRID * GRID; idx++) {
            int scol = idx % GRID;
            int srow = idx / GRID;
            int dcol = idx % IN_COLS;
            int drow = idx / IN_COLS;
            float delay = ((float)(scol + srow) / 54.0f) * FX_SPLIT_DELAY;
            float dx = IN_X0 + (float)dcol * IN_PITCH_X;
            float dy = IN_Y0 + (float)drow * IN_PITCH_Y;
            float dcx = dx + IN_NODE_W * 0.5f;
            float dcy = dy + IN_NODE_H * 0.5f;

            if (elapsed < delay) {
                fill_rect(r, dx, dy, IN_NODE_W, IN_NODE_H,
                          fade_color(C_TRACK, 0.35f * input_dim + 0.15f));
                continue;
            }

            float land = delay + FX_SPLIT_FLIGHT;
            if (elapsed < land) {
                float t = clampf((elapsed - delay) / FX_SPLIT_FLIGHT, 0.0f, 1.0f);
                float e = ease_in_out(t);
                float scx = c.x + ((float)scol + 0.5f) * cw;
                float scy = c.y + ((float)srow + 0.5f) * ch;
                float px = scx + (dcx - scx) * e;
                float py = scy + (dcy - scy) * e;
                float v = app->inf.raw28[idx] * (1.0f - e) + app->inf.input[idx] * e;
                float w = 11.0f + (IN_NODE_W - 11.0f) * e;
                float h = 11.0f + (IN_NODE_H - 11.0f) * e;
                fill_rect(r, roundf(px - w * 0.5f), roundf(py - h * 0.5f),
                          roundf(w), roundf(h), input_neuron_color(v, 1.0f));
            } else {
                float pop = ease_out_back(clampf((elapsed - land) / 0.16f, 0.0f, 1.0f));
                if (pop <= 0.02f) continue;
                float v = app->inf.input[idx];
                float k = clampf(pop, 0.25f, 1.22f);
                float w = roundf(IN_NODE_W * k);
                float h = roundf(IN_NODE_H * k);
                fill_rect(r, roundf(dcx - w * 0.5f), roundf(dcy - h * 0.5f),
                          w, h, input_neuron_color(v, input_dim));
            }
        }
        return;
    }

    bool firing_stage = elapsed >= FX_HIDDEN_START && elapsed < FX_OUTPUT_START;
    for (int idx = 0; idx < GRID * GRID; idx++) {
        int col = idx % IN_COLS;
        int row = idx / IN_COLS;
        float x = IN_X0 + (float)col * IN_PITCH_X;
        float y = IN_Y0 + (float)row * IN_PITCH_Y;
        float v = app->inf.input[idx];
        SDL_Color nc = input_neuron_color(v, input_dim);

        if (firing_stage) {
            float src = app->inf.input_src[idx];
            if (src > 0.0f) {
                float phase = (float)(row * 0.35f + col * 0.7f);
                float pulse = 0.65f + 0.35f * sinf(tsec * 8.0f + phase);
                float fire = src * pulse;
                if (fire > 0.05f) {
                    SDL_Color halo = mix_color(C_BG, C_MINT, 0.28f * fire);
                    SDL_Color inner = mix_color(C_BG, C_MINT, 0.55f * fire);
                    fill_rect(r, x - 2.0f, y, IN_NODE_W + 4.0f, IN_NODE_H, halo);
                    fill_rect(r, x - 1.0f, y, IN_NODE_W + 2.0f, IN_NODE_H, inner);
                    nc = mix_color(nc, C_TEXT, 0.75f * fire);
                }
            }
        }
        fill_rect(r, x, y, IN_NODE_W, IN_NODE_H, nc);
    }
}

static void draw_network(SDL_Renderer *r, App *app, const Layout *lo,
                         float elapsed, float tsec) {
    TextRenderer *tr = app->text;
    bool stale = app->inf.stale;
    bool alive = app->inf.has_pred && !stale;
    float input_dim = stale ? 0.42f : zone_brightness(app, elapsed, ZONE_INPUT);
    float hidden_dim = stale ? 0.42f : zone_brightness(app, elapsed, ZONE_HIDDEN);
    bool active_input = zone_active(app, elapsed, ZONE_INPUT);
    bool active_hidden = zone_active(app, elapsed, ZONE_HIDDEN);

    float hcenter = HIDDEN_X + 6.0f;
    float incx = IN_X0 + IN_WIDTH * 0.5f;

    const char *in_label = "Input 784";
    float ilw = text_width(tr, TXT_SUBLABEL, in_label);
    SDL_Color sub_in = active_input ? C_TEXT : fade_color(C_MUTED, input_dim);
    text_draw(r, tr, TXT_SUBLABEL, in_label, incx - ilw * 0.5f, 150.0f, sub_in);

    const char *hidden_label = "Hidden layer - 128 neuron";
    float hw = text_width(tr, TXT_SUBLABEL, hidden_label);
    SDL_Color sub_hid = active_hidden ? C_TEXT : fade_color(C_MUTED, hidden_dim);
    text_draw(r, tr, TXT_SUBLABEL, hidden_label, hcenter - hw * 0.5f, 150.0f, sub_hid);

    const char *in_count = "784 neuron";
    float icw = text_width(tr, TXT_SUBLABEL, in_count);
    text_draw(r, tr, TXT_SUBLABEL, in_count, incx - icw * 0.5f,
              IN_Y0 + IN_HEIGHT + 10.0f, fade_color(C_MUTED, input_dim));

    float flow_dim = stale ? 0.42f : 1.0f;
    for (int i = 0; i < app->inf.nflow; i++) {
        const Flow *f = &app->inf.flows[i];
        if (elapsed < f->birth) continue;
        float x0, y0, x1, y1;
        flow_points(app, lo, f, tsec, &x0, &y0, &x1, &y1);
        SDL_Color base = (f->from_layer == 1 && f->to_idx == app->inf.pred)
                       ? C_AMBER : C_MINT;
        SDL_Color lc = mix_color(C_BG, base, 0.16f * f->strength * flow_dim);
        draw_flow_dots(r, x0, y0, x1, y1, lc);
    }

    draw_input_layer(r, app, lo, alive, elapsed, tsec, input_dim);

    int active = 0;
    if (app->inf.has_pred) {
        for (int i = 0; i < HIDDEN_N; i++) {
            if (app->inf.hidden[i] > 0.001f) active++;
        }
    }

    for (int i = 0; i < HIDDEN_N; i++) {
        float y = hidden_row_y(i);
        float phase = (float)i * 0.37f;

        if (!app->inf.has_pred) {
            float tw = 0.35f + 0.35f * sinf(tsec * 1.8f + phase);
            fill_rect(r, HIDDEN_X, y, 3.0f, HIDDEN_BAR_H,
                      mix_color(C_BG, C_LINE, tw));
            continue;
        }

        float v = app->inf.hidden[i];
        if (v <= 0.001f) {
            fill_rect(r, HIDDEN_X, y, 3.0f, HIDDEN_BAR_H,
                      fade_color(C_LINE, hidden_dim));
            continue;
        }

        float b = clampf(sqrtf(v / app->inf.hidden_max), 0.0f, 1.0f);
        float ht = hidden_intro(app, elapsed, i);
        if (ht <= 0.0f) {
            fill_rect(r, HIDDEN_X, y, 2.0f, HIDDEN_BAR_H,
                      fade_color(C_LINE, hidden_dim));
            continue;
        }

        float pop = ease_out_back(ht);
        float vis = ease_out(ht);
        float w;
        if (alive) {
            float wob = floorf((0.5f + 0.5f * sinf(tsec * 4.0f + phase)) * 1.6f * b);
            float flick = 0.90f + 0.10f * sinf(tsec * 4.6f + phase);
            vis *= flick;
            w = 3.0f + (9.0f * b) * pop + wob;
        } else {
            w = 3.0f + 9.0f * b;
        }
        w = roundf(w);
        if (w < 2.0f) w = 2.0f;

        float bright = clampf(b * vis, 0.0f, 1.0f) * hidden_dim;
        if (bright > 0.04f) {
            fill_rect(r, HIDDEN_X - 1.0f, y, w + 4.0f, HIDDEN_BAR_H,
                      mix_color(C_BG, C_MINT, 0.12f * bright));
        }
        SDL_Color nc = mix_color(C_LINE, C_MINT, bright);
        fill_rect(r, HIDDEN_X, y, w, HIDDEN_BAR_H, nc);
    }

    if (alive) {
        for (int i = 0; i < app->inf.nflow; i++) {
            const Flow *f = &app->inf.flows[i];
            if (elapsed < f->birth) continue;
            float age = elapsed - f->birth;
            float x0, y0, x1, y1;
            flow_points(app, lo, f, tsec, &x0, &y0, &x1, &y1);
            float strength = f->strength;
            float speed = 0.48f + 0.12f * (float)(i % 3);
            float p = fmodf(age * speed + (float)i * 0.193f, 1.0f);
            float head = 2.0f + roundf(strength * 2.0f);
            SDL_Color base = (f->from_layer == 1 && f->to_idx == app->inf.pred)
                           ? C_AMBER : C_MINT;
            for (int t = 0; t < 3; t++) {
                float q = p - (float)t * 0.035f;
                if (q < 0.0f) continue;
                float px = x0 + (x1 - x0) * q;
                float py = y0 + (y1 - y0) * q;
                float sz = head - (float)t;
                if (sz < 1.0f) sz = 1.0f;
                float amp = (0.92f - 0.26f * (float)t) * strength;
                SDL_Color pc = mix_color(C_BG, base, clampf(amp, 0.0f, 1.0f));
                fill_px(r, px, py, sz, pc);
            }
        }
    }

    char buf[48];
    snprintf(buf, sizeof(buf), "aktif %d / %d", active, HIDDEN_N);
    float bw = text_width(tr, TXT_SUBLABEL, buf);
    text_draw(r, tr, TXT_SUBLABEL, buf, hcenter - bw * 0.5f, 696.0f,
              fade_color(C_MUTED, hidden_dim));
}

static bool path_point(float t, const SDL_FPoint *pts, int npts, float *out_x, float *out_y) {
    float total = 0.0f;
    for (int i = 0; i < npts - 1; i++) {
        float dx = pts[i + 1].x - pts[i].x;
        float dy = pts[i + 1].y - pts[i].y;
        total += sqrtf(dx * dx + dy * dy);
    }
    if (total <= 0.0f) return false;
    float target = clampf(t, 0.0f, 1.0f) * total;
    float acc = 0.0f;
    for (int i = 0; i < npts - 1; i++) {
        float dx = pts[i + 1].x - pts[i].x;
        float dy = pts[i + 1].y - pts[i].y;
        float len = sqrtf(dx * dx + dy * dy);
        if (acc + len >= target || i == npts - 2) {
            float local = len > 0.0f ? (target - acc) / len : 0.0f;
            local = clampf(local, 0.0f, 1.0f);
            *out_x = pts[i].x + dx * local;
            *out_y = pts[i].y + dy * local;
            return true;
        }
        acc += len;
    }
    return false;
}

static void draw_result_pointer(SDL_Renderer *r, App *app, float elapsed) {
    if (!app->inf.has_pred) return;
    bool stale = app->inf.stale;
    if (!stale && elapsed < FX_RESULT_START) return;

    float dim = stale ? 0.42f : 1.0f;
    float wy = out_row_y(app->inf.pred);
    float target_y = 206.0f;
    SDL_FPoint pts[4] = {
        {OUT_X - 10.0f, wy + 9.0f},
        {902.0f, wy + 9.0f},
        {902.0f, target_y},
        {920.0f, target_y}
    };
    int npts = 4;

    float total = 0.0f;
    for (int i = 0; i < npts - 1; i++) {
        float dx = pts[i + 1].x - pts[i].x;
        float dy = pts[i + 1].y - pts[i].y;
        total += sqrtf(dx * dx + dy * dy);
    }
    int dots = (int)(total / 7.0f);
    for (int k = 1; k < dots; k++) {
        float t = (float)k / (float)dots;
        float px, py;
        if (path_point(t, pts, npts, &px, &py)) {
            fill_px(r, px, py, 2.0f, mix_color(C_BG, C_AMBER, 0.24f * dim));
        }
    }

    float progress = 1.0f;
    if (!stale) {
        progress = ease_in_out((elapsed - FX_RESULT_START) / 0.45f);
    }
    if (!stale && progress < 1.0f) {
        float px, py;
        if (path_point(progress, pts, npts, &px, &py)) {
            fill_px(r, px, py, 4.0f, mix_color(C_BG, C_AMBER, 0.95f));
            float tx, ty;
            if (path_point(progress - 0.04f, pts, npts, &tx, &ty)) {
                fill_px(r, tx, ty, 3.0f, mix_color(C_BG, C_AMBER, 0.60f));
            }
        }
    }

    if (stale || progress >= 1.0f) {
        SDL_Color ah = fade_color(C_AMBER, 0.92f * dim);
        fill_rect(r, 914.0f, target_y - 6.0f, 3.0f, 12.0f, ah);
        fill_rect(r, 917.0f, target_y - 3.0f, 2.0f, 6.0f, ah);
        fill_rect(r, 919.0f, target_y - 1.0f, 3.0f, 2.0f, ah);
    }

    float br = 1.0f;
    if (!stale) br = clampf((elapsed - FX_RESULT_START) / 0.18f, 0.0f, 1.0f);
    SDL_Color bc = fade_color(C_AMBER, 0.95f * dim * br);
    float x0 = OUT_X - 10.0f;
    float x1 = 1238.0f;
    float y0 = wy - 4.0f;
    float y1 = wy + 22.0f;
    float len = 10.0f;
    fill_rect(r, x0, y0, len, 2.0f, bc);
    fill_rect(r, x0, y0, 2.0f, len, bc);
    fill_rect(r, x1 - len, y0, len, 2.0f, bc);
    fill_rect(r, x1 - 2.0f, y0, 2.0f, len, bc);
    fill_rect(r, x0, y1 - 2.0f, len, 2.0f, bc);
    fill_rect(r, x0, y1 - len, 2.0f, len, bc);
    fill_rect(r, x1 - len, y1 - 2.0f, len, 2.0f, bc);
    fill_rect(r, x1 - 2.0f, y1 - len, 2.0f, len, bc);
}

static void draw_output(SDL_Renderer *r, App *app, float elapsed, float tsec) {
    TextRenderer *tr = app->text;
    bool stale = app->inf.stale;
    bool alive = app->inf.has_pred && !stale;
    float out_dim = stale ? 0.42f : zone_brightness(app, elapsed, ZONE_OUTPUT);
    float res_dim = stale ? 0.42f : zone_brightness(app, elapsed, ZONE_RESULT);
    bool active_output = zone_active(app, elapsed, ZONE_OUTPUT);
    bool active_result = zone_active(app, elapsed, ZONE_RESULT);
    bool has = app->inf.has_pred;

    text_draw(r, tr, TXT_SUBLABEL, "Hasil", OUT_X, 150.0f,
              active_result ? C_TEXT : fade_color(C_MUTED, res_dim));

    if (has && (stale || elapsed >= FX_DIGIT_START)) {
        char digit[2] = {(char)('0' + app->inf.pred), '\0'};
        SDL_Color big = fade_color(C_AMBER, stale ? 0.42f : res_dim);
        float rt = result_intro(app, elapsed);
        float hop = 0.0f;
        if (alive) {
            if (rt < 1.0f) {
                hop = -fabsf(sinf(rt * 6.2831853f)) * (1.0f - rt) * 16.0f;
            } else {
                hop = sinf(tsec * 2.4f);
            }
            hop = roundf(hop);
        }
        text_draw(r, tr, TXT_DIGIT, digit, OUT_X, 152.0f + hop, big);

        if (stale || elapsed >= FX_DIGIT_START + 0.12f) {
            char conf[32];
            snprintf(conf, sizeof(conf), "%.1f%%",
                     (double)(app->inf.probs[app->inf.pred] * 100.0f));
            text_draw(r, tr, TXT_CONF, conf, OUT_X + 74.0f, 184.0f,
                      fade_color(C_AMBER, stale ? 0.42f : res_dim));
        }
    } else if (has) {
        text_draw(r, tr, TXT_DIGIT, "-", OUT_X, 152.0f, fade_color(C_LINE, res_dim));
        text_draw(r, tr, TXT_SMALL, "Memproses", OUT_X + 74.0f, 198.0f,
                  fade_color(C_MUTED, res_dim));
    } else {
        text_draw(r, tr, TXT_DIGIT, "-", OUT_X, 152.0f, C_LINE);
        text_draw(r, tr, TXT_SMALL, "Belum ada", OUT_X + 74.0f, 198.0f, C_MUTED);
    }

    text_draw(r, tr, TXT_SUBLABEL, "Output 10", OUT_X, 258.0f,
              active_output ? C_TEXT : fade_color(C_MUTED, out_dim));

    for (int i = 0; i < OUTPUT_N; i++) {
        float y = out_row_y(i);
        char digit[2] = {(char)('0' + i), '\0'};
        bool winner = has && i == app->inf.pred;
        float row_dim = out_dim;
        if (winner && !stale && elapsed >= FX_RESULT_START) {
            row_dim = fmaxf(out_dim, res_dim);
        }

        SDL_Color digit_col = winner ? fade_color(C_AMBER, row_dim)
                                     : fade_color(C_MUTED, out_dim);
        text_draw(r, tr, TXT_MONO, digit, OUT_X, y, digit_col);

        float prob = 0.0f;
        int lit = 0;
        if (has) {
            prob = clampf(app->inf.probs[i], 0.0f, 1.0f);
            lit = (int)lroundf(prob * (float)OUT_SEGS);
            if (lit < 0) lit = 0;
            if (lit > OUT_SEGS) lit = OUT_SEGS;
        }

        float rvis = has ? ease_out(row_intro(app, elapsed, i)) : 0.0f;
        char pct[32] = "--";
        if (has && (stale || rvis > 0.02f)) {
            snprintf(pct, sizeof(pct), "%.1f%%", (double)(prob * 100.0f));
        }
        float pct_dim = out_dim;
        if (winner && !stale && elapsed >= FX_RESULT_START) pct_dim = row_dim;
        SDL_Color pct_col = winner ? C_AMBER : C_MUTED;
        if (has && !stale) pct_col = fade_color(pct_col, pct_dim * rvis);
        else pct_col = fade_color(pct_col, stale ? 0.42f : 1.0f);
        text_right(r, tr, TXT_MONO, pct, 1232.0f, y, pct_col);

        for (int k = 0; k < OUT_SEGS; k++) {
            float sx = OUT_BAR_X + (float)k * (OUT_SEG_W + OUT_SEG_GAP);
            float sy = y + 4.0f;
            fill_rect(r, sx, sy, OUT_SEG_W, OUT_BAR_H, fade_color(C_TRACK, out_dim));

            if (!has || k >= lit) continue;

            float pop = 1.0f;
            if (!stale) {
                pop = ease_out_back(seg_intro(app, elapsed, i, k));
                if (pop <= 0.0f) continue;
            }
            float hh = roundf(OUT_BAR_H * clampf(pop, 0.0f, 1.18f));
            if (hh < 1.0f) hh = 1.0f;
            float yy = sy + roundf((OUT_BAR_H - hh) * 0.5f);
            SDL_Color sc;
            if (winner) {
                float wave = 1.0f;
                if (!stale) wave = 0.80f + 0.20f * sinf(tsec * 5.0f - (float)k * 0.65f);
                sc = fade_color(C_AMBER, row_dim * wave);
            } else {
                sc = fade_color(C_MINT, 0.68f * out_dim);
            }
            fill_rect(r, sx, yy, OUT_SEG_W, hh, sc);
        }
    }

    draw_result_pointer(r, app, elapsed);
}

static void draw_frame(SDL_Renderer *r, App *app, const Layout *lo, Uint64 now) {
    text_begin_frame(app->text);
    set_color(r, C_BG);
    SDL_RenderClear(r);

    float elapsed = intro_elapsed(app, now);
    float tsec = (float)((now % 100000) / 1000.0);
    float bc = zone_brightness(app, elapsed, ZONE_CANVAS);
    float bi = zone_brightness(app, elapsed, ZONE_INPUT);
    float bh = zone_brightness(app, elapsed, ZONE_HIDDEN);
    float bo = zone_brightness(app, elapsed, ZONE_OUTPUT);
    float br = zone_brightness(app, elapsed, ZONE_RESULT);
    bool ac = zone_active(app, elapsed, ZONE_CANVAS);
    bool ai = zone_active(app, elapsed, ZONE_INPUT);
    bool ah = zone_active(app, elapsed, ZONE_HIDDEN);
    bool ao = zone_active(app, elapsed, ZONE_OUTPUT);
    bool ar = zone_active(app, elapsed, ZONE_RESULT);

    text_draw(r, app->text, TXT_TITLE, "MNIST Neural Net", 48.0f, 28.0f, C_TEXT);

    const char *status = app->model_ok ? "model siap" : "model tidak siap";
    float sh = text_height(app->text, TXT_MONO, status);
    float sw = text_width(app->text, TXT_MONO, status);
    float sy = 54.0f - sh * 0.5f;
    text_draw(r, app->text, TXT_MONO, status, (float)WIN_W - 48.0f - sw, sy,
              app->model_ok ? C_MUTED : C_ERR);
    SDL_Color st_dot = app->model_ok
        ? mix_color(C_MINT, C_TEXT, 0.25f + 0.25f * sinf(tsec * 2.2f))
        : C_ERR;
    fill_px(r, (float)WIN_W - 48.0f - sw - 16.0f, 54.0f, 8.0f, st_dot);
    fill_rect(r, 48.0f, 88.0f, (float)WIN_W - 96.0f, 1.0f, C_LINE);

    draw_section_label(r, app, "Gambar digit", 48.0f, 112.0f, bc, ac);
    float net_dim = fmaxf(bi, bh);
    draw_section_label(r, app, "Aktivasi jaringan", 440.0f, 112.0f, net_dim, ai || ah);
    float pred_dim = fmaxf(bo, br);
    draw_section_label(r, app, "Prediksi", 928.0f, 112.0f, pred_dim, ao || ar);

    SDL_FRect cr = lo->canvas;
    float canvas_tint = 0.30f + 0.70f * bc;
    fill_rect(r, cr.x - 2.0f, cr.y - 2.0f, cr.w + 4.0f, cr.h + 4.0f,
              fade_color(C_LINE, bc));
    if (app->canvas.tex_dirty) canvas_upload(app);
    texture_tint(r, app->canvas_tex, &cr, canvas_tint);

    float cx, cy;
    if (!app->dragging && canvas_pos(lo, app->mouse_x, app->mouse_y, &cx, &cy)) {
        float ring_r = app->brush * cr.w / (float)SRC_PX;
        SDL_Color ring = fade_color(C_MINT, bc);
        ring.a = 150;
        ring_circle(r, app->mouse_x, app->mouse_y, ring_r, ring);
    }

    draw_network(r, app, lo, elapsed, tsec);
    draw_output(r, app, elapsed, tsec);

    bool hover_clear = in_rect(lo->clear_btn, app->mouse_x, app->mouse_y);
    fill_rect(r, lo->clear_btn.x, lo->clear_btn.y, lo->clear_btn.w, lo->clear_btn.h,
              hover_clear ? C_PANEL_HI : C_PANEL);
    frame_rect(r, lo->clear_btn.x, lo->clear_btn.y, lo->clear_btn.w, lo->clear_btn.h, C_LINE);
    text_center(r, app->text, TXT_BODY, "Hapus", lo->clear_btn, C_TEXT);

    bool hover_pred = in_rect(lo->predict_btn, app->mouse_x, app->mouse_y);
    SDL_Color pbg = C_PANEL_HI;
    SDL_Color pfg = C_MUTED;
    if (app->model_ok) {
        pbg = hover_pred ? mix_color(C_AMBER, C_TEXT, 0.14f) : C_AMBER;
        pfg = C_BG;
    }
    fill_rect(r, lo->predict_btn.x, lo->predict_btn.y, lo->predict_btn.w, lo->predict_btn.h, pbg);
    text_center(r, app->text, TXT_BODY, "Prediksi", lo->predict_btn, pfg);

    char brush_buf[32];
    snprintf(brush_buf, sizeof(brush_buf), "Kuas %.0f px", (double)app->brush);
    text_draw(r, app->text, TXT_MONO, brush_buf, 48.0f, 578.0f, C_MUTED);

    if (app->hint) {
        text_wrap(r, app->text, TXT_SMALL, app->hint, 48.0f, 612.0f, 336.0f, app->hint_col);
    }

    fill_rect(r, 48.0f, 728.0f, (float)WIN_W - 96.0f, 1.0f, C_LINE);
    text_draw(r, app->text, TXT_SMALL, "Scroll atau [ ] untuk ubah kuas",
              48.0f, 746.0f, C_MUTED);
    text_right(r, app->text, TXT_SMALL, "Enter prediksi - C hapus - Esc keluar",
               1232.0f, 746.0f, C_MUTED);

    SDL_RenderPresent(r);
}

static void handle_mouse_down(App *app, const Layout *lo, float mx, float my, Uint8 button) {
    if (button != SDL_BUTTON_LEFT) return;

    if (in_rect(lo->clear_btn, mx, my)) {
        app_clear(app);
        return;
    }
    if (in_rect(lo->predict_btn, mx, my)) {
        if (app->inf.animating && !app->inf.stale) app_skip_intro(app);
        else app_predict(app);
        return;
    }

    float cx, cy;
    if (canvas_pos(lo, mx, my, &cx, &cy)) {
        app->dragging = true;
        app->has_last = true;
        app->last_cx = cx;
        app->last_cy = cy;
        canvas_stamp(app, cx, cy, app->brush);
        mark_edited(app);
        return;
    }

    if (app->inf.animating && !app->inf.stale) app_skip_intro(app);
}

int main(void) {
    App *app = (App *)calloc(1, sizeof(App));
    if (!app) {
        fprintf(stderr, "err: gagal alokasi state GUI\n");
        return 1;
    }
    app->brush = 17.0f;
    app->hint_col = C_MUTED;

    if (!SDL_Init(SDL_INIT_VIDEO)) {
        fprintf(stderr, "SDL_Init: %s\n", SDL_GetError());
        free(app);
        return 1;
    }

    SDL_Window *win = SDL_CreateWindow("MNIST Neural Net", WIN_W, WIN_H,
                                       SDL_WINDOW_RESIZABLE | SDL_WINDOW_HIGH_PIXEL_DENSITY);
    if (!win) {
        fprintf(stderr, "SDL_CreateWindow: %s\n", SDL_GetError());
        SDL_Quit();
        free(app);
        return 1;
    }
    SDL_SetWindowMinimumSize(win, 960, 600);

    SDL_Renderer *ren = SDL_CreateRenderer(win, NULL);
    if (!ren) {
        fprintf(stderr, "SDL_CreateRenderer: %s\n", SDL_GetError());
        SDL_DestroyWindow(win);
        SDL_Quit();
        free(app);
        return 1;
    }
    SDL_SetRenderLogicalPresentation(ren, WIN_W, WIN_H, SDL_LOGICAL_PRESENTATION_LETTERBOX);
    SDL_SetRenderDrawBlendMode(ren, SDL_BLENDMODE_BLEND);
    bool vsync = SDL_SetRenderVSync(ren, 1);

    app->text = text_create(FONT_DIR);
    if (!app->text) {
        fprintf(stderr, "err: gagal memuat font Geist dari %s\n", FONT_DIR);
        SDL_DestroyRenderer(ren);
        SDL_DestroyWindow(win);
        SDL_Quit();
        free(app);
        return 1;
    }

    app->canvas_tex = SDL_CreateTexture(ren, SDL_PIXELFORMAT_ARGB8888,
                                        SDL_TEXTUREACCESS_STREAMING, SRC_PX, SRC_PX);
    app->canvas_px = (Uint32 *)malloc((size_t)SRC_PX * SRC_PX * sizeof(Uint32));
    if (!app->canvas_tex || !app->canvas_px) {
        fprintf(stderr, "err: gagal membuat texture GUI: %s\n", SDL_GetError());
        text_destroy(app->text);
        SDL_DestroyRenderer(ren);
        SDL_DestroyWindow(win);
        SDL_Quit();
        free(app);
        return 1;
    }
    SDL_SetTextureScaleMode(app->canvas_tex, SDL_SCALEMODE_LINEAR);
    app->canvas.tex_dirty = true;

    app->net = nn_create(784, HIDDEN_N, OUTPUT_N, 1);
    app->x = matrix_create(1, 784);
    app->model_ok = nn_load(&app->net, MODEL_PATH) != 0;
    if (!app->model_ok) {
        app->hint = "Model belum siap. Jalankan make run dulu.";
        app->hint_col = C_ERR;
    }

    Layout lo = make_layout();
    bool running = true;
    while (running) {
        SDL_Event ev;
        while (SDL_PollEvent(&ev)) {
            if (ev.type == SDL_EVENT_MOUSE_MOTION ||
                ev.type == SDL_EVENT_MOUSE_BUTTON_DOWN ||
                ev.type == SDL_EVENT_MOUSE_BUTTON_UP ||
                ev.type == SDL_EVENT_MOUSE_WHEEL) {
                SDL_ConvertEventToRenderCoordinates(ren, &ev);
            }

            if (ev.type == SDL_EVENT_QUIT) {
                running = false;
            } else if (ev.type == SDL_EVENT_KEY_DOWN && !ev.key.repeat) {
                switch (ev.key.key) {
                    case SDLK_ESCAPE:
                        running = false;
                        break;
                    case SDLK_RETURN:
                    case SDLK_SPACE:
                    case SDLK_P:
                        if (app->inf.animating && !app->inf.stale) app_skip_intro(app);
                        else app_predict(app);
                        break;
                    case SDLK_C:
                    case SDLK_BACKSPACE:
                        app_clear(app);
                        break;
                    case SDLK_LEFTBRACKET:
                        app->brush = fmaxf(BRUSH_MIN, app->brush - 2.0f);
                        break;
                    case SDLK_RIGHTBRACKET:
                        app->brush = fminf(BRUSH_MAX, app->brush + 2.0f);
                        break;
                    default:
                        break;
                }
            } else if (ev.type == SDL_EVENT_MOUSE_MOTION) {
                app->mouse_x = ev.motion.x;
                app->mouse_y = ev.motion.y;
                if (app->dragging) {
                    float cx, cy;
                    if (canvas_pos(&lo, ev.motion.x, ev.motion.y, &cx, &cy)) {
                        if (app->has_last) {
                            canvas_line(app, app->last_cx, app->last_cy, cx, cy);
                        } else {
                            canvas_stamp(app, cx, cy, app->brush);
                        }
                        app->last_cx = cx;
                        app->last_cy = cy;
                        app->has_last = true;
                        mark_edited(app);
                    } else {
                        app->has_last = false;
                    }
                }
            } else if (ev.type == SDL_EVENT_MOUSE_BUTTON_DOWN) {
                app->mouse_x = ev.button.x;
                app->mouse_y = ev.button.y;
                handle_mouse_down(app, &lo, ev.button.x, ev.button.y, ev.button.button);
            } else if (ev.type == SDL_EVENT_MOUSE_BUTTON_UP) {
                app->mouse_x = ev.button.x;
                app->mouse_y = ev.button.y;
                if (ev.button.button == SDL_BUTTON_LEFT) {
                    app->dragging = false;
                    app->has_last = false;
                }
            } else if (ev.type == SDL_EVENT_MOUSE_WHEEL) {
                app->mouse_x = ev.wheel.mouse_x;
                app->mouse_y = ev.wheel.mouse_y;
                float cx, cy;
                if (canvas_pos(&lo, ev.wheel.mouse_x, ev.wheel.mouse_y, &cx, &cy)) {
                    app->brush = fminf(BRUSH_MAX, fmaxf(BRUSH_MIN, app->brush + ev.wheel.y * 2.0f));
                }
            }
        }

        draw_frame(ren, app, &lo, SDL_GetTicks());
        if (!vsync) SDL_Delay(16);
    }

    SDL_DestroyTexture(app->canvas_tex);
    free(app->canvas_px);
    matrix_free(&app->x);
    nn_free(&app->net);
    text_destroy(app->text);
    SDL_DestroyRenderer(ren);
    SDL_DestroyWindow(win);
    SDL_Quit();
    free(app);
    return 0;
}
