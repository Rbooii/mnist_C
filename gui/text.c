#include "text.h"

#include <SDL3_ttf/SDL_ttf.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TEXT_SS 2.0f
#define CACHE_CAP 256

typedef struct {
    TextRole role;
    char *str;
    SDL_Texture *tex;
    float w, h;
    Uint64 last_used;
} CacheEntry;

struct TextRenderer {
    TTF_Font *fonts[TXT_ROLE_COUNT];
    CacheEntry cache[CACHE_CAP];
    int used;
    Uint64 frame;
};

static TTF_Font *open_font(const char *dir, const char *file, float size) {
    char path[1024];
    snprintf(path, sizeof(path), "%s/%s", dir, file);
    TTF_Font *f = TTF_OpenFont(path, size * TEXT_SS);
    if (!f) {
        fprintf(stderr, "err: gagal membuka font %s: %s\n", path, SDL_GetError());
    }
    return f;
}

TextRenderer *text_create(const char *font_dir) {
    if (!TTF_Init()) {
        fprintf(stderr, "TTF_Init: %s\n", SDL_GetError());
        return NULL;
    }

    TextRenderer *tr = (TextRenderer *)calloc(1, sizeof(TextRenderer));
    if (!tr) {
        TTF_Quit();
        return NULL;
    }

    tr->fonts[TXT_TITLE]    = open_font(font_dir, "Geist-SemiBold.ttf", 28.0f);
    tr->fonts[TXT_SECTION]  = open_font(font_dir, "Geist-Medium.ttf", 14.0f);
    tr->fonts[TXT_SUBLABEL] = open_font(font_dir, "GeistMono-Medium.ttf", 13.0f);
    tr->fonts[TXT_BODY]     = open_font(font_dir, "Geist-Medium.ttf", 15.0f);
    tr->fonts[TXT_SMALL]    = open_font(font_dir, "Geist-Regular.ttf", 14.0f);
    tr->fonts[TXT_MONO]     = open_font(font_dir, "GeistMono-Medium.ttf", 14.0f);
    tr->fonts[TXT_DIGIT]    = open_font(font_dir, "Geist-SemiBold.ttf", 88.0f);
    tr->fonts[TXT_CONF]     = open_font(font_dir, "Geist-SemiBold.ttf", 32.0f);

    for (int i = 0; i < TXT_ROLE_COUNT; i++) {
        if (!tr->fonts[i]) {
            text_destroy(tr);
            return NULL;
        }
    }
    return tr;
}

void text_destroy(TextRenderer *tr) {
    if (!tr) return;
    for (int i = 0; i < tr->used; i++) {
        free(tr->cache[i].str);
        if (tr->cache[i].tex) SDL_DestroyTexture(tr->cache[i].tex);
    }
    for (int i = 0; i < TXT_ROLE_COUNT; i++) {
        if (tr->fonts[i]) TTF_CloseFont(tr->fonts[i]);
    }
    TTF_Quit();
    free(tr);
}

void text_begin_frame(TextRenderer *tr) {
    if (tr) tr->frame++;
}

float text_width(TextRenderer *tr, TextRole role, const char *s) {
    if (!tr || !s || !s[0]) return 0.0f;
    int w = 0, h = 0;
    if (!TTF_GetStringSize(tr->fonts[role], s, 0, &w, &h)) return 0.0f;
    return (float)w / TEXT_SS;
}

float text_height(TextRenderer *tr, TextRole role, const char *s) {
    if (!tr || !s || !s[0]) return 0.0f;
    int w = 0, h = 0;
    if (!TTF_GetStringSize(tr->fonts[role], s, 0, &w, &h)) return 0.0f;
    return (float)h / TEXT_SS;
}

static CacheEntry *cache_entry(TextRenderer *tr, SDL_Renderer *r,
                               TextRole role, const char *s) {
    for (int i = 0; i < tr->used; i++) {
        CacheEntry *e = &tr->cache[i];
        if (e->role == role && strcmp(e->str, s) == 0) {
            e->last_used = tr->frame;
            return e;
        }
    }

    int slot = 0;
    if (tr->used < CACHE_CAP) {
        slot = tr->used++;
    } else {
        Uint64 oldest = UINT64_MAX;
        for (int i = 0; i < CACHE_CAP; i++) {
            if (tr->cache[i].last_used < oldest) {
                oldest = tr->cache[i].last_used;
                slot = i;
            }
        }
    }

    SDL_Color white = {255, 255, 255, 255};
    SDL_Surface *surf = TTF_RenderText_Blended(tr->fonts[role], s, 0, white);
    if (!surf) return NULL;
    SDL_Texture *tex = SDL_CreateTextureFromSurface(r, surf);
    float w = (float)surf->w / TEXT_SS;
    float h = (float)surf->h / TEXT_SS;
    SDL_DestroySurface(surf);
    if (!tex) return NULL;

    CacheEntry *e = &tr->cache[slot];
    free(e->str);
    if (e->tex) SDL_DestroyTexture(e->tex);
    e->str = strdup(s);
    e->tex = tex;
    e->role = role;
    e->w = w;
    e->h = h;
    e->last_used = tr->frame;
    return e;
}

void text_draw(SDL_Renderer *r, TextRenderer *tr, TextRole role,
               const char *s, float x, float y, SDL_Color c) {
    if (!tr || !s || !s[0]) return;
    CacheEntry *e = cache_entry(tr, r, role, s);
    if (!e) return;
    SDL_SetTextureColorMod(e->tex, c.r, c.g, c.b);
    SDL_SetTextureAlphaMod(e->tex, c.a);
    SDL_FRect dst = {roundf(x), roundf(y), e->w, e->h};
    SDL_RenderTexture(r, e->tex, NULL, &dst);
}

void text_center(SDL_Renderer *r, TextRenderer *tr, TextRole role,
                 const char *s, SDL_FRect box, SDL_Color c) {
    float tw = text_width(tr, role, s);
    float th = text_height(tr, role, s);
    text_draw(r, tr, role, s, box.x + (box.w - tw) * 0.5f,
              box.y + (box.h - th) * 0.5f, c);
}

void text_right(SDL_Renderer *r, TextRenderer *tr, TextRole role,
                const char *s, float right_x, float y, SDL_Color c) {
    float tw = text_width(tr, role, s);
    text_draw(r, tr, role, s, right_x - tw, y, c);
}

float text_wrap(SDL_Renderer *r, TextRenderer *tr, TextRole role,
                const char *s, float x, float y, float max_w, SDL_Color c) {
    if (!tr || !s) return y;
    char line[512];
    int len = 0;
    const char *p = s;
    float line_h = text_height(tr, role, "Ag") + 4.0f;
    while (*p) {
        while (*p == ' ') p++;
        const char *word = p;
        while (*p && *p != ' ') p++;
        int wlen = (int)(p - word);
        if (wlen == 0) break;

        char cand[512];
        if (len > 0) snprintf(cand, sizeof(cand), "%.*s %.*s", len, line, wlen, word);
        else snprintf(cand, sizeof(cand), "%.*s", wlen, word);

        if (len > 0 && text_width(tr, role, cand) > max_w) {
            line[len] = '\0';
            text_draw(r, tr, role, line, x, y, c);
            y += line_h;
            len = 0;
            if (wlen >= (int)sizeof(line)) wlen = (int)sizeof(line) - 1;
            memcpy(line, word, (size_t)wlen);
            len = wlen;
        } else {
            if (len > 0) line[len++] = ' ';
            if (wlen >= (int)sizeof(line) - len) wlen = (int)sizeof(line) - len - 1;
            memcpy(line + len, word, (size_t)wlen);
            len += wlen;
        }
    }
    if (len > 0) {
        line[len] = '\0';
        text_draw(r, tr, role, line, x, y, c);
        y += line_h;
    }
    return y;
}
