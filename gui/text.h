#ifndef GUI_TEXT_H
#define GUI_TEXT_H

#include <SDL3/SDL.h>
#include <stdbool.h>

typedef enum {
    TXT_TITLE,
    TXT_SECTION,
    TXT_SUBLABEL,
    TXT_BODY,
    TXT_SMALL,
    TXT_MONO,
    TXT_DIGIT,
    TXT_CONF,
    TXT_ROLE_COUNT
} TextRole;

typedef struct TextRenderer TextRenderer;

TextRenderer *text_create(const char *font_dir);
void text_destroy(TextRenderer *tr);
void text_begin_frame(TextRenderer *tr);

float text_width(TextRenderer *tr, TextRole role, const char *s);
float text_height(TextRenderer *tr, TextRole role, const char *s);

void text_draw(SDL_Renderer *r, TextRenderer *tr, TextRole role,
               const char *s, float x, float y, SDL_Color c);
void text_center(SDL_Renderer *r, TextRenderer *tr, TextRole role,
                 const char *s, SDL_FRect box, SDL_Color c);
void text_right(SDL_Renderer *r, TextRenderer *tr, TextRole role,
                const char *s, float right_x, float y, SDL_Color c);
float text_wrap(SDL_Renderer *r, TextRenderer *tr, TextRole role,
                const char *s, float x, float y, float max_w, SDL_Color c);

#endif
