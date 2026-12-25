CC      := gcc
CFLAGS  := -O3 -march=native -Wall -Wextra -Iinclude -MMD -MP
LDLIBS  := -lm

SRC     := $(wildcard src/*.c)
OBJ     := $(patsubst src/%.c, build/%.o, $(SRC))
DEP     := $(OBJ:.o=.d)
TARGET  := build/mnist

SDL_CFLAGS := -I/opt/homebrew/include
SDL_LIBS   := -L/opt/homebrew/lib -lSDL3 -Wl,-rpath,/opt/homebrew/lib

PREVIEW_SRC := gui/preview.c src/mnist_loader.c src/matrix.c
PREVIEW_BIN := build/preview


.PHONY: all clean run

preview: $(PREVIEW_BIN)
	./$(PREVIEW_BIN)

$(PREVIEW_BIN): $(PREVIEW_SRC) $(wildcard include/*.h)
	@mkdir -p build
	$(CC) $(CFLAGS) $(SDL_CFLAGS) $(PREVIEW_SRC) -o $@ $(LDLIBS) $(SDL_LIBS)

all: $(TARGET)

$(TARGET): $(OBJ)
	@mkdir -p build
	$(CC) $(OBJ) -o $@ $(LDLIBS)

build/%.o: src/%.c
	@mkdir -p build
	$(CC) $(CFLAGS) -c $< -o $@

run: all
	./$(TARGET)

clean:
	rm -rf build

-include $(DEP)