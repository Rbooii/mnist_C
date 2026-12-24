CC      := gcc
CFLAGS  := -O3 -march=native -Wall -Wextra -Iinclude
LDFLAGS := -lm

SRC     := $(wildcard src/*.c)
OBJ     := $(patsubst src/%.c, build/%.o, $(SRC))
TARGET  := build/mnist

.PHONY: all clean run

all: $(TARGET)

$(TARGET): $(OBJ)
	@mkdir -p build
	$(CC) $(OBJ) -o $@ $(LDFLAGS)

build/%.o: src/%.c
	@mkdir -p build
	$(CC) $(CFLAGS) -c $< -o $@

run: all
	./$(TARGET)

clean:
	rm -rf build