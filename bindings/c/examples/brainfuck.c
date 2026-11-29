#include <inttypes.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "jitastic.h"

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

enum { TAPE_SIZE = 65536 };

static const char DEFAULT_PROGRAM[] =
    ">++++++++[<+++++++++>-]<.>++++[<+++++++>-]<+.+++++++..+++.>>++++++[<+++++++>-]<+"
    "+.------------.>++++++[<+++++++++>-]<+.<.+++.------.--------.>>>++++[<++++++++>-"
    "]<+.";

typedef struct context {
    uint32_t pointer;
    uint64_t pc;
} context;

typedef enum command_kind {
    COMMAND_MOVE,
    COMMAND_ADD,
    COMMAND_OUTPUT,
    COMMAND_INPUT,
    COMMAND_LOOP,
} command_kind;

typedef struct brainfuck {
    uint64_t *targets;
    uint64_t end;
    jit_slot pointer;
    jit_slot pc;
    jit_host_function write_byte;
    jit_host_function read_byte;
} brainfuck;

static void write_byte(context *self, uint32_t value) {
    (void)self;
    putchar((int)(uint8_t)value);
}

static uint32_t read_byte(context *self) {
    (void)self;
    int byte = getchar();
    return byte == EOF ? 0 : (uint32_t)byte;
}

static void check(jit_status status, const char *what) {
    if (status != JIT_STATUS_OK) {
        fprintf(stderr, "cannot %s: %s\n", what, jit_last_error());
        exit(EXIT_FAILURE);
    }
}

static double now(void) {
    struct timespec time;
    timespec_get(&time, TIME_UTC);
    return (double)time.tv_sec + (double)time.tv_nsec / 1e9;
}

static char *read_program(int argc, char **argv, size_t *length) {
    const char *source = DEFAULT_PROGRAM;
    size_t source_length = sizeof DEFAULT_PROGRAM - 1;
    char *file = NULL;

    if (argc == 2) {
        FILE *stream = fopen(argv[1], "rb");

        if (stream == NULL) {
            fprintf(stderr, "cannot open %s\n", argv[1]);
            exit(EXIT_FAILURE);
        }

        fseek(stream, 0, SEEK_END);
        long size = ftell(stream);
        fseek(stream, 0, SEEK_SET);

        file = malloc((size_t)size);
        source_length = fread(file, 1, (size_t)size, stream);
        source = file;
        fclose(stream);
    } else if (argc > 2) {
        fprintf(stderr, "usage: brainfuck [source.bf]\n");
        exit(EXIT_FAILURE);
    }

    char *program = malloc(source_length + 1);
    size_t count = 0;

    for (size_t index = 0; index < source_length; index++) {
        if (strchr("><+-.,[]", source[index]) != NULL && source[index] != '\0') {
            program[count++] = source[index];
        }
    }

    free(file);
    *length = count;
    return program;
}

static uint64_t *match_brackets(const char *program, size_t length) {
    uint64_t *targets = calloc(length + 1, sizeof *targets);
    uint64_t *open = malloc((length + 1) * sizeof *open);
    size_t depth = 0;

    for (size_t address = 0; address < length; address++) {
        if (program[address] == '[') {
            open[depth++] = address;
        } else if (program[address] == ']') {
            if (depth == 0) {
                fprintf(stderr, "unmatched ']' at command %zu\n", address);
                exit(EXIT_FAILURE);
            }

            uint64_t start = open[--depth];
            targets[start] = address + 1;
            targets[address] = start + 1;
        }
    }

    if (depth != 0) {
        fprintf(stderr, "unmatched '[' at command %" PRIu64 "\n", open[depth - 1]);
        exit(EXIT_FAILURE);
    }

    free(open);
    return targets;
}

static bool decode(void *user, const jit_code *code, uint64_t at, jit_instruction *instruction) {
    const brainfuck *self = user;
    uint8_t byte;

    if (!jit_code_read(code, at, &byte, 1)) {
        return false;
    }

    switch (byte) {
    case '>':
        *instruction = (jit_instruction){{COMMAND_MOVE, JIT_OPCODE_IADD}};
        break;
    case '<':
        *instruction = (jit_instruction){{COMMAND_MOVE, JIT_OPCODE_ISUB}};
        break;
    case '+':
        *instruction = (jit_instruction){{COMMAND_ADD, JIT_OPCODE_IADD}};
        break;
    case '-':
        *instruction = (jit_instruction){{COMMAND_ADD, JIT_OPCODE_ISUB}};
        break;
    case '.':
        *instruction = (jit_instruction){{COMMAND_OUTPUT}};
        break;
    case ',':
        *instruction = (jit_instruction){{COMMAND_INPUT}};
        break;
    case '[':
        *instruction = (jit_instruction){{COMMAND_LOOP, JIT_CONDITION_EQ, self->targets[at]}};
        break;
    case ']':
        *instruction = (jit_instruction){{COMMAND_LOOP, JIT_CONDITION_NE, self->targets[at]}};
        break;
    default:
        return false;
    }

    return true;
}

static bool next(void *user, uint64_t at, const jit_instruction *instruction, uint64_t *next) {
    (void)user;
    (void)instruction;
    *next = at + 1;
    return true;
}

static bool ends_block(void *user, const jit_instruction *instruction) {
    (void)user;
    return instruction->words[0] == COMMAND_LOOP;
}

static void begin_block(void *user, jit_builder *builder, uint64_t at) {
    const brainfuck *self = user;
    char name[32];

    snprintf(name, sizeof name, "brainfuck_%" PRIu64, at);
    jit_set_name(builder, name);
    jit_assume(builder, self->pc, at);
}

static void exit_at(const brainfuck *self, jit_builder *builder, uint64_t at) {
    jit_set_state(builder, self->pc, jit_iconst(builder, JIT_TYPE_I64, at));
    jit_exit(builder);
}

static void finish_block(void *user, jit_builder *builder, uint64_t next) {
    const brainfuck *self = user;

    if (next >= self->end) {
        exit_at(self, builder, next);
    } else {
        jit_jump(builder, next);
    }
}

static void translate(void *user, jit_builder *builder, const jit_instruction *instruction,
                      uint64_t at) {
    const brainfuck *self = user;
    jit_value pointer = jit_get_state(builder, self->pointer);

    switch ((command_kind)instruction->words[0]) {
    case COMMAND_MOVE: {
        jit_value one = jit_iconst(builder, JIT_TYPE_I32, 1);
        jit_value moved =
            jit_binary(builder, (jit_opcode)instruction->words[1], pointer, one);
        jit_value mask = jit_iconst(builder, JIT_TYPE_I32, TAPE_SIZE - 1);
        jit_set_state(builder, self->pointer, jit_band(builder, moved, mask));
        break;
    }
    case COMMAND_ADD: {
        jit_value cell = jit_load(builder, JIT_TYPE_I32, 1, pointer);
        jit_value one = jit_iconst(builder, JIT_TYPE_I32, 1);
        jit_value sum = jit_binary(builder, (jit_opcode)instruction->words[1], cell, one);
        jit_store(builder, 1, pointer, sum);
        break;
    }
    case COMMAND_OUTPUT: {
        jit_set_state(builder, self->pc, jit_iconst(builder, JIT_TYPE_I64, at));
        jit_value cell = jit_load(builder, JIT_TYPE_I32, 1, pointer);
        jit_call(builder, self->write_byte, &cell, 1);
        break;
    }
    case COMMAND_INPUT: {
        jit_set_state(builder, self->pc, jit_iconst(builder, JIT_TYPE_I64, at));
        jit_value cell = jit_call(builder, self->read_byte, NULL, 0);
        jit_store(builder, 1, pointer, cell);
        break;
    }
    case COMMAND_LOOP: {
        uint64_t target = instruction->words[2];
        uint64_t fallthrough = at + 1;
        jit_value cell = jit_load(builder, JIT_TYPE_I32, 1, pointer);
        jit_value zero = jit_iconst(builder, JIT_TYPE_I32, 0);
        jit_value taken =
            jit_icmp(builder, (jit_condition)instruction->words[1], cell, zero);
        jit_comment(builder, taken, "Whether the loop branch is taken");

        if (target >= self->end) {
            jit_set_state(builder, self->pc,
                                  jit_iconst(builder, JIT_TYPE_I64, target));
            jit_exit_if(builder, taken);
            finish_block(user, builder, fallthrough);
        } else if (fallthrough >= self->end) {
            jit_jump_if(builder, taken, target);
            exit_at(self, builder, fallthrough);
        } else {
            jit_branch(builder, taken, target, fallthrough);
        }

        break;
    }
    }
}

static void write_location(void *user, void *state, uint64_t at) {
    (void)user;
    ((context *)state)->pc = at;
}

int main(int argc, char **argv) {
#ifdef _WIN32
    _setmode(_fileno(stdout), _O_BINARY);
#endif

    size_t length;
    char *program = read_program(argc, argv, &length);

    brainfuck frontend = {
        .targets = match_brackets(program, length),
        .end = length,
    };

    jit_guest *guest = jit_guest_new();
    frontend.pointer = jit_guest_add_slot(guest, "pointer", JIT_TYPE_I32, offsetof(context, pointer));
    frontend.pc = jit_guest_add_slot(guest, "pc", JIT_TYPE_I64, offsetof(context, pc));

    jit_effects effects = jit_effects_none();
    effects.reads = jit_slot_set_all();

    const jit_type write_parameters[] = {JIT_TYPE_I32};
    frontend.write_byte = jit_guest_add_host(guest, "write_byte", (jit_host_fn)write_byte,
                                             write_parameters, 1, JIT_TYPE_VOID, effects);
    frontend.read_byte = jit_guest_add_host(guest, "read_byte", (jit_host_fn)read_byte, NULL, 0,
                                            JIT_TYPE_I32, effects);
    jit_guest_set_memory(guest, JIT_ENDIAN_LITTLE, 16);

    uint8_t *tape = calloc(TAPE_SIZE + 8, 1);
    const jit_data_memory memory = jit_memory_direct(tape, TAPE_SIZE + 8);

    jit_config config = jit_config_default();
    config.access = JIT_MEMORY_ACCESS_DIRECT;
    jit_slot_set_insert(&config.pinned, frontend.pointer);

    const jit_frontend callbacks = {
        .user = &frontend,
        .decode = decode,
        .next = next,
        .ends_block = ends_block,
        .translate = translate,
        .finish_block = finish_block,
        .begin_block = begin_block,
        .write_location = write_location,
    };

    jit_engine *engine;
    check(jit_engine_new(guest, &callbacks, &config, &memory, sizeof(context), &engine),
          "create the JIT");

    const jit_code_source code = {
        .bytes = (const uint8_t *)program,
        .length = length,
    };

    context state = {0};
    double started = now();

    if (length != 0) {
        check(jit_run(engine, &code, 0, &state), "run the program");
    }

    double elapsed = now() - started;
    fflush(stdout);

    fprintf(stderr, "Compiled %zu ops into %zu blocks.\n", length, jit_engine_block_count(engine));
    fprintf(stderr, "Run time: %.6fms\n", elapsed * 1e3);

    jit_engine_free(engine);
    jit_guest_free(guest);
    free(tape);
    free(frontend.targets);
    free(program);

    return EXIT_SUCCESS;
}
