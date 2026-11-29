#include <inttypes.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include "jitastic.h"

typedef struct state {
    uint64_t a;
    uint64_t b;
} state;

static void print_value(state *self, uint64_t value) {
    (void)self;
    printf("%" PRIu64 "\n", value);
}

static double now(void) {
    struct timespec time;
    timespec_get(&time, TIME_UTC);
    return (double)time.tv_sec + (double)time.tv_nsec / 1e9;
}

static void check(jit_status status, const char *what) {
    if (status != JIT_STATUS_OK) {
        fprintf(stderr, "cannot %s: %s\n", what, jit_last_error());
        exit(EXIT_FAILURE);
    }
}

int main(int argc, char **argv) {
    unsigned long count = 67;

    if (argc == 2) {
        count = strtoul(argv[1], NULL, 10);
    } else if (argc > 2) {
        fprintf(stderr, "usage: fibonacci [count]\n");
        return EXIT_FAILURE;
    }

    jit_guest *guest = jit_guest_new();
    jit_slot a = jit_guest_add_slot(guest, "a", JIT_TYPE_I64, offsetof(state, a));
    jit_slot b = jit_guest_add_slot(guest, "b", JIT_TYPE_I64, offsetof(state, b));

    const jit_type parameters[] = {JIT_TYPE_I64};
    jit_host_function print = jit_guest_add_host(guest, "print_value", (jit_host_fn)print_value,
                                                 parameters, 1, JIT_TYPE_VOID, jit_effects_none());

    double start = now();

    jit_builder *builder = jit_builder_new(guest, NULL);
    jit_set_name(builder, "fibonacci");

    char comment[64];
    snprintf(comment, sizeof comment, "Compute the first %lu Fibonacci numbers", count);
    jit_set_comment(builder, comment);

    jit_value current = jit_get_state(builder, a);
    jit_value next = jit_get_state(builder, b);

    for (unsigned long index = 0; index < count; index++) {
        jit_call(builder, print, &current, 1);

        jit_value sum = jit_iadd(builder, current, next);
        jit_comment(builder, sum, "Next Fibonacci number");
        current = next;
        next = sum;
    }

    jit_set_state(builder, a, current);
    jit_set_state(builder, b, next);
    jit_exit(builder);

    double gir = now() - start;
    start = now();

    jit_compiler *compiler;
    check(jit_compiler_new(guest, NULL, sizeof(state), &compiler), "create the compiler");

    jit_block *block;
    check(jit_compile(compiler, builder, NULL, &block), "compile fibonacci");

    double compile = now() - start;
    start = now();

    state context = {0, 1};
    jit_block_run(block, &context, NULL);

    double run = now() - start;

    printf("timings: gir %.3fms, compile %.3fms, run %.3fms\n", gir * 1e3, compile * 1e3,
           run * 1e3);
    printf("a = %" PRIu64 ", b = %" PRIu64 "\n", context.a, context.b);

    jit_block_free(block);
    jit_compiler_free(compiler);
    jit_builder_free(builder);
    jit_guest_free(guest);

    return EXIT_SUCCESS;
}
