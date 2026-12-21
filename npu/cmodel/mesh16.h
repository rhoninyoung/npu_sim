#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* mesh16.v0.2 launch. RAM is UTF-independent tile data, 512-byte blocks, little endian.
   Concatenate 16 ROMs in core order, pass host-endian u64 words, and 16 word counts.
   dtype 0 = FP16, 1 = BF16. RAM remains unchanged if an error is reported. */
int mesh16_run(uint8_t *ram, size_t bytes, const uint64_t *words, size_t word_count,
               const uint32_t counts[16], int dtype, char *error, size_t error_capacity);
const char *mesh16_abi(void);
const char *mesh16_exp_profile(void);
#ifdef __cplusplus
}
#endif
