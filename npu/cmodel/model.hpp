#pragma once
#include <array>
#include <cstdint>
#include <ostream>
#include <vector>
namespace mesh16 {
using ROMs = std::array<std::vector<uint64_t>, 16>;
void run(uint8_t *ram, size_t bytes, const ROMs& programs, bool fp16,
         std::ostream *trace = nullptr, std::ostream *effects = nullptr);
}
