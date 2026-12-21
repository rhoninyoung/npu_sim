"""C ABI host driver. The AOT executor needs only Python 3.9+ and libnpu."""
import ctypes as C
import os
from pathlib import Path
import sys
from .isa import ABI, ROOT, SPEC, require

BUILD = Path(os.environ.get("NPU_BUILD", ROOT.parent / "build")).resolve()
DEFAULT_LIB = BUILD / ("libnpu.dylib" if sys.platform=="darwin" else "libnpu.so")


class Device:
    def __init__(self, path=DEFAULT_LIB):
        self.lib = lib = C.CDLL(str(path))
        lib.mesh16_abi.restype = C.c_char_p
        require(lib.mesh16_abi().decode() == ABI, "C ABI mismatch")
        lib.mesh16_exp_profile.restype = C.c_char_p
        self.exp_profile = lib.mesh16_exp_profile().decode()
        lib.mesh16_run.restype = C.c_int
        lib.mesh16_run.argtypes = [C.POINTER(C.c_uint8), C.c_size_t, C.POINTER(C.c_uint64),
                                    C.c_size_t, C.POINTER(C.c_uint32), C.c_int, C.c_char_p, C.c_size_t]

    def launch(self, programs, memory, dtype):
        require(dtype in ("fp16","bf16"), "dtype")
        require(isinstance(memory, bytearray) and 0 < len(memory) <= SPEC['shared_spm_bytes']
                and len(memory)%512 == 0, "Shared image")
        require(len(programs) == 16 and all(1 <= len(p) <= 65536 for p in programs), "ROM bounds")
        words = [w for program in programs for w in program]
        require(all(type(x) is int and 0 <= x < 1 << 64 for x in words), "word range")
        data = (C.c_uint8*len(memory)).from_buffer(memory)
        msg = C.create_string_buffer(512)
        result = self.lib.mesh16_run(data, len(memory), (C.c_uint64*len(words))(*words), len(words),
                                     (C.c_uint32*16)(*map(len, programs)), int(dtype=="bf16"), msg, len(msg))
        if result != 0:
            raise ValueError(msg.value.decode())
        return memory
