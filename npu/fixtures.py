"""Synthetic integer inputs with an exact, independent scalar product oracle."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import random

from .isa import ISA_FILE, sha

SEED = 2026


@lru_cache(maxsize=1)
def square128():
    """Return A, transposed B and C. The bound 128*3*3 fits in exact FP16."""
    rng = random.Random(SEED)

    def operand():
        return tuple(tuple(rng.randrange(-3, 4) for _ in range(128)) for _ in range(128))

    a, bt = operand(), operand()
    c = tuple(tuple(sum(x*y for x, y in zip(row, col)) for col in bt) for row in a)
    return a, bt, c


def manifest():
    matrices = square128()
    return dict(source="synthetic", seed=SEED, shape=[128, 128, 128],
                generator_sha256=sha(Path(__file__)), isa_sha256=sha(ISA_FILE),
                tensors=[hashlib.sha256(json.dumps(t, separators=(",", ":")).encode()).hexdigest()
                         for t in matrices])


if __name__ == "__main__":
    print(json.dumps(manifest(), indent=2))
