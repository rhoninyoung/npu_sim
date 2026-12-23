"""Busy cycles after vector acceptance, excluding the response handshake."""
COLUMN_CYCLES = {"VRCP": 33, "VRSQRT": 59}


def execution_cycles(name, cols=16, lanes=16):
    # A reduction consumes one column at a time with all rows in parallel.
    steps = cols if name in ("VRSUM", "VRMAX") else (256+lanes-1)//lanes
    return steps * COLUMN_CYCLES.get(name, 1)
