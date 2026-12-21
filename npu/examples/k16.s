# One core, 2x16 K steps reusing the same two operand tiles.
TDMA_LD 0, 0, 0
TDMA_LD 1, 1, 1
WAIT 0
LDS 0, 0
WAIT 1
LDS 1, 1
VFIL 2, 0
V2ACC 0, 2
LOOP 2, 1
MMA 0, 0, 1
STS 0, 2
TDMA_ST 0, 2, 2
WAIT 0
EXIT
