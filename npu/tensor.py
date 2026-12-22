"""Timing of the fixed M16 N16 K16 matrix datapath (clock edges, no frequency)."""

STAGES = 16
MMA_II = 1
MAC_PER_TILE = 16 * 16 * STAGES
ACC_SLOTS = 8
