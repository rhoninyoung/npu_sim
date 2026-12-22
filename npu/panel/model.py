"""D8 descriptor, ROM equivalence checks and independent event-based P-Model."""
from dataclasses import dataclass
import json
from pathlib import Path

from ..isa import decode, expand, require
from ..kernels import standalone
from ..tensor import MAC_PER_TILE, K_TILE as STAGES  # historical descriptor, one clock per K

SPEC = json.loads((Path(__file__).parents[1]/"spec/panel.json").read_bytes())
PEAK = 16*MAC_PER_TILE
BEATS = 512//SPEC["read_bytes_per_slice"]


def prove_mm(task, programs):
    """Establish the exact input tiles, K ordering and sole store of every C.

    task.check proves ownership, WAIT ordering and address legality. Track
    symbolic values separately so a legal but different ROM cannot lower.
    """
    require(task.op == "mm" and task == standalone("mm", [b.shape for b in task.inputs]),
            "only contiguous standalone mm")
    task.check(programs)
    a, b = task.inputs
    seen = set()
    count = 0
    for rom in programs:
        local, pending, vlm, acc = {}, {}, {}, {}
        for pc in expand(rom):
            op, args = decode(rom[pc])
            if op in ("LOOP", "EXIT"):
                continue
            d, u, v = (*args, None, None)[:3]
            if op == "TDMA_LD":
                pending[d] = (u, v)
            elif op == "WAIT":
                if d in pending:
                    loc, source = pending.pop(d)
                    local[loc] = source
            elif op == "LDS":
                require(type(local[u]) is int, "C reload")
                vlm[d] = local[u]
            elif op in ("MMA.Z", "MMA"):
                i, q = divmod(vlm[u]-a.base, a.n)
                k, j = divmod(vlm[v]-b.base, b.n)
                require(0 <= i < a.m and q == k and
                        (q == 0 if op == "MMA.Z" else acc[d] == (i, j, q)), "wrong MMA chain")
                acc[d] = (i, j, q+1)
                count += 1
            elif op == "STS":
                i, j, q = acc[d]
                require(q == a.n, "partial output")
                local[u] = ("C", task.output.at(i, j))
            elif op == "TDMA_ST":
                require(local[u] == ("C", v) and v not in seen, "wrong C destination")
                seen.add(v)
            else:
                raise ValueError(f"not pure GEMM: {op}")
    require(len(seen) == task.output.size and count == len(seen)*a.n, "not exact dense work")
    return count


@dataclass(frozen=True)
class Panel:
    m: int
    n: int
    k: int
    dtype: str
    r: int
    c: int
    wide: bool

    def __post_init__(self):
        require(all(type(v) is int and 0 < v < 65536 for v in (self.m, self.n, self.k)),
                "shape fields")
        require(self.dtype in ("fp16", "bf16") and type(self.wide) is bool, "mode")
        require(all(type(v) is int and 1 <= v <= SPEC["max_panel_side"] for v in (self.r, self.c))
                and self.m % (64*self.r) == self.n % (64*self.c) == 0, "panel divisibility")
        y, x, q = self.shape
        require(y*x <= SPEC["max_groups"] and
                max(y,x)*q+2*y*x <= SPEC["tiles_per_slice"], "Shared capacity")

    @property
    def shape(self):
        return self.m//64, self.n//64, (self.k+15)//16

    def fits_compact(self):
        y, x, k = self.shape
        return (not self.wide and max(self.r,self.c) <= SPEC["compact"]["max_panel_side"]
                and (y*x <= SPEC["compact"]["queue"] or self.r*self.c*8 <= STAGES*k))

    @property
    def word(self):
        values = dict(vars(self), bf16=self.dtype == "bf16", opcode=SPEC["opcode"])
        return sum(int(values[key]) << lo for key, (_,lo) in SPEC["fields"].items())

    @classmethod
    def parse(cls, word):
        require(type(word) is int and 0 <= word < 1<<64, "command width")
        fields = {key: word >> lo & ((1 << (hi-lo+1))-1)
                  for key, (hi,lo) in SPEC["fields"].items()}
        require(fields.pop("opcode") == SPEC["opcode"], "command type")
        fields["dtype"] = "bf16" if fields.pop("bf16") else "fp16"
        fields["wide"] = bool(fields["wide"])
        return cls(**fields)

    def panels(self):
        y, x, k = self.shape
        for i in range(0, y, self.r):
            for j in range(0, x, self.c):
                for q in range(k):
                    yield i, j, q

    def offsets(self):
        # Independent of the RTL's growing rectangle: sort by the latest
        # arriving operand on any core, including one synchronous read.
        return sorted((max(8+BEATS*i, 10+BEATS*j), i, j)
                      for i in range(self.r) for j in range(self.c))

    def check_schedule(self, rom_updates):
        y, x, k = self.shape
        require(self.parse(self.word) == self, "encoding")
        progress = [0]*(y*x)
        order = self.offsets()
        for i, j, q in self.panels():
            for _, dy, dx in order:
                group = (i+dy)*x+j+dx
                require(progress[group] == q, "K order")
                progress[group] += 1
        require(progress == [k]*(y*x) and sum(progress)*16 == rom_updates, "work mismatch")

    def predict(self, pause=0, trace=False):
        """Calendar of independent reads, K recurrences and queued returns.

        All timestamps below count enabled edges. Insert global stalls only
        after constructing the event calendar. Each slot names 16 tiles.
        """
        require(pause == 0 or pause >= 2, "stall period")
        y, x, k = self.shape
        order = self.offsets()
        fill = max(ready-rank for rank, (ready, _, _) in enumerate(order))
        period = max(STAGES, len(order), BEATS*self.r, BEATS*self.c)
        reads_a, reads_b, issue, retire, store = {}, {}, {}, {}, {}
        for u, (i,j,q) in enumerate(self.panels()):
            begin = period*u
            for beat in range(BEATS*self.r):
                reads_a[begin+beat] = ((i+beat//BEATS)*k+q)*BEATS+beat%BEATS
            for beat in range(BEATS*self.c):
                reads_b[begin+beat] = (q*x+j)*BEATS+beat
            for rank, (_,dy,dx) in enumerate(order):
                t = begin+fill+rank
                group = (i+dy)*x+j+dx
                issue[t] = (group, int(q == 0))
                retire[t+STAGES] = 65535
                if q == k-1:
                    store[t+STAGES] = group
        writes, delta = {}, {}
        free = 0
        for a, group in store.items():
            if self.wide:
                writes[a+2] = (65535, group*4)
            else:
                start = max(a+1, free)
                free = start+8
                delta[a+1] = delta.get(a+1, 0)+1
                delta[free] = delta.get(free, 0)-1
                for b in range(8):
                    writes[start+b+2] = (0x9999 if b < 4 else 0x6666, group*4+b%4)
        cycles, local = max(writes)+1, max(store)+1
        def elapsed(n):
            return n + ((n-2)//(pause-1) if pause else 0)
        peak = level = 0
        for edge in sorted(delta):
            level += delta[edge]
            peak = max(level, peak)
        require(level == 0 and peak <= SPEC["max_groups"], "result FIFO")
        stats = dict(cycles=elapsed(cycles), local=elapsed(local), issued=len(issue),
                     read_beats=4*(len(reads_a)+len(reads_b)), write_beats=y*x*64,
                     stalls=elapsed(cycles)-cycles, max_queue=peak)
        meta = dict(fill=fill, period=period, bubbles=local-fill-STAGES-len(issue),
                    drain=stats["cycles"]-stats["local"], ideal=self.m*self.n*self.k/PEAK,
                    useful_pct=100*self.m*self.n*self.k/PEAK/stats["cycles"])
        rows = []
        if trace:
            # Count clocks when every stage on every core has a valid tile.
            busy = full = run = longest = 0
            for edge in range(local):
                busy += (edge in issue) - (edge in retire)
                full += busy == STAGES
                run = run+1 if edge in issue else 0
                longest = max(longest,run)
            meta.update(full_pipeline=full, longest_issue=longest)
            t = level = 0
            for wall in range(stats["cycles"]):
                if pause and wall and wall % pause == 0:
                    rows.append((wall,0,-1,-1,-1,0,0,-1,0,-1,level))
                    continue
                rows.append((wall,1,reads_a.get(t,-1),reads_b.get(t,-1),
                             *issue.get(t,(-1,0)),retire.get(t,0),store.get(t,-1),
                             *writes.get(t,(0,-1)),level))
                t += 1
                level += delta.get(t, 0)
            require(t == cycles, "stall accounting")
        return stats, meta, rows
