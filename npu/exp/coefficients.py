"""Generate and verify the Q56 constants embedded in the VEXP RTL."""
from decimal import Decimal, localcontext
import math
from pathlib import Path


def source():
    with localcontext() as context:
        context.prec = 90
        ln2 = Decimal(2).ln()
        def q(v):
            return f"58'd{int((v*2**56).to_integral_value())}"
        lines = [f"    localparam logic [57:0] LOG2_E = {q(1/ln2)};"]
        for i in range(9):
            lines.append(f"    localparam logic [57:0] C{i} = {q(ln2**i/math.factorial(i))};")
        lines.extend(["    function automatic logic [57:0] table16(input logic [3:0] i);",
                      "        begin", "            case (i)"])
        for i in range(16):
            lines.append(f"                4'd{i}: table16={q((ln2*i/16).exp())};")
        lines.extend(["            endcase", "        end", "    endfunction"])
        return "\n".join(lines)


def verify():
    if source() not in Path(__file__).with_name("mesh16_exp.sv").read_text():
        raise ValueError("VEXP constants drift")


if __name__=="__main__":
    print(source())
