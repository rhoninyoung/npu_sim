import struct
import unittest
from npu.isa import OPS, ROOT, assemble, decode, encode as e, expand, text, fbits
from npu.machine import verify
from npu.runtime import Device


def launch(*active):
    return [list(p)+[e("EXIT")] for p in active] + [[e("EXIT")] for _ in range(16-len(active))]


def publish(v, s, local=16383):
    return [e("VST",v,local),e("TDMA_ST",3,local,s),e("WAIT",3)]


class Contract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = Device()

    def run_valid(self, programs, data, dtype="fp16"):
        verify(programs,len(data)//512)
        return self.device.launch(programs,bytearray(data),dtype)

    def test_conversions_all_bits(self):
        memory = struct.pack("<65536H", *range(65536))
        code = []
        for s in range(256):
            code += [e("TDMA_LD",0,0,s), e("WAIT",0),e("LDS",15,0),e("VROUND",15,15)] + publish(15,s)
        for dtype, inf, nan in [("fp16",0x7c00,0x7e00),("bf16",0x7f80,0x7fc0)]:
            out = self.run_valid(launch(code), memory, dtype)
            self.assertEqual(out,struct.pack("<65536H",*(nan if i&32767 > inf else i for i in range(65536))))

    def test_round_ties(self):
        for dtype, ulp, base, tiny in [("fp16",2**-10,0x3c00,2**-24), ("bf16",2**-7,0x3f80,2**-133)]:
            cases=[(1+ulp/2,base),(1+1.5*ulp,base+2),(-tiny/2,32768),(tiny*1.5,2),
                   (float("inf"),0x7c00 if dtype=="fp16" else 0x7f80)]
            for x,want in cases:
                out=self.run_valid(launch([e("VFIL",0,fbits(x))]+publish(0,0)),bytes(512),dtype)
                self.assertEqual(out,struct.pack("<H",want)*256)

    def test_all_opcodes_and_loop(self):
        data = struct.pack("<256e",*range(256))+bytes(5*512)
        code=[e("TDMA_LD",0,0,0),e("WAIT",0),e("LDS",15,0),e("VTRANS",15,15),
              e("VROW",1,15),e("VCOL",2,15),e("VADD",3,1,2)] + publish(3,1)
        code += [e("VRMAX",4,3,7),e("VRSUM",5,3,3),e("VSUB",6,4,5),e("VZERO_TAIL",6,6,13)]+publish(6,2)
        code += [e("VFIL",0,fbits(2)),e("VMUL",1,0,0),e("VRSQRT",2,1),e("VRCP",3,2),
                 e("VMAX",4,1,3),e("VMIN",4,4,0),e("VSUB",5,4,3),e("VEXP",5,5),e("VROUND",5,5),
                 e("MMA.Z",7,0,5),e("ACC2V",6,7),e("V2ACC",0,6),e("LOOP",4,2),e("MMA",0,5,5),
                 e("VADD",6,6,5),e("STS",0,1),e("TDMA_ST",2,1,3),e("WAIT",2)] + publish(6,4)
        code += [e("LOOP",2,1),e("VMUL",6,6,0)]+publish(6,5)
        prog=launch(code)
        self.assertEqual({decode(w)[0] for w in prog[0]}, set(OPS)-{"MMA.PANEL"})
        self.assertEqual(assemble("\n".join(map(text,prog[0]))), prog[0])
        self.assertEqual(len(list(expand(prog[0]))),len(prog[0])+7)
        out=self.run_valid(prog, data)
        self.assertEqual(out[512:1024],struct.pack("<256e",*[16*j+i for i in range(16) for j in range(16)]))
        self.assertEqual(out[1024:1536],struct.pack("<256e",*[48-2*i if j<13 else 0 for i in range(16) for j in range(16)]))
        self.assertEqual(out[1536:],b"".join(struct.pack("<e",x)*256 for x in [96,36,144]))

    def test_nan_zero(self):
        for op,x,y,result in [("VMAX",0.,-0.,0),("VMIN",0.,-0.,0x8000),
                               ("VMAX",float('nan'),0.,0x7e00),("VMIN",1.,float('nan'),0x7e00)]:
            out=self.run_valid(launch([e("VFIL",1,fbits(x)),e("VFIL",2,fbits(y)),e(op,1,1,2)]+publish(1,0)),bytes(512))
            self.assertEqual(out,struct.pack("<H",result)*256)

    def test_faults_are_atomic(self):
        ld=e("TDMA_LD",0,1,0)
        good=[e("VFIL",0,fbits(9))]+publish(0,0)
        read=[ld,e("WAIT",0)]
        cases=[[ld],[ld,ld],[ld,e("LDS",0,1)],[ld,e("TDMA_LD",1,1,1)],
               [e("TDMA_LD",1,1,2)],[e("TDMA_ST",0,0,0)],[e("WAIT",0)],
               [e("LDS",0,1)],[e("VST",0,0)],[e("STS",0,0)],[e("VADD",0,1,2)],
               [e("ACC2V",0,0)],[e("VFIL",0,0),e("MMA",0,0,0)],[e("EXIT")],
               [e("VFIL",0,0)|1<<40],[0],[4<<56],[e("LOOP",2,1)],
               [e("LOOP",2,2),e("LOOP",2,1),e("VFIL",1,0)],
               [e("LOOP",65535,17)]+[e("VFIL",0,0)]*17,
               good[:-1]+[ld],good[:-1]+[e("TDMA_ST",0,16383,1)]]
        programs=[launch(bad) for bad in cases] + [launch(good,read),launch(read,good),launch(good,good)]
        for p in programs:
            image=bytearray(1024)
            with self.subTest(first=p[0]), self.assertRaises(ValueError):
                verify(p,2)
            with self.assertRaises(ValueError):
                self.device.launch(p,image,"fp16")
            self.assertEqual(image,bytes(1024))

    def test_assembly(self):
        for src in ["EXIT 1","LOOP 2,1\nEXIT","VFIL 0,-1\nEXIT","VRSUM 0,1,0\nEXIT","MMA.Z 8,0,0\nEXIT"]:
            with self.assertRaises(ValueError):
                assemble(src)
        p=assemble((ROOT/"examples/k16.s").read_text())
        out=self.run_valid(launch(p[:-1]),struct.pack("<e",1.)*512+bytes(512))
        self.assertEqual(out[-512:],struct.pack("<e",32.)*256)
