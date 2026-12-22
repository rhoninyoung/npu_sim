`timescale 1ns/1ps
module scalar_tb;
    import npu_fp::*;
    logic bf;
    logic [15:0] a,b,narrow_expected,store_expected;
    logic [31:0] c,probe,wide_expected,acc_expected,acc_actual;
    integer fd,n,i;
    initial begin
        fd = $fopen("scalar.txt","r");
        if (!fd) $fatal(1,"missing scalar vectors");
        i = 0;
        while (!$feof(fd)) begin
            n = $fscanf(fd,"%b %h %h %h %h %h %h %h %h\n",
                bf,a,b,c,probe,wide_expected,narrow_expected,acc_expected,store_expected);
            if (n!=9) $fatal(1,"invalid scalar vector %d",i);
            if (widen(bf,a) !== wide_expected)
                $fatal(1,"widen %d bf=%b a=%h expected=%h got=%h",i,bf,a,wide_expected,widen(bf,a));
            if (narrow(bf,probe) !== narrow_expected)
                $fatal(1,"narrow %d bf=%b probe=%h expected=%h got=%h",i,bf,probe,narrow_expected,narrow(bf,probe));
            acc_actual = fma16(bf,a,b,c);
            if (acc_actual !== acc_expected)
                $fatal(1,"reference FMA mismatch at %d",i);
            acc_actual = finish_c(round_c(normalize_c(sum_clz(sum_pc(align_pc(compare_pc({
                denormal_p(clamp_p(normalize_p(product_clz(combine(halves(products(
                    decode_pair({bf,a,b})))))))),c})))))));
            if (acc_actual !== acc_expected)
                $fatal(1,"fma %d bf=%b a=%h b=%h c=%h expected=%h got=%h",i,bf,a,b,c,acc_expected,acc_actual);
            if (narrow(bf,acc_actual) !== store_expected)
                $fatal(1,"store %d bf=%b expected=%h got=%h",i,bf,store_expected,narrow(bf,acc_actual));
            i=i+1;
        end
        $display("PASS scalar=%0d",i);
        $finish;
    end
endmodule
