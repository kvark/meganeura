        // Quantize one 32-element activation block to Q8_1. The inline GEMV
        // and small-batch kernels and the two standalone quantizers all paste
        // this one fragment, so the scale and rounding rules cannot drift.
        var amax = 0.0;
        for (var i = 0u; i < 32u; i++) {
            amax = max(amax, abs($Q8_1_ELEM_I));
        }
        let d8 = amax / 127.0;
        // An all-zero block has no scale; leave it at zero rather than
        // dividing by it, which would put NaN into every column.
        let inv = select(0.0, 1.0 / d8, amax > 0.0);
$Q8_1_QSUM_DECL
        for (var j = 0u; j < 8u; j++) {
            var word = 0u;
            for (var b = 0u; b < 4u; b++) {
                // With finite input this cannot exceed 127 — every value
                // is at most `amax` and the divisor is `amax / 127` — so the
                // clamp is a guard on the float-to-int conversion for a row
                // carrying an infinity or a NaN, not a rounding case.
                let q = clamp(i32(round($Q8_1_ELEM_JB * inv)), -127, 127);
$Q8_1_QSUM_ADD
                word |= (bitcast<u32>(q) & 0xFFu) << (b * 8u);
            }
            $Q8_1_STORE_WORD
        }
