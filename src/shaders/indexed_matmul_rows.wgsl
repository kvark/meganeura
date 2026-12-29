    // Row `ts` of the output multiplies slice `ids[ts]` of B; `eps_bits` holds
    // how many output rows share one row of A.
    let ts = wgid.y;
    let a_base = ts / params.eps_bits * k;
    let b_base = ids[ts] * params.n;
    let c_base = ts * n_v4;
