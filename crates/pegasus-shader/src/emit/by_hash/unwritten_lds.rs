// The entries of `by_hash::UNWRITTEN_LDS`: data only, read by the code there (which says what
// an entry means); not part of the translator's identity (`crate::sources`): each
// program's cache key takes what applies to it (`crate::emit::rules_for`).
&[
    // CS_TemporalResolve2_Opaque_FrameStatistics: what it writes is the dword thread 0 clears
    // (LDS[0], 0x158; the statistics' flag at 0x1f9c and 0x1fc0 is the same dword) and its
    // cache of 8 x 8 traced samples, cell c = 8 * column + row: the sample's place at
    // LDS[4 + 4c] (0x478) and its light, three dwords, at LDS[260 + 12c] (0x468, 0x470).
    // 1028 bytes. With the trace as large as the output (global illumination quality ultra)
    // the 5 x 5 cells a thread reads around its own (0x7e8-0xb5c) go up to column 9, cell 81:
    // light at LDS[1028..1244], which no lane writes. The program skips a cell whose light is
    // 0 (0x82c-0x854), and that is what such a cell is: no sample. Its place is then not
    // read. (The thread's own cell stays inside the cache by the program's entry in `CODE`.)
    (0x71883e40620a567a, 1028),
]
