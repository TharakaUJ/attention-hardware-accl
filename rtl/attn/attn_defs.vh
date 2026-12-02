// attn_defs.vh -- memory map of the attention accelerator.
//
// The accelerator memory is an array of 256-bit words; one word holds 16 signed 16-bit
// elements (lane 0 = bits [15:0]).  A matrix row of C columns occupies C/16 consecutive
// words, so a matrix is simply a row-major int16 array that starts on a word boundary.
// To the CPU the whole memory therefore looks like a flat int16 array:
//     byte address of element e (of the whole memory) = 2 * e,   e = 16 * word + lane
//
// Word addresses (must match model/attn_ref.py usage, fw/acc_map.h and scripts/check_map.py):
//     name   word   shape (rows x words/row)   contents
//     W_WQ      0    64 x 4     Wq  [out][in]
//     W_WK    256    64 x 4     Wk  [out][in]
//     W_WV    512    64 x 4     Wv  [out][in]
//     W_X     768    16 x 4     X   [token][feature]            (input)
//     W_Q     832    16 x 4     Q
//     W_K     896    16 x 4     K
//     W_VT    960    64 x 1     V^T [feature][token]
//     W_S    1024    16 x 1     scores S, overwritten in place by probabilities P
//     W_O    1040    16 x 4     O   [token][feature]            (output)
`ifndef ATTN_DEFS_VH
`define ATTN_DEFS_VH

`define ADDR_W   11
`define NWORDS   1104

`define W_WQ     11'd0
`define W_WK     11'd256
`define W_WV     11'd512
`define W_X      11'd768
`define W_Q      11'd832
`define W_K      11'd896
`define W_VT     11'd960
`define W_S      11'd1024
`define W_O      11'd1040

`endif
