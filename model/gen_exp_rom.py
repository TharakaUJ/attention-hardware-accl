"""
Write the exp ROM used by rtl/attn/smx_exp.v.

    python model/gen_exp_rom.py            -> rtl/attn/exp_rom.hex

512 words of 27 bits, one hex word per line:  {T[u] (16 bit), slope[u] (11 bit)}  where
T[u] = round(2^15 * exp(-u/32)) and slope[u] = T[u] - T[u+1]  (see attn_ref.py).
"""

import argparse
import os

import attn_ref as R


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(here, "..", "rtl", "attn", "exp_rom.hex"))
    args = ap.parse_args()
    words = R.exp_rom_words()
    with open(args.out, "w") as f:
        for w in words:
            f.write(f"{w:07x}\n")          # 27 bits -> 7 hex digits
    print(f"wrote {len(words)} words to {args.out}")


if __name__ == "__main__":
    main()
