"""Patch set for sglang-s5: sglang_qsa_sm90_inplace (s3) then sglang_gdn_sm90_bf16_flashinfer.

One PATCH= name because modal_app.serve() keeps leading KEY=VALUE tokens in a dict, so a second PATCH= would replace
the first rather than add to it.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import sglang_gdn_sm90_bf16_flashinfer  # noqa: E402
import sglang_qsa_sm90_inplace  # noqa: E402

if __name__ == "__main__":
    sglang_qsa_sm90_inplace.main()
    sglang_gdn_sm90_bf16_flashinfer.main()
