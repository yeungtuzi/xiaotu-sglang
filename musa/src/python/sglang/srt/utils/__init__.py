# Temporarily do this to avoid changing all imports in the repo
from sglang.srt.utils.common import *
from sglang.srt.utils.common import (
    use_mtt,
    use_mtt_attn,
    use_mtt_epi_qkv,
    use_mtt_f8gemm,
    use_mtt_hgemm,
    use_mtt_indexer,
    use_mtt_moe,
)

from sglang.srt.utils.device import is_gfx1250_supported
