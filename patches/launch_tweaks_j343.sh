#!/bin/bash
# J343：临时打开 store 索引范围打印（用于确认 out_loc 是否会越界）
F=/h/launch_pf1.sh
cp -a "$F" "${F}.bak_j343"
grep -q QFNMX_WHO_READS "$F" || sed -i 's/^export XTS_KSTORE_FUSED=0/export XTS_KSTORE_FUSED=0\nexport QFNMX_WHO_READS=1/' "$F"
grep -n 'WHO_READS\|KSTORE_FUSED\|STEP_TIMING\|PHASE_TIMING\|MOE_TIMING' "$F"
