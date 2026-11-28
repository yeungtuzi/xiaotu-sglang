#!/bin/bash
# J344：打开融合 kstore（contiguous 已修），并关掉 who_reads 噪声
F=/h/launch_pf1.sh
cp -a "$F" "${F}.bak_j344"
sed -i 's/^export XTS_KSTORE_FUSED=0/export XTS_KSTORE_FUSED=1/' "$F"
sed -i 's/^export QFNMX_WHO_READS=1/export QFNMX_WHO_READS=0/' "$F"
grep -n 'KSTORE_FUSED\|WHO_READS\|STEP_TIMING\|PHASE_TIMING\|MOE_TIMING' "$F"
