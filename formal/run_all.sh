#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
#
# Run every formal task in formal/ and print one line per task: name, result, expected, seconds.
#
#   formal/run_all.sh [task-name-pattern]
#
# Needs oss-cad-suite on PATH (yosys with the yosys-slang plugin, sby, bitwuzla) and the official Coral NPU
# repository checked out at commit 1a274a0 in coralnpu/ at the top of this repository. The RTL under test is read
# from there, unchanged; this script checks that first. Tasks run one after another (two sby processes on the same
# .sby file at once corrupt its status database). Logs: formal/<dir>/logs/<task>.log. Exit status 0 when every task
# gives its expected result; two tasks are expected to FAIL (see README.md).
set -u
cd "$(dirname "$0")"
UP=../coralnpu
RTL="hdl/verilog/rvv/common/multi_fifo.sv hdl/verilog/rvv/common/cdffr.sv hdl/verilog/rvv/common/arb_round_robin.sv
     hdl/verilog/rvv/common/edff.sv"
if [ ! -f "$UP/hdl/verilog/rvv/common/multi_fifo.sv" ]; then
  echo "coralnpu/ not found: clone https://github.com/google-coral/coralnpu at 1a274a0 into coralnpu/"; exit 2
fi
for f in $RTL; do
  git -C "$UP" diff --quiet 1a274a0 -- "$f" || { echo "$f differs from upstream 1a274a0"; exit 2; }
done
echo "RTL under test: coralnpu 1a274a0, unchanged"

pat=${1:-.}
bad=0
run() {   # dir sbyfile task expected
  local d=$1 f=$2 t=$3 want=$4
  [[ "$d/$t" =~ $pat ]] || return 0
  mkdir -p "$d/logs"
  local t0=$SECONDS
  (cd "$d" && sby -f "$f" "$t" > "logs/$t.log" 2>&1)
  local got
  got=$(grep -oE "DONE \((PASS|FAIL|UNKNOWN|ERROR|TIMEOUT)" "$d/logs/$t.log" | tail -1 | sed 's/DONE (//')
  printf "%-16s %-14s %-8s expected %-5s %5d s\n" "$d" "$t" "${got:-NONE}" "$want" $((SECONDS - t0))
  [ "${got:-NONE}" = "$want" ] || bad=1
}

for s in rs8 rs4n1 rs4n2 cmdq lcmdq uopq lsures m1d2 robinfo robvld; do
  run multi_fifo multi_fifo.sby "${s}_prove" PASS
done
for s in rs8 rs4n1 rs4n2 cmdq lcmdq uopq lsures m1d2 robinfo robvld; do
  run multi_fifo multi_fifo.sby "${s}_cover" PASS
done
run multi_fifo multi_fifo.sby uopq_nogap  FAIL
run multi_fifo multi_fifo.sby rs8_noready FAIL
for r in r2 r3 r4; do
  run arb_round_robin arb.sby "${r}_prove" PASS
  run arb_round_robin arb.sby "${r}_cover" PASS
done

[ $bad = 0 ] && echo "FORMAL: all as expected" || echo "FORMAL: SOME TASKS NOT AS EXPECTED"
exit $bad
