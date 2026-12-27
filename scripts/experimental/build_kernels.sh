#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
cxx=${CXX:-g++}
for source in v42/kernel.cpp v43/kernel.cpp v44/kernel.cpp v44/macro.cpp v44_tail/kernel.cpp v44_flow/kernel.cpp v45/joint.cpp v46/local_joint.cpp v46/transaction.cpp v46/adaptive.cpp v47/events.cpp v47/gate_events.cpp v48/cut_kernel.cpp v48/resource_kernel.cpp v48/parking_kernel.cpp v49/offset_kernel.cpp v49/aged_joint.cpp v49/joint_shortcut.cpp; do
    out=${source%.cpp}.so
    case "$source" in v44/macro.cpp) out=v44/libmacro.so;; v49/joint_shortcut.cpp) out=v49/joint_shortcut_kernel.so;; esac
    "$cxx" -O3 -std=c++17 -shared -fPIC "$source" -o "$out"
done
