#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
"${CXX:-g++}" -O3 -std=c++17 -shared -fPIC soft_kernel.cpp -o soft_kernel.so
