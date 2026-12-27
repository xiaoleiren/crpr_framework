#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
g++ -std=c++17 -O3 -fPIC -shared cached_kernel.cpp -o cached_kernel.so
