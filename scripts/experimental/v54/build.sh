#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
g++ -std=c++17 -O3 -fPIC -shared constrained_kernel.cpp -o constrained_kernel.so
g++ -std=c++17 -O3 -fPIC -shared rolling_kernel.cpp -o rolling_kernel.so
g++ -std=c++17 -O3 -fPIC -shared pair_retime_kernel.cpp -o pair_retime_kernel.so
