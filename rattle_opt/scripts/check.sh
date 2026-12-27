#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
bazel test --jobs=2 //base:cccl_base_test //opt:cccl_opt_test //:cccl_bridge
bazel build --jobs=2 //:libcccl_rattle.so
mkdir -p build
for test in test_rattle_ffi bench_rattle_ffi; do
  "${CXX:-g++}" -O3 -std=c++17 -I../libcudacxx/include -Iinclude "harness/$test.cpp" \
    -Lbazel-bin -Wl,-rpath,"$PWD/bazel-bin" -lcccl_rattle -o "build/$test"
done
build/test_rattle_ffi
