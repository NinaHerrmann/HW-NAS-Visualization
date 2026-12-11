#!/bin/bash

PARALLEL_JOBS=10

export codehome="$HOME/MemoryGenerator"
export codedocs="$HOME/memorygenerator"
export dssmemory="/mnt/dss_lsc_europe/NinaExperiments/MemoryGenerator"
export result_dir="$codedocs/results"
export model_dir="$dssmemory/models/imagenet"
log_path="$codedocs/log"
chunk_dir="$codedocs/joblist"
mkdir -p "$log_path" "$result_dir"

cd "$codehome"

# --- Force single-threaded behaviour in common libraries ---
export OMP_NUM_THREADS=1          # OpenMP (numpy, scipy, onnxruntime OpenMP builds, ...)
export MKL_NUM_THREADS=1          # Intel MKL
export OPENBLAS_NUM_THREADS=1     # OpenBLAS
export BLIS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export TF_NUM_INTRAOP_THREADS=1   # TensorFlow
export TF_NUM_INTEROP_THREADS=1
export MAKEFLAGS="-j1"            # make
export CMAKE_BUILD_PARALLEL_LEVEL=1   # cmake / ESP-IDF builds

# --- One job per core: {%} is the parallel slot number (1..32) ---
parallel -j "$PARALLEL_JOBS" --lb --joblog "$log_path/parallel_chunk_joblog.txt" \
    'taskset -c $(( {%}+33 )) "$codehome"/callespidf.sh {} "$model_dir"' :::: "$chunk_dir"/memorychunkimagenet/chunk.txt
