#!/usr/bin/env bash

# Resolve data, build, and example paths from the repository root.
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$repo_root" || exit 1

# compiling
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel

# Download the dataset
mkdir -p ./data/gist
if [ ! -f ./data/gist/gist.tar.gz ]; then
    wget -P ./data/gist ftp://ftp.irisa.fr/local/texmex/corpus/gist.tar.gz
fi
tar -xzvf ./data/gist/gist.tar.gz -C ./data

# indexing and querying for symqg
./bin/symqg_indexing ./data/gist/gist_base.fvecs 32 400 ./data/gist/symqg_32.index

./bin/symqg_querying ./data/gist/symqg_32.index ./data/gist/gist_query.fvecs ./data/gist/gist_groundtruth.ivecs

# Cluster with QGKMeans, then build and query an IVF index.
./bin/qgkmeans ./data/gist/gist_base.fvecs 4096 ./data/gist/gist_centroids_4096.fvecs ./data/gist/gist_clusterids_4096.ivecs

./bin/ivf_rabitq_indexing ./data/gist/gist_base.fvecs ./data/gist/gist_centroids_4096.fvecs ./data/gist/gist_clusterids_4096.ivecs 3 ./data/gist/ivf_4096_3.index

./bin/ivf_rabitq_querying ./data/gist/ivf_4096_3.index ./data/gist/gist_query.fvecs ./data/gist/gist_groundtruth.ivecs

# Cluster with RaBitQKMeans, then build and query an HNSW index.
./bin/rabitqkmeans ./data/gist/gist_base.fvecs 16 ./data/gist/gist_centroids_16.fvecs ./data/gist/gist_clusterids_16.ivecs

./bin/hnsw_rabitq_indexing ./data/gist/gist_base.fvecs ./data/gist/gist_centroids_16.fvecs ./data/gist/gist_clusterids_16.ivecs 16 200 5 ./data/gist/hnsw_5.index

./bin/hnsw_rabitq_querying ./data/gist/hnsw_5.index ./data/gist/gist_query.fvecs ./data/gist/gist_groundtruth.ivecs

# Build and query an IVF-SSD index where the build has the ivf_ssd component.
if [ -x ./bin/ivf_ssd_indexing ]; then
    ./bin/ivf_ssd_indexing ./data/gist/gist_base.fvecs 4096 9 ./data/gist/ivf_ssd_4096_9.index

    ./bin/ivf_ssd_querying ./data/gist/ivf_ssd_4096_9.index ./data/gist/gist_query.fvecs ./data/gist/gist_groundtruth.ivecs
else
    echo "Skipping IVF-SSD: the build lacks the ivf_ssd component (Linux with the libaio development files)"
fi
