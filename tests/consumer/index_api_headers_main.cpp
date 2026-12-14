int hnsw_index_header_smoke();
int ivf_index_header_smoke();
int symqg_index_header_smoke();
int index_api_parameters_smoke();

int main() {
    return hnsw_index_header_smoke() + ivf_index_header_smoke() +
           symqg_index_header_smoke() + index_api_parameters_smoke();
}
