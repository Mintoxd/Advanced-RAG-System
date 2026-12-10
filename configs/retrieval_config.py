RETRIEVAL_CONFIG = {
    "dense": {
        "top_k": 10
    },

    "bm25": {
        "top_k": 10
    },

    "hybrid": {
        "final_top_k": 5,
        "rrf_constant": 60
    },

    "metadata_filter": {
        "enabled": True
    }
}