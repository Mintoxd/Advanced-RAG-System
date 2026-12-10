CHUNKING_CONFIG = {
    "fixed": {
        "chunk_size": 1000,
        "chunk_overlap": 200
    },

    "recursive": {
        "chunk_size": 1000,
        "chunk_overlap": 200,
        "separators": ["\n\n", "\n", ". ", " ", ""]
    },

    "semantic": {
        "breakpoint_threshold_type": "percentile",
        "breakpoint_threshold_amount": 95
    }
}