RERANKING_CONFIG = {

    "enabled": True,

    "model_name": "cross-encoder/ms-marco-MiniLM-L-6-v2",

    "candidate_top_k": 10,

    "final_top_k": 5,

    "batch_size": 16,

    "max_length": 512,

    "device": None

}