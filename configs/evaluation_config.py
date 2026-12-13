EVALUATION_CONFIG = {

    # Dataset settings
    "dataset_path": "data/evaluation/rag_evaluation_dataset.json",

    "minimum_dataset_size": 20,

    # RAGAS metrics
    "ragas_metrics": [
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall"
    ],

    # Retrieval metrics
    "retrieval_metrics": [
        "precision@5",
        "recall@5",
        "mrr"
    ],

    # Evaluation settings
    "batch_size": 5,

    "enable_ragas": True,

    "enable_retrieval_evaluation": True,

    "enable_latency_tracking": True,

    "enable_cost_tracking": True,

    # Output settings
    "output_directory": "reports/evaluation",

    "export_csv": True,

    "export_json": True

}