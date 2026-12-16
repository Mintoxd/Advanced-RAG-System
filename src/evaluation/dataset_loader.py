import json
from pathlib import Path
from copy import deepcopy

from configs.evaluation_config import EVALUATION_CONFIG
from configs.runtime_validation import validate_evaluation_config


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class EvaluationDatasetLoader:

    def __init__(self, dataset_path=None):

        validate_evaluation_config(EVALUATION_CONFIG)

        if dataset_path is None:
            dataset_path = (
                PROJECT_ROOT
                / EVALUATION_CONFIG["dataset_path"]
            )

        self.dataset_path = Path(dataset_path)

        self.dataset = None
        self.questions = []

        self.load_dataset()

    # --------------------------------------------------
    # LOAD DATASET
    # --------------------------------------------------

    def load_dataset(self):

        if not self.dataset_path.exists():
            raise FileNotFoundError(
                f"Evaluation dataset not found: {self.dataset_path}"
            )

        with open(
            self.dataset_path,
            "r",
            encoding="utf-8"
        ) as file:

            self.dataset = json.load(file)

        self.questions = self.dataset.get("questions", [])

        if not isinstance(self.questions, list):
            raise ValueError(
                "Dataset questions must be a list."
            )

        if not self.questions:
            raise ValueError(
                "Evaluation dataset contains no questions."
            )

        minimum_size = EVALUATION_CONFIG["minimum_dataset_size"]
        if len(self.questions) < minimum_size:
            raise ValueError(
                f"Evaluation dataset must contain at least {minimum_size} "
                f"questions; found {len(self.questions)}."
            )

        print(
            f"Loaded {len(self.questions)} evaluation questions."
        )

        return self.questions

    # --------------------------------------------------
    # GET ALL QUESTIONS
    # --------------------------------------------------

    def get_all_questions(self):

        return deepcopy(self.questions)

    # --------------------------------------------------
    # FILTER QUESTIONS
    # --------------------------------------------------

    def get_questions(
        self,
        category=None,
        answerable=None
    ):

        filtered_questions = self.questions

        if category is not None:

            filtered_questions = [
                question
                for question in filtered_questions
                if question["category"] == category
            ]

        if answerable is not None:

            filtered_questions = [
                question
                for question in filtered_questions
                if question["answerable"] == answerable
            ]

        return deepcopy(filtered_questions)

    # --------------------------------------------------
    # GET QUESTION BY ID
    # --------------------------------------------------

    def get_question_by_id(self, question_id):

        for question in self.questions:

            if question["id"] == question_id:
                return deepcopy(question)

        raise KeyError(
            f"Question ID '{question_id}' not found."
        )

    # --------------------------------------------------
    # GET RELEVANT SOURCES
    # --------------------------------------------------

    def get_relevant_sources(self, question_id):

        question = self.get_question_by_id(question_id)

        return question["relevant_sources"]

    # --------------------------------------------------
    # GET DATASET STATISTICS
    # --------------------------------------------------

    def get_statistics(self):

        total = len(self.questions)

        answerable = sum(
            question["answerable"]
            for question in self.questions
        )

        unanswerable = total - answerable

        categories = {}

        for question in self.questions:

            category = question["category"]

            categories[category] = (
                categories.get(category, 0) + 1
            )

        return {
            "total_questions": total,
            "answerable_questions": answerable,
            "unanswerable_questions": unanswerable,
            "categories": categories
        }

    # --------------------------------------------------
    # PREPARE EVALUATION RECORDS
    # --------------------------------------------------

    def to_evaluation_records(self):

        records = []

        for question in self.questions:

            record = {
                "question_id": question["id"],
                "question": question["question"],
                "reference": question["reference"],
                "relevant_sources": question["relevant_sources"],
                "category": question["category"],
                "difficulty": question["difficulty"],
                "answerable": question["answerable"]
            }

            records.append(record)

        return records
