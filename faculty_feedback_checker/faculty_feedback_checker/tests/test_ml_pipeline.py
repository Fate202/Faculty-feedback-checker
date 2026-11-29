"""Focused tests for model preprocessing, prediction, evaluation and topics."""
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ml_pipeline import clean_text, load_model, predict_sentiment, train_and_evaluate
from topic_analysis import detect_topic
from analytics import evidence_suggestions
from reporting import build_pdf_report


class PipelineTests(unittest.TestCase):
    def examples(self):
        return [
            {"comment": f"The lecture is terrible and confusing example {i}", "sentiment_label": "negative"}
            for i in range(6)
        ] + [
            {"comment": f"The class is average and ordinary example {i}", "sentiment_label": "neutral"}
            for i in range(6)
        ] + [
            {"comment": f"The lecture is excellent and helpful example {i}", "sentiment_label": "positive"}
            for i in range(6)
        ]

    def test_preprocessing_normalizes_and_handles_empty_text(self):
        self.assertEqual(clean_text("  VERY clear, thanks! "), "very clear thanks")
        self.assertEqual(clean_text("  "), "")

    def test_training_evaluates_holdout_and_persists_lr_model(self):
        with tempfile.TemporaryDirectory() as model_dir:
            report = train_and_evaluate(self.examples(), model_dir)
            self.assertEqual(report["unique_examples"], 18)
            self.assertEqual(report["models"]["logistic_regression"]["test_size"], 5)
            self.assertIn("multinomial_naive_bayes", report["models"])
            pipeline = load_model(model_dir)
            self.assertEqual(predict_sentiment("excellent helpful lecture", pipeline)["label"], "positive")

    def test_insufficient_data_does_not_create_metrics(self):
        with tempfile.TemporaryDirectory() as model_dir:
            with self.assertRaises(ValueError):
                train_and_evaluate(self.examples()[:4], model_dir)
            self.assertEqual(os.listdir(model_dir), [])

    def test_topic_is_independent_and_evidence_based(self):
        result = detect_topic("The teaching pace is too fast and rushed")
        self.assertEqual(result["topic"], "Teaching Method")
        self.assertTrue(result["evidence"])
        self.assertIn("teaching", result["evidence"])
        self.assertNotIn("teach*", result["evidence"])
        self.assertEqual(detect_topic("The rooms have new curtains")['topic'], "Other")

    def test_suggestions_require_recurring_negative_evidence(self):
        rows = [
            {"sentiment_label": "negative", "comment": "ignored doubts", "topic": "Doubt Solving",
             "topic_evidence": '["doubt", "ignored"]'},
            {"sentiment_label": "negative", "comment": "unanswered doubts", "topic": "Doubt Solving",
             "topic_evidence": '["doubt", "unanswered"]'},
            {"sentiment_label": "positive", "comment": "good support", "topic": "Doubt Solving",
             "topic_evidence": '["doubt"]'},
        ]
        result = evidence_suggestions(rows)
        self.assertEqual(len(result), 1)
        self.assertIn("2 feedback comments", result[0]["observation"])
        self.assertIn("unanswered", result[0]["evidence_terms"])

    def test_pdf_report_is_generated(self):
        report = build_pdf_report({
            "faculty": {"name": "Dr. Example", "subject": "Computing", "department": "CS"},
            "cycle": "2026-27 Odd Semester", "generated_at": "2026-09-27",
            "response_count": 2,
            "sentiment_counts": {"positive": 1, "neutral": 0, "negative": 1},
            "topic_counts": [("Doubt Solving", 2)],
            "topic_sentiment": [("Doubt Solving", {"positive": 0, "neutral": 0, "negative": 2})],
            "suggestions": [], "model_info": "Logistic Regression",
        })
        self.assertTrue(report.startswith(b"%PDF"))


if __name__ == "__main__":
    unittest.main()