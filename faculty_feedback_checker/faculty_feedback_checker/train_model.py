"""Evaluate and persist the application sentiment model from stored feedback.

Run from this folder with: python train_model.py
"""
import json
from datetime import datetime

from app import app
from ml_pipeline import load_model, train_and_evaluate


def main():
	with app.app_context():
		db = app.get_db()
		rows = db.execute("""SELECT comment, sentiment_label FROM feedback
							WHERE comment IS NOT NULL
							  AND sentiment_label IN ('negative','neutral','positive')
							  AND status='approved' ORDER BY id""").fetchall()
		report = train_and_evaluate(rows)
		db.execute("INSERT INTO model_runs(application_model, training_count, metrics_json, created_at, created_by) VALUES(?,?,?,?,?)",
				   (report["application_model"], report["unique_examples"], json.dumps(report),
					datetime.now().isoformat(timespec="seconds"), "training-script"))
		db.execute("""INSERT INTO settings(key,value) VALUES('model_name',?)
				   ON CONFLICT(key) DO UPDATE SET value=excluded.value""",
				   (report["application_model"],))
		db.commit()
		app.extensions["sentiment_model"] = load_model()
		print(f"Saved {report['application_model']} using {report['unique_examples']} unique labeled comments.")
		print(f"Holdout agreement: {report['models']['logistic_regression']['accuracy']:.4f}")
		print("Detailed metrics: model/evaluation.json")


if __name__ == "__main__":
	try:
		main()
	except ValueError as error:
		raise SystemExit(str(error)) from error
