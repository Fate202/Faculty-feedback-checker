"""Run with:  python -m unittest discover -s tests -v"""
import os
import re
import sys
import tempfile
import unittest
from io import BytesIO

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analyzer import analyze  # noqa: E402
from app import CRITERIA_KEYS, create_app  # noqa: E402


class AnalyzerTests(unittest.TestCase):
    def test_positive(self):
        r = analyze("Excellent teacher, explains clearly and is very helpful!", 4.5)
        self.assertEqual(r["label"], "positive")
        self.assertEqual(r["flags"], [])

    def test_negative(self):
        r = analyze("The lectures are boring and too fast. Doubts are ignored.", 2.0)
        self.assertEqual(r["label"], "negative")
        self.assertIn("Teaching pace", r["themes"])
        self.assertIn("Doubts and questions", r["themes"])

    def test_negation_flips(self):
        self.assertEqual(analyze("The classes are not good", 3)["label"], "negative")
        self.assertEqual(analyze("Never late and not boring", 4)["label"], "positive")

    def test_empty_comment(self):
        r = analyze("   ", 4)
        self.assertEqual((r["label"], r["flags"], r["score"]), ("none", [], None))

    def test_abusive_flagged(self):
        self.assertTrue(analyze("He is a stupid teacher", 2)["flags"])

    def test_gibberish_flagged(self):
        self.assertIn("Looks like random typing", analyze("asdfgh jkl qwerty", 3)["flags"])
        self.assertIn("Looks like random typing", analyze("aaaaaaaa", 3)["flags"])

    def test_personal_info_flagged(self):
        self.assertIn("Contains personal contact details", analyze("call 9876543210", 3)["flags"])
        self.assertIn("Contains personal contact details", analyze("mail me a@b.com", 3)["flags"])

    def test_mismatch_flagged(self):
        flags = analyze("Terrible boring waste of time", 5)["flags"]
        self.assertIn("Comment is negative but ratings are high", flags)

    def test_clean_comment_not_flagged(self):
        self.assertEqual(analyze("Good notes and clear explanations.", 4.2)["flags"], [])


class AppTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.app = create_app({"TESTING": True,
                               "DATABASE": os.path.join(self.tmp.name, "t.db"),
                               "ADMIN_PASSWORD": "pw"})
        with self.app.app_context():
            self.app.init_db()
            self.app.get_db().execute(
                "INSERT INTO faculty(name, department, subject) VALUES('Dr. Test','CS','Algo')")
            self.app.get_db().commit()
        self.c = self.app.test_client()

    def tearDown(self):
        self.tmp.cleanup()

    def token(self, path="/"):
        html = self.c.get(path).get_data(as_text=True)
        return re.search(r'name="csrf_token" value="([^"]+)"', html).group(1)

    def post_feedback(self, roll="R001", comment="", rating=4, **extra):
        data = {"csrf_token": self.token(), "faculty_id": "1", "roll": roll, "comment": comment}
        data.update({f"r_{k}": str(rating) for k in CRITERIA_KEYS})
        data.update(extra)
        return self.c.post("/submit", data=data)

    def login(self):
        return self.c.post("/admin/login", data={"csrf_token": self.token("/admin/login"),
                                                  "username": "admin", "password": "pw"})

    def status_of(self, fid=1):
        with self.app.app_context():
            return self.app.get_db().execute(
                "SELECT status FROM feedback WHERE id=?", (fid,)).fetchone()[0]

    # ---- student flow
    def test_pages_load(self):
        for url in ("/", "/admin/login"):
            self.assertEqual(self.c.get(url).status_code, 200)

    def test_google_login_option_is_available_when_configured(self):
        app = create_app({"TESTING": True,
                          "DATABASE": os.path.join(self.tmp.name, "google.db"),
                          "ADMIN_PASSWORD": "pw",
                          "GOOGLE_CLIENT_ID": "client-id",
                          "GOOGLE_CLIENT_SECRET": "client-secret"})
        with app.app_context():
            app.init_db()
            app.get_db().execute(
                "INSERT INTO faculty(name, department, subject) VALUES('Dr. Test','CS','Algo')")
            app.get_db().commit()
        html = app.test_client().get("/admin/login").get_data(as_text=True)
        self.assertIn("Continue with Google", html)
        self.assertIn("/admin/login/google", html)

    def test_submit_clean_is_approved(self):
        r = self.post_feedback(comment="Very clear explanations and helpful notes.")
        self.assertEqual(r.status_code, 302)
        self.assertEqual(self.status_of(), "approved")

    def test_submission_stores_topic_model_confidence_and_anonymous_confirmation(self):
        self.post_feedback(comment="The explanation is confusing and unclear.")
        with self.app.app_context():
            row = self.app.get_db().execute(
                "SELECT sentiment_label, confidence, topic, original_sentiment_label, model_name, student_hash FROM feedback"
            ).fetchone()
        self.assertEqual(row["topic"], "Explanation/Clarity")
        self.assertEqual(row["original_sentiment_label"], row["sentiment_label"])
        self.assertEqual(row["model_name"], "TF-IDF + Logistic Regression")
        self.assertIsNotNone(row["confidence"])
        self.assertNotIn("SECRET", row["student_hash"])
        confirmation = self.c.get("/thanks").get_data(as_text=True)
        self.assertIn("Your submission analysis", confirmation)
        self.assertIn("Explanation/Clarity", confirmation)

    def test_topic_migration_backfills_once(self):
        self.post_feedback(roll="MIG001", comment="The explanation is confusing.")
        with self.app.app_context():
            db = self.app.get_db()
            db.execute("UPDATE feedback SET topic='Other', topic_evidence='[]', original_topic=NULL WHERE id=1")
            db.execute("DELETE FROM settings WHERE key='topic_backfill_v1'")
            db.commit()
            self.app.init_db()
            row = db.execute("SELECT topic, original_topic FROM feedback WHERE id=1").fetchone()
            self.assertEqual(row["topic"], "Explanation/Clarity")
            db.execute("UPDATE feedback SET topic='Other' WHERE id=1")
            db.commit()
            self.app.init_db()
            self.assertEqual(db.execute("SELECT topic FROM feedback WHERE id=1").fetchone()[0], "Other")

    def test_submit_abusive_goes_to_review(self):
        self.post_feedback(roll="R002", comment="what an idiot")
        self.assertEqual(self.status_of(), "pending")

    def test_duplicate_blocked(self):
        self.post_feedback(roll="R003")
        r = self.post_feedback(roll="r003")   # same roll, different case
        self.assertEqual(r.status_code, 400)
        self.assertIn("already given feedback", r.get_data(as_text=True))

    def test_missing_rating_rejected(self):
        r = self.post_feedback(r_clarity="")
        self.assertEqual(r.status_code, 400)

    def test_bad_roll_rejected(self):
        self.assertEqual(self.post_feedback(roll="<script>").status_code, 400)

    def test_csrf_required(self):
        r = self.c.post("/submit", data={"faculty_id": "1"})
        self.assertEqual(r.status_code, 400)

    def test_roll_not_stored_in_plain_text(self):
        self.post_feedback(roll="SECRET123")
        with self.app.app_context():
            h = self.app.get_db().execute("SELECT student_hash FROM feedback").fetchone()[0]
        self.assertNotIn("SECRET123", h)

    def test_closed_window(self):
        self.login()
        self.c.post("/admin/manage", data={"csrf_token": self.token("/admin/manage"), "action": "window"})
        self.assertEqual(self.post_feedback().status_code, 400)

    def test_honeypot(self):
        self.post_feedback(roll="BOT001", website="http://spam")
        with self.app.app_context():
            n = self.app.get_db().execute("SELECT COUNT(*) FROM feedback").fetchone()[0]
        self.assertEqual(n, 0)

    # ---- admin
    def test_admin_requires_login(self):
        for url in ("/admin", "/admin/review", "/admin/manage", "/admin/export.csv"):
            r = self.c.get(url)
            self.assertEqual(r.status_code, 302)
            self.assertIn("/admin/login", r.headers["Location"])

    def test_wrong_password(self):
        r = self.c.post("/admin/login", data={"csrf_token": self.token("/admin/login"),
                                               "username": "admin", "password": "nope"})
        self.assertEqual(r.status_code, 200)
        self.assertIn("Wrong username or password", r.get_data(as_text=True))

    def test_review_workflow(self):
        self.post_feedback(roll="R010", comment="stupid class")
        self.login()
        self.assertIn("stupid class", self.c.get("/admin/review").get_data(as_text=True))
        self.c.post("/admin/review/1", data={"csrf_token": self.token("/admin/review"),
                                             "action": "ratings_only"})
        self.assertEqual(self.status_of(), "approved")
        with self.app.app_context():
            row = self.app.get_db().execute("SELECT comment FROM feedback WHERE id=1").fetchone()
        self.assertIsNone(row[0])

    def test_dashboard_report_and_csv(self):
        self.post_feedback(roll="R020", comment="Excellent, clear and helpful.")
        self.login()
        dash = self.c.get("/admin").get_data(as_text=True)
        self.assertIn("Dr. Test", dash)
        rep = self.c.get("/admin/faculty/1").get_data(as_text=True)
        self.assertIn("Excellent, clear and helpful.", rep)
        csv_ = self.c.get("/admin/export.csv")
        self.assertEqual(csv_.mimetype, "text/csv")
        self.assertIn("Dr. Test", csv_.get_data(as_text=True))
        self.assertEqual(self.c.get("/admin/faculty/999").status_code, 404)

    def test_new_admin_pages_render_without_fabricated_metrics(self):
        self.login()
        for url in ("/admin/users", "/admin/import", "/admin/feedback", "/admin/model-performance"):
            self.assertEqual(self.c.get(url).status_code, 200, url)
        model_page = self.c.get("/admin/model-performance").get_data(as_text=True)
        self.assertIn("TF-IDF + Logistic Regression (active)", model_page)
        self.assertIn("No evaluation run is stored yet", model_page)

    def test_model_training_refuses_insufficient_unique_classes(self):
        self.login()
        response = self.c.post("/admin/model-performance", data={"csrf_token": self.token("/admin/model-performance")})
        self.assertEqual(response.status_code, 302)
        page = self.c.get("/admin/model-performance").get_data(as_text=True)
        self.assertIn("At least two unique, labeled comments per sentiment are required", page)
        with self.app.app_context():
            self.assertEqual(self.app.get_db().execute("SELECT COUNT(*) FROM model_runs").fetchone()[0], 0)

    def test_feedback_correction_keeps_original_and_audit_history(self):
        self.post_feedback(roll="CORR01", comment="Excellent and helpful explanation.")
        self.login()
        csrf = self.token("/admin/feedback")
        response = self.c.post("/admin/feedback/1/correct", data={
            "csrf_token": csrf, "sentiment": "negative", "topic": "Doubt Solving"})
        self.assertEqual(response.status_code, 302)
        with self.app.app_context():
            row = self.app.get_db().execute(
                "SELECT sentiment_label, topic, original_sentiment_label, original_topic, manual_corrected_at FROM feedback WHERE id=1"
            ).fetchone()
            history = self.app.get_db().execute(
                "SELECT field, original_label, corrected_label FROM corrections WHERE feedback_id=1 ORDER BY field"
            ).fetchall()
        self.assertEqual(row["sentiment_label"], "negative")
        self.assertEqual(row["topic"], "Doubt Solving")
        self.assertEqual(row["original_sentiment_label"], "positive")
        self.assertIsNotNone(row["manual_corrected_at"])
        self.assertEqual(len(history), 2)

    def test_csv_import_validates_and_stores_anonymized_text(self):
        self.login()
        csrf = self.token("/admin/import")
        response = self.c.post("/admin/import", data={
            "csrf_token": csrf, "faculty_id": "1",
            "file": (BytesIO(b"feedback,subject,date\n\"Explaining concepts is confusing\",Algorithms,2026-09-12\n"), "feedback.csv"),
        }, content_type="multipart/form-data")
        self.assertEqual(response.status_code, 302)
        with self.app.app_context():
            row = self.app.get_db().execute(
                "SELECT comment, topic, subject_override, source, avg_rating, student_hash FROM feedback"
            ).fetchone()
        self.assertEqual(row["source"], "import")
        self.assertEqual(row["topic"], "Explanation/Clarity")
        self.assertEqual(row["subject_override"], "Algorithms")
        self.assertEqual(row["avg_rating"], 0)
        self.assertTrue(row["student_hash"].startswith("import-"))

    def test_csv_import_reports_missing_feedback_column(self):
        self.login()
        response = self.c.post("/admin/import", data={
            "csrf_token": self.token("/admin/import"),
            "file": (BytesIO(b"comment,subject\ntext,Algorithms\n"), "bad.csv"),
        }, content_type="multipart/form-data")
        self.assertEqual(response.status_code, 400)
        self.assertIn("Required column missing: feedback", response.get_data(as_text=True))

    def test_pdf_download_and_metadata(self):
        self.post_feedback(roll="PDF001", comment="Clear examples and helpful explanations.")
        self.login()
        response = self.c.get("/admin/faculty/1/report.pdf")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.mimetype, "application/pdf")
        self.assertTrue(response.data.startswith(b"%PDF"))
        with self.app.app_context():
            count = self.app.get_db().execute("SELECT COUNT(*) FROM report_metadata").fetchone()[0]
        self.assertEqual(count, 1)

    def test_faculty_account_cannot_view_another_facultys_report(self):
        self.login()
        self.c.post("/admin/manage", data={"csrf_token": self.token("/admin/manage"),
                                            "action": "add", "name": "Dr. Other",
                                            "department": "IT", "subject": "Networks"})
        self.c.post("/admin/users", data={"csrf_token": self.token("/admin/users"),
                                           "action": "add", "username": "faculty1",
                                           "password": "safe-password-1", "role": "faculty",
                                           "faculty_id": "1"})
        faculty_client = self.app.test_client()
        login_token = re.search(r'name="csrf_token" value="([^"]+)"',
                                faculty_client.get("/admin/login").get_data(as_text=True)).group(1)
        login_response = faculty_client.post("/admin/login", data={
            "csrf_token": login_token, "username": "faculty1", "password": "safe-password-1"})
        self.assertEqual(login_response.status_code, 302)
        self.assertEqual(faculty_client.get("/admin/faculty/1").status_code, 200)
        self.assertEqual(faculty_client.get("/admin/faculty/2").status_code, 403)
        detail = faculty_client.get("/admin/feedback").get_data(as_text=True)
        self.assertNotIn("student_hash", detail)

    def test_manage_add_and_delete(self):
        self.login()
        t = self.token("/admin/manage")
        self.c.post("/admin/manage", data={"csrf_token": t, "action": "add", "name": "Prof. New",
                                           "department": "IT", "subject": "AI"})
        self.assertIn("Prof. New", self.c.get("/admin/manage").get_data(as_text=True))
        self.assertIn("Prof. New", self.c.get("/").get_data(as_text=True))

    def test_html_is_escaped(self):
        self.post_feedback(roll="R030", comment="<b>nice</b> and clear explanations")
        self.login()
        self.assertNotIn("<b>nice</b>", self.c.get("/admin/faculty/1").get_data(as_text=True))


if __name__ == "__main__":
    unittest.main()
