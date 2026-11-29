"""Run with:  python -m unittest discover -s tests -v"""
import os
import re
import sys
import tempfile
import unittest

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

    def test_submit_clean_is_approved(self):
        r = self.post_feedback(comment="Very clear explanations and helpful notes.")
        self.assertEqual(r.status_code, 302)
        self.assertEqual(self.status_of(), "approved")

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
