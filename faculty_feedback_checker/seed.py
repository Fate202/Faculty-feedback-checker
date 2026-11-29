"""
Fill the database with demo faculty and feedback so you can explore the dashboard.

    python seed.py            add demo data (skips if faculty already exist)
    python seed.py --reset    wipe everything first
"""
import json
import random
import sys
from datetime import datetime, timedelta

from analyzer import analyze
from app import CRITERIA_KEYS, app

FACULTY = [
    ("Dr. Meera Iyer",      "Computer Engineering", "Data Structures",        4.5),
    ("Prof. Rahul Deshmukh", "Computer Engineering", "Operating Systems",      3.9),
    ("Dr. Anita Kulkarni",  "Information Technology", "Database Systems",      4.2),
    ("Prof. Sanjay Patil",  "Electronics",           "Digital Electronics",    2.8),
    ("Prof. Farah Sheikh",  "Mechanical",            "Thermodynamics",         3.4),
    ("Dr. Vikram Nair",     "Mathematics",           "Engineering Mathematics", 4.0),
]

POSITIVE = [
    "Explains every concept clearly with good examples. Very helpful in clearing doubts.",
    "Excellent teacher, always punctual and well prepared. The notes are very useful.",
    "Classes are engaging and interactive. I actually enjoyed the practical sessions.",
    "Very approachable and patient, always ready to answer questions after class.",
    "Great knowledge of the subject and connects topics to real world applications.",
    "Assignments are fair and marks are given on time. Best faculty this semester!",
]
NEUTRAL = [
    "Lectures are okay. Notes are shared after the class.",
    "Average pace, some topics were covered well and some not so much.",
    "Syllabus is being covered. Would like a few more examples.",
]
NEGATIVE = [
    "Teaching is too fast and I get confused. Doubts are often ignored.",
    "Lectures are boring and mostly read from slides. Not much interaction.",
    "Often comes late and cancels lectures without informing us.",
    "Marking is unfair and the assignments are not explained properly.",
    "Very rushed syllabus, difficult to understand the concepts. Needs more examples.",
]
FLAGGED = [
    ("Worst teacher ever, complete idiot and useless.", 1),
    ("asdfghjkl qwerty zxcvb", 3),
    ("Call me on 9876543210 if you want the real story", 3),
    ("Terrible boring waste of time, hate every lecture", 5),   # negative comment, high ratings
]


def clamp(n):
    return max(1, min(5, round(n)))


def main():
    rng = random.Random(2026)
    with app.app_context():
        db = app.get_db()
        if "--reset" in sys.argv:
            db.execute("DELETE FROM feedback")
            db.execute("DELETE FROM faculty")
            db.commit()
        if db.execute("SELECT COUNT(*) FROM faculty").fetchone()[0]:
            print("Faculty already exist. Use --reset to start over.")
            return

        cycle = app.current_cycle()
        added = 0
        for name, dept, subject, quality in FACULTY:
            cur = db.execute("INSERT INTO faculty(name, department, subject) VALUES(?,?,?)",
                             (name, dept, subject))
            fid = cur.lastrowid
            n = rng.randint(9, 16)
            for i in range(n):
                ratings = [clamp(rng.gauss(quality, 0.8)) for _ in CRITERIA_KEYS]
                avg = round(sum(ratings) / len(ratings), 2)
                roll = f"TE{rng.randint(1, 4)}-{i + 1:03d}"
                comment = None
                if rng.random() < 0.7:
                    pool = POSITIVE if avg >= 3.8 else (NEGATIVE if avg <= 2.6 else NEUTRAL + POSITIVE[:2] + NEGATIVE[:1])
                    comment = rng.choice(pool)
                result = analyze(comment, avg)
                status = "pending" if result["flags"] else "approved"
                when = (datetime.now() - timedelta(days=rng.randint(0, 20), hours=rng.randint(0, 20)))
                db.execute(
                    """INSERT INTO feedback (faculty_id, cycle, student_hash, r_clarity, r_knowledge,
                       r_punctuality, r_interaction, r_syllabus, r_fairness, avg_rating, comment,
                       sentiment, sentiment_label, themes, flags, status, created_at)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (fid, cycle, app.student_hash(roll + name), *ratings, avg, comment,
                     result["score"], result["label"], json.dumps(result["themes"]),
                     json.dumps(result["flags"]), status, when.isoformat(timespec="seconds")))
                added += 1

        # a few comments the checker should hold back
        first_two = [r["id"] for r in db.execute("SELECT id FROM faculty ORDER BY id LIMIT 4")]
        for k, (text, rating) in enumerate(FLAGGED):
            ratings = [rating] * len(CRITERIA_KEYS)
            avg = float(rating)
            result = analyze(text, avg)
            db.execute(
                """INSERT INTO feedback (faculty_id, cycle, student_hash, r_clarity, r_knowledge,
                   r_punctuality, r_interaction, r_syllabus, r_fairness, avg_rating, comment,
                   sentiment, sentiment_label, themes, flags, status, created_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (first_two[k], cycle, app.student_hash(f"FLAG-{k}"), *ratings, avg, text,
                 result["score"], result["label"], json.dumps(result["themes"]),
                 json.dumps(result["flags"]), "pending", datetime.now().isoformat(timespec="seconds")))
            added += 1

        db.commit()
        print(f"Added {len(FACULTY)} faculty and {added} feedback entries for '{cycle}'.")


if __name__ == "__main__":
    main()
