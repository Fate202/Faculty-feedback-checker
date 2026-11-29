"""
Faculty Feedback Checker
------------------------
Students give anonymous feedback on their faculty. Every comment is checked
automatically (sentiment, themes, abusive / junk content). Clean feedback goes
straight into the reports; flagged feedback waits in a review queue for the admin.

Run:  python app.py      then open http://127.0.0.1:5000
"""
import csv
import hashlib
import hmac
import io
import json
import os
import re
import secrets
import sqlite3
from datetime import datetime
from functools import wraps

from flask import (Flask, Response, abort, flash, g, redirect, render_template,
                   request, session, url_for)

from analyzer import SUGGESTIONS, analyze

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# key, label shown to students
CRITERIA = [
    ("clarity", "Explains concepts clearly"),
    ("knowledge", "Knows the subject well"),
    ("punctuality", "Starts and ends class on time"),
    ("interaction", "Welcomes questions and doubts"),
    ("syllabus", "Covers the syllabus on schedule"),
    ("fairness", "Assessment is fair and timely"),
]
CRITERIA_KEYS = [k for k, _ in CRITERIA]
MAX_COMMENT = 600

SCHEMA = """
CREATE TABLE IF NOT EXISTS faculty (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT NOT NULL,
    department  TEXT NOT NULL,
    subject     TEXT NOT NULL,
    active      INTEGER NOT NULL DEFAULT 1
);
CREATE TABLE IF NOT EXISTS feedback (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    faculty_id      INTEGER NOT NULL REFERENCES faculty(id) ON DELETE CASCADE,
    cycle           TEXT NOT NULL,
    student_hash    TEXT NOT NULL,
    r_clarity       INTEGER NOT NULL,
    r_knowledge     INTEGER NOT NULL,
    r_punctuality   INTEGER NOT NULL,
    r_interaction   INTEGER NOT NULL,
    r_syllabus      INTEGER NOT NULL,
    r_fairness      INTEGER NOT NULL,
    avg_rating      REAL NOT NULL,
    comment         TEXT,
    sentiment       REAL,
    sentiment_label TEXT NOT NULL DEFAULT 'none',
    themes          TEXT NOT NULL DEFAULT '[]',
    flags           TEXT NOT NULL DEFAULT '[]',
    status          TEXT NOT NULL DEFAULT 'approved',
    created_at      TEXT NOT NULL,
    UNIQUE (faculty_id, cycle, student_hash)
);
CREATE INDEX IF NOT EXISTS idx_feedback_faculty ON feedback(faculty_id, cycle, status);
CREATE TABLE IF NOT EXISTS settings (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


def default_cycle(now=None):
    now = now or datetime.now()
    if now.month >= 7:
        return f"{now.year}-{str(now.year + 1)[-2:]} Odd Semester"
    return f"{now.year - 1}-{str(now.year)[-2:]} Even Semester"


def create_app(test_config=None):
    app = Flask(__name__, instance_relative_config=True)
    os.makedirs(app.instance_path, exist_ok=True)

    # A stable secret: environment variable, else a key file kept in /instance
    secret = os.environ.get("SECRET_KEY")
    if not secret:
        key_file = os.path.join(app.instance_path, "secret.key")
        if os.path.exists(key_file):
            with open(key_file) as fh:
                secret = fh.read().strip()
        else:
            secret = secrets.token_hex(32)
            with open(key_file, "w") as fh:
                fh.write(secret)

    app.config.update(
        SECRET_KEY=secret,
        DATABASE=os.path.join(app.instance_path, "feedback.db"),
        ADMIN_USER=os.environ.get("ADMIN_USER", "admin"),
        ADMIN_PASSWORD=os.environ.get("ADMIN_PASSWORD", "admin123"),
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
    )
    if test_config:
        app.config.update(test_config)

    # ------------------------------------------------------------------ db
    def get_db():
        if "db" not in g:
            g.db = sqlite3.connect(app.config["DATABASE"])
            g.db.row_factory = sqlite3.Row
            g.db.execute("PRAGMA foreign_keys = ON")
        return g.db

    @app.teardown_appcontext
    def close_db(_exc):
        db = g.pop("db", None)
        if db is not None:
            db.close()

    def init_db():
        db = get_db()
        db.executescript(SCHEMA)
        db.commit()

    app.init_db = init_db
    app.get_db = get_db
    with app.app_context():
        init_db()

    def get_setting(key, default=None):
        row = get_db().execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else default

    def set_setting(key, value):
        db = get_db()
        db.execute("INSERT INTO settings(key, value) VALUES(?, ?) "
                   "ON CONFLICT(key) DO UPDATE SET value = excluded.value", (key, value))
        db.commit()

    def current_cycle():
        return get_setting("cycle") or default_cycle()

    def window_open():
        return get_setting("open", "1") == "1"

    # ------------------------------------------------------------- helpers
    def student_hash(roll):
        """One-way hash: we can spot a second submission without knowing who it was."""
        msg = roll.strip().upper().encode()
        return hmac.new(app.config["SECRET_KEY"].encode(), msg, hashlib.sha256).hexdigest()

    app.student_hash = student_hash
    app.current_cycle = current_cycle

    def csrf_token():
        if "csrf" not in session:
            session["csrf"] = secrets.token_hex(16)
        return session["csrf"]

    @app.before_request
    def check_csrf():
        if request.method == "POST":
            sent = request.form.get("csrf_token", "")
            if not hmac.compare_digest(sent, session.get("csrf", "!")):
                abort(400, "Your session expired. Go back, refresh the page and try again.")

    def admin_required(view):
        @wraps(view)
        def wrapped(*a, **kw):
            if not session.get("admin"):
                return redirect(url_for("login", next=request.path))
            return view(*a, **kw)
        return wrapped

    @app.template_filter("fromjson")
    def fromjson(value):
        try:
            return json.loads(value or "[]")
        except ValueError:
            return []

    @app.template_filter("stars")
    def stars(value):
        return "–" if value is None else f"{value:.2f}"

    @app.template_filter("pct")
    def pct(part, whole):
        return round(100 * (part or 0) / whole) if whole else 0

    @app.template_filter("nice_date")
    def nice_date(value):
        try:
            return datetime.fromisoformat(value).strftime("%d %b %Y")
        except (TypeError, ValueError):
            return value

    @app.context_processor
    def inject_globals():
        pending = 0
        if session.get("admin"):
            pending = get_db().execute(
                "SELECT COUNT(*) FROM feedback WHERE status = 'pending'").fetchone()[0]
        return dict(csrf_token=csrf_token, CRITERIA=CRITERIA, cycle=current_cycle(),
                    pending_count=pending, is_admin=bool(session.get("admin")))

    # ------------------------------------------------------ student side
    @app.route("/")
    def index():
        faculty = get_db().execute(
            "SELECT * FROM faculty WHERE active = 1 ORDER BY name").fetchall()
        return render_template("index.html", faculty=faculty, is_open=window_open(),
                               max_comment=MAX_COMMENT, form={})

    @app.route("/submit", methods=["POST"])
    def submit():
        db = get_db()
        form = request.form
        faculty = db.execute("SELECT * FROM faculty WHERE active = 1 ORDER BY name").fetchall()

        def show_error(message):
            flash(message, "error")
            return render_template("index.html", faculty=faculty, is_open=window_open(),
                                   max_comment=MAX_COMMENT, form=form), 400

        if form.get("website"):            # honeypot: real students never see this field
            return redirect(url_for("thanks"))
        if not window_open():
            return show_error("Feedback is closed at the moment.")

        try:
            faculty_id = int(form.get("faculty_id", ""))
        except ValueError:
            return show_error("Choose the faculty member you are rating.")
        fac = db.execute("SELECT * FROM faculty WHERE id = ? AND active = 1",
                         (faculty_id,)).fetchone()
        if not fac:
            return show_error("That faculty member is not available for feedback.")

        roll = form.get("roll", "").strip()
        if not re.fullmatch(r"[A-Za-z0-9/_\-]{3,20}", roll):
            return show_error("Enter your roll number using 3–20 letters, digits, - or /.")

        ratings = {}
        for key in CRITERIA_KEYS:
            try:
                value = int(form.get(f"r_{key}", ""))
            except ValueError:
                value = 0
            if not 1 <= value <= 5:
                label = dict(CRITERIA)[key]
                return show_error(f"Give a rating from 1 to 5 for “{label}”.")
            ratings[key] = value
        avg = round(sum(ratings.values()) / len(ratings), 2)

        comment = form.get("comment", "").strip()
        if len(comment) > MAX_COMMENT:
            return show_error(f"Keep your comment under {MAX_COMMENT} characters.")

        result = analyze(comment, avg)
        status = "pending" if result["flags"] else "approved"
        cycle = current_cycle()

        try:
            db.execute(
                """INSERT INTO feedback
                   (faculty_id, cycle, student_hash, r_clarity, r_knowledge, r_punctuality,
                    r_interaction, r_syllabus, r_fairness, avg_rating, comment, sentiment,
                    sentiment_label, themes, flags, status, created_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (fac["id"], cycle, student_hash(roll), *[ratings[k] for k in CRITERIA_KEYS],
                 avg, comment or None, result["score"], result["label"],
                 json.dumps(result["themes"]), json.dumps(result["flags"]), status,
                 datetime.now().isoformat(timespec="seconds")))
            db.commit()
        except sqlite3.IntegrityError:
            return show_error(f"You have already given feedback for {fac['name']} this cycle.")

        session["last_status"] = status
        return redirect(url_for("thanks"))

    @app.route("/thanks")
    def thanks():
        return render_template("thanks.html", status=session.pop("last_status", "approved"))

    # -------------------------------------------------------------- admin
    @app.route("/admin/login", methods=["GET", "POST"])
    def login():
        if request.method == "POST":
            user_ok = hmac.compare_digest(request.form.get("username", ""),
                                          app.config["ADMIN_USER"])
            pass_ok = hmac.compare_digest(request.form.get("password", ""),
                                          app.config["ADMIN_PASSWORD"])
            if user_ok and pass_ok:
                session.clear()
                session["admin"] = True
                nxt = request.args.get("next", "")
                return redirect(nxt if nxt.startswith("/admin") else url_for("dashboard"))
            flash("Wrong username or password.", "error")
        return render_template("login.html")

    @app.route("/admin/logout", methods=["POST"])
    def logout():
        session.clear()
        return redirect(url_for("index"))

    def selected_cycle():
        return request.args.get("cycle") or current_cycle()

    def all_cycles():
        rows = get_db().execute("SELECT DISTINCT cycle FROM feedback ORDER BY cycle DESC").fetchall()
        cycles = [r["cycle"] for r in rows]
        if current_cycle() not in cycles:
            cycles.insert(0, current_cycle())
        return cycles

    @app.route("/admin")
    @admin_required
    def dashboard():
        db = get_db()
        cyc = selected_cycle()
        avg_cols = ", ".join(f"AVG(fb.r_{k}) AS a_{k}" for k in CRITERIA_KEYS)
        rows = db.execute(
            f"""SELECT f.*, COUNT(fb.id) AS n, AVG(fb.avg_rating) AS avg_rating,
                       SUM(fb.sentiment_label = 'positive') AS pos,
                       SUM(fb.sentiment_label = 'neutral')  AS neu,
                       SUM(fb.sentiment_label = 'negative') AS neg,
                       {avg_cols}
                FROM faculty f
                LEFT JOIN feedback fb
                       ON fb.faculty_id = f.id AND fb.cycle = ? AND fb.status = 'approved'
                GROUP BY f.id
                ORDER BY (COUNT(fb.id) = 0), AVG(fb.avg_rating) DESC, f.name""", (cyc,)).fetchall()

        totals = db.execute(
            """SELECT COUNT(*) AS n, AVG(avg_rating) AS avg,
                      SUM(sentiment_label='negative') AS neg
               FROM feedback WHERE cycle = ? AND status = 'approved'""", (cyc,)).fetchone()
        pending = db.execute("SELECT COUNT(*) FROM feedback WHERE status='pending'").fetchone()[0]
        rejected = db.execute("SELECT COUNT(*) FROM feedback WHERE cycle=? AND status='rejected'",
                              (cyc,)).fetchone()[0]

        criteria_avg = {}
        for k in CRITERIA_KEYS:
            r = db.execute(f"SELECT AVG(r_{k}) FROM feedback WHERE cycle=? AND status='approved'",
                           (cyc,)).fetchone()[0]
            criteria_avg[k] = r

        return render_template("dashboard.html", rows=rows, totals=totals, pending=pending,
                               rejected=rejected, cyc=cyc, cycles=all_cycles(),
                               criteria_avg=criteria_avg, is_open=window_open())

    @app.route("/admin/faculty/<int:fid>")
    @admin_required
    def faculty_report(fid):
        db = get_db()
        cyc = selected_cycle()
        fac = db.execute("SELECT * FROM faculty WHERE id = ?", (fid,)).fetchone()
        if not fac:
            abort(404)
        avg_cols = ", ".join(f"AVG(r_{k}) AS a_{k}" for k in CRITERIA_KEYS)
        stats = db.execute(
            f"""SELECT COUNT(*) AS n, AVG(avg_rating) AS avg, AVG(sentiment) AS sent,
                       SUM(sentiment_label='positive') AS pos,
                       SUM(sentiment_label='neutral')  AS neu,
                       SUM(sentiment_label='negative') AS neg, {avg_cols}
                FROM feedback WHERE faculty_id=? AND cycle=? AND status='approved'""",
            (fid, cyc)).fetchone()
        comments = db.execute(
            """SELECT * FROM feedback WHERE faculty_id=? AND cycle=? AND status='approved'
               AND comment IS NOT NULL ORDER BY created_at DESC""", (fid, cyc)).fetchall()

        distribution = {i: 0 for i in range(1, 6)}
        for r in db.execute("SELECT avg_rating FROM feedback WHERE faculty_id=? AND cycle=? "
                            "AND status='approved'", (fid, cyc)):
            distribution[min(5, max(1, round(r["avg_rating"])))] += 1

        theme_counts = {}
        for c in comments:
            for t in json.loads(c["themes"]):
                theme_counts[t] = theme_counts.get(t, 0) + 1
        themes = sorted(theme_counts.items(), key=lambda kv: -kv[1])

        scored = [(k, label, stats[f"a_{k}"]) for k, label in CRITERIA
                  if stats[f"a_{k}"] is not None]
        weak = [(SUGGESTIONS[k], label, v) for k, label, v in sorted(scored, key=lambda x: x[2])
                if v < 3.5][:3]

        return render_template("faculty_report.html", fac=fac, stats=stats, comments=comments,
                               distribution=distribution, themes=themes, weak=weak, cyc=cyc,
                               cycles=all_cycles())

    @app.route("/admin/review")
    @admin_required
    def review():
        items = get_db().execute(
            """SELECT fb.*, f.name AS faculty_name FROM feedback fb
               JOIN faculty f ON f.id = fb.faculty_id
               WHERE fb.status = 'pending' ORDER BY fb.created_at""").fetchall()
        return render_template("review.html", items=items)

    @app.route("/admin/review/<int:fid>", methods=["POST"])
    @admin_required
    def review_action(fid):
        db = get_db()
        action = request.form.get("action")
        if action == "approve":
            db.execute("UPDATE feedback SET status='approved' WHERE id=? AND status='pending'", (fid,))
            flash("Feedback approved and added to the report.", "ok")
        elif action == "ratings_only":
            db.execute("""UPDATE feedback SET status='approved', comment=NULL, sentiment=NULL,
                          sentiment_label='none', themes='[]'
                          WHERE id=? AND status='pending'""", (fid,))
            flash("Ratings kept, comment removed.", "ok")
        elif action == "reject":
            db.execute("UPDATE feedback SET status='rejected' WHERE id=? AND status='pending'", (fid,))
            flash("Feedback rejected. It will not appear in any report.", "ok")
        else:
            abort(400)
        db.commit()
        return redirect(url_for("review"))

    @app.route("/admin/manage", methods=["GET", "POST"])
    @admin_required
    def manage():
        db = get_db()
        if request.method == "POST":
            action = request.form.get("action")
            if action == "add":
                name = request.form.get("name", "").strip()
                dept = request.form.get("department", "").strip()
                subject = request.form.get("subject", "").strip()
                if not (name and dept and subject):
                    flash("Fill in name, department and subject.", "error")
                else:
                    db.execute("INSERT INTO faculty(name, department, subject) VALUES(?,?,?)",
                               (name, dept, subject))
                    db.commit()
                    flash(f"Added {name}.", "ok")
            elif action == "toggle":
                db.execute("UPDATE faculty SET active = 1 - active WHERE id = ?",
                           (request.form.get("id", type=int),))
                db.commit()
            elif action == "delete":
                db.execute("DELETE FROM faculty WHERE id = ?", (request.form.get("id", type=int),))
                db.commit()
                flash("Faculty and all their feedback deleted.", "ok")
            elif action == "cycle":
                name = request.form.get("cycle_name", "").strip()
                if 3 <= len(name) <= 40:
                    set_setting("cycle", name)
                    flash(f"Feedback cycle is now “{name}”.", "ok")
                else:
                    flash("Cycle name must be 3–40 characters.", "error")
            elif action == "window":
                set_setting("open", "0" if window_open() else "1")
                flash("Feedback is now " + ("open." if window_open() else "closed."), "ok")
            return redirect(url_for("manage"))
        faculty = db.execute("SELECT * FROM faculty ORDER BY name").fetchall()
        return render_template("manage.html", faculty=faculty, is_open=window_open())

    @app.route("/admin/export.csv")
    @admin_required
    def export_csv():
        cyc = selected_cycle()
        rows = get_db().execute(
            """SELECT f.name, f.department, f.subject, fb.* FROM feedback fb
               JOIN faculty f ON f.id = fb.faculty_id
               WHERE fb.cycle = ? AND fb.status = 'approved' ORDER BY f.name, fb.created_at""",
            (cyc,)).fetchall()
        out = io.StringIO()
        w = csv.writer(out)
        w.writerow(["Faculty", "Department", "Subject", "Cycle", "Date",
                    *[label for _, label in CRITERIA], "Average", "Sentiment", "Score",
                    "Themes", "Comment"])
        for r in rows:
            w.writerow([r["name"], r["department"], r["subject"], r["cycle"], r["created_at"],
                        *[r[f"r_{k}"] for k in CRITERIA_KEYS], r["avg_rating"],
                        r["sentiment_label"], r["sentiment"] if r["sentiment"] is not None else "",
                        "; ".join(json.loads(r["themes"])), r["comment"] or ""])
        safe = re.sub(r"[^A-Za-z0-9]+", "_", cyc).strip("_")
        return Response(out.getvalue(), mimetype="text/csv",
                        headers={"Content-Disposition": f"attachment; filename=feedback_{safe}.csv"})

    @app.errorhandler(400)
    @app.errorhandler(404)
    def error_page(err):
        return render_template("error.html", err=err), err.code

    return app


app = create_app()

if __name__ == "__main__":
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1")
