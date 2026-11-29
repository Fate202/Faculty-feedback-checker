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
from urllib import request as urllib_request
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from datetime import datetime
from functools import wraps

from flask import (Flask, Response, abort, flash, g, redirect, render_template,
                   request, session, url_for)
from werkzeug.security import check_password_hash, generate_password_hash

from analyzer import SUGGESTIONS, analyze
from analytics import evidence_suggestions
from ml_pipeline import load_model, predict_sentiment, train_and_evaluate
from reporting import build_pdf_report
from topic_analysis import detect_topic

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FACULTY_CSV = os.path.join(BASE_DIR, "faculty.csv")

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
    topic           TEXT NOT NULL DEFAULT 'Other',
    topic_evidence  TEXT NOT NULL DEFAULT '[]',
    confidence      REAL,
    model_name      TEXT NOT NULL DEFAULT 'legacy-rule',
    original_sentiment_label TEXT,
    original_topic  TEXT,
    subject_override TEXT,
    source          TEXT NOT NULL DEFAULT 'student',
    manual_corrected_at TEXT,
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
CREATE TABLE IF NOT EXISTS corrections (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    feedback_id     INTEGER NOT NULL REFERENCES feedback(id) ON DELETE CASCADE,
    field           TEXT NOT NULL,
    original_label  TEXT NOT NULL,
    corrected_label TEXT NOT NULL,
    corrected_at    TEXT NOT NULL,
    corrected_by    TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS users (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    username        TEXT NOT NULL UNIQUE,
    password_hash   TEXT NOT NULL,
    role            TEXT NOT NULL CHECK(role IN ('admin', 'faculty')),
    faculty_id      INTEGER REFERENCES faculty(id) ON DELETE SET NULL,
    created_at      TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS report_metadata (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    faculty_id      INTEGER NOT NULL,
    cycle           TEXT NOT NULL,
    generated_at    TEXT NOT NULL,
    generated_by    TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS model_runs (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    application_model TEXT NOT NULL,
    training_count  INTEGER NOT NULL,
    metrics_json    TEXT NOT NULL,
    created_at      TEXT NOT NULL,
    created_by      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_feedback_created ON feedback(created_at);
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
        GOOGLE_CLIENT_ID=os.environ.get("GOOGLE_CLIENT_ID"),
        GOOGLE_CLIENT_SECRET=os.environ.get("GOOGLE_CLIENT_SECRET"),
        GOOGLE_ALLOWED_DOMAIN=os.environ.get("GOOGLE_ALLOWED_DOMAIN"),
        GOOGLE_ALLOWED_EMAILS=(
            [email.strip().lower() for email in os.environ.get("GOOGLE_ALLOWED_EMAILS", "").split(",") if email.strip()]
        ),
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
        MAX_CONTENT_LENGTH=5 * 1024 * 1024,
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
        columns = {row["name"] for row in db.execute("PRAGMA table_info(feedback)")}
        additions = {
            "topic": "TEXT NOT NULL DEFAULT 'Other'",
            "topic_evidence": "TEXT NOT NULL DEFAULT '[]'",
            "confidence": "REAL",
            "model_name": "TEXT NOT NULL DEFAULT 'legacy-rule'",
            "original_sentiment_label": "TEXT",
            "original_topic": "TEXT",
            "subject_override": "TEXT",
            "source": "TEXT NOT NULL DEFAULT 'student'",
            "manual_corrected_at": "TEXT",
        }
        for column, definition in additions.items():
            if column not in columns:
                db.execute(f"ALTER TABLE feedback ADD COLUMN {column} {definition}")
        db.execute("CREATE INDEX IF NOT EXISTS idx_feedback_topic ON feedback(topic, cycle, status)")
        backfill_marker = db.execute("SELECT value FROM settings WHERE key='topic_backfill_v1'").fetchone()
        if not backfill_marker:
            cursor = db.execute("SELECT id, comment, sentiment_label FROM feedback WHERE comment IS NOT NULL AND topic='Other'")
            while rows := cursor.fetchmany(500):
                updates = []
                for row in rows:
                    topic_result = detect_topic(row["comment"])
                    updates.append((topic_result["topic"], json.dumps(topic_result["evidence"]),
                                    row["sentiment_label"], topic_result["topic"], row["id"]))
                db.executemany("""UPDATE feedback SET topic=?, topic_evidence=?,
                                  original_sentiment_label=COALESCE(original_sentiment_label,?),
                                  original_topic=COALESCE(original_topic,?) WHERE id=?""", updates)
            db.execute("INSERT INTO settings(key,value) VALUES('topic_backfill_v1','1')")
        evidence_marker = db.execute("SELECT value FROM settings WHERE key='topic_evidence_v2'").fetchone()
        if not evidence_marker:
            cursor = db.execute("SELECT id, comment FROM feedback WHERE comment IS NOT NULL")
            while rows := cursor.fetchmany(500):
                updates = []
                for row in rows:
                    topic_result = detect_topic(row["comment"])
                    updates.append((json.dumps(topic_result["evidence"]), row["id"]))
                db.executemany("UPDATE feedback SET topic_evidence=? WHERE id=?", updates)
            db.execute("INSERT INTO settings(key,value) VALUES('topic_evidence_v2','1')")
        db.commit()

    def sync_faculty_csv():
        if not os.path.exists(FACULTY_CSV):
            return
        db = get_db()
        existing = {row["name"] for row in db.execute("SELECT name FROM faculty")}
        with open(FACULTY_CSV, newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                if row["name"] in existing:
                    continue
                db.execute(
                    "INSERT INTO faculty(name, department, subject) VALUES(?,?,?)",
                    (row["name"], row["department"], row["subject"]),
                )
        db.commit()

    app.init_db = init_db
    app.get_db = get_db
    with app.app_context():
        init_db()
        if not test_config:
            sync_faculty_csv()
        try:
            app.extensions["sentiment_model"] = load_model()
        except Exception as exc:
            app.logger.warning("Sentiment model could not be loaded; using legacy analyzer: %s", exc)
            app.extensions["sentiment_model"] = None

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

    def roles_required(*roles):
        def decorate(view):
            @wraps(view)
            def wrapped(*a, **kw):
                role = session.get("role") or ("admin" if session.get("admin") else None)
                if role not in roles:
                    if not role:
                        return redirect(url_for("login", next=request.path))
                    abort(403)
                return view(*a, **kw)
            return wrapped
        return decorate

    def google_login_enabled():
        return bool(app.config.get("GOOGLE_CLIENT_ID") and app.config.get("GOOGLE_CLIENT_SECRET"))

    def safe_admin_next(value):
        return value if value and value.startswith("/admin") and not value.startswith("//") else url_for("dashboard")

    def google_oauth_redirect_uri():
        return url_for("google_callback", _external=True)

    def allowed_google_email(email):
        if not email:
            return False
        allowed_domain = app.config.get("GOOGLE_ALLOWED_DOMAIN")
        allowed_emails = app.config.get("GOOGLE_ALLOWED_EMAILS") or []
        email = email.lower()
        if allowed_emails and email not in allowed_emails:
            return False
        if allowed_domain and not email.endswith(f"@{allowed_domain.lower()}"):
            return False
        return True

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
    def inject_login_state():
        return {"google_login_enabled": google_login_enabled()}

    @app.context_processor
    def inject_globals():
        pending = 0
        if session.get("admin"):
            pending = get_db().execute(
                "SELECT COUNT(*) FROM feedback WHERE status = 'pending'").fetchone()[0]
        return dict(csrf_token=csrf_token, CRITERIA=CRITERIA, cycle=current_cycle(),
                    pending_count=pending, is_admin=bool(session.get("admin")),
                    is_faculty=session.get("role") == "faculty")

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
        pipeline = app.extensions.get("sentiment_model")
        ml_result = predict_sentiment(comment, pipeline) if comment and pipeline else None
        sentiment_label = ml_result["label"] if ml_result else result["label"]
        topic_result = detect_topic(comment)
        confidence = ml_result["confidence"] if ml_result else None
        model_name = "TF-IDF + Logistic Regression" if ml_result else "Legacy lexicon fallback"
        status = "pending" if result["flags"] else "approved"
        cycle = current_cycle()

        try:
            db.execute(
                """INSERT INTO feedback
                                     (faculty_id, cycle, student_hash, r_clarity, r_knowledge, r_punctuality,
                                        r_interaction, r_syllabus, r_fairness, avg_rating, comment, sentiment,
                                        sentiment_label, themes, topic, topic_evidence, confidence, model_name,
                                        original_sentiment_label, original_topic, flags, status, created_at)
                                     VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (fac["id"], cycle, student_hash(roll), *[ratings[k] for k in CRITERIA_KEYS],
                                 avg, comment or None, result["score"], sentiment_label,
                                 json.dumps(result["themes"]), topic_result["topic"],
                                 json.dumps(topic_result["evidence"]), confidence, model_name,
                                 sentiment_label, topic_result["topic"], json.dumps(result["flags"]), status,
                 datetime.now().isoformat(timespec="seconds")))
            db.commit()
        except sqlite3.IntegrityError:
            return show_error(f"You have already given feedback for {fac['name']} this cycle.")

        session["last_status"] = status
        session["last_submission"] = {
            "comment": comment,
            "sentiment": sentiment_label,
            "confidence": confidence,
            "topic": topic_result["topic"],
            "model_name": model_name,
        }
        return redirect(url_for("thanks"))

    @app.route("/thanks")
    def thanks():
        return render_template("thanks.html", status=session.pop("last_status", "approved"),
                               analysis=session.pop("last_submission", None))

    # -------------------------------------------------------------- admin
    @app.route("/admin/login", methods=["GET", "POST"])
    def login():
        if request.method == "POST":
            username = request.form.get("username", "").strip()
            password = request.form.get("password", "")
            legacy_user_ok = hmac.compare_digest(username, app.config["ADMIN_USER"])
            legacy_pass_ok = hmac.compare_digest(password, app.config["ADMIN_PASSWORD"])
            stored_user = get_db().execute("SELECT * FROM users WHERE username=?", (username,)).fetchone()
            stored_user_ok = bool(stored_user and check_password_hash(stored_user["password_hash"], password))
            if legacy_user_ok and legacy_pass_ok:
                session.clear()
                session["admin"] = True
                session["role"] = "admin"
                session["username"] = username
                return redirect(safe_admin_next(request.form.get("next") or request.args.get("next")))
            if stored_user_ok:
                session.clear()
                session["role"] = stored_user["role"]
                session["username"] = stored_user["username"]
                session["user_id"] = stored_user["id"]
                session["faculty_id"] = stored_user["faculty_id"]
                session["admin"] = stored_user["role"] == "admin"
                destination = safe_admin_next(request.form.get("next") or request.args.get("next"))
                if stored_user["role"] == "faculty":
                    next_path = request.form.get("next") or request.args.get("next", "")
                    destination = next_path if next_path.startswith("/faculty/") else url_for("faculty_dashboard")
                return redirect(destination)
            flash("Wrong username or password.", "error")
        return render_template("login.html", google_login_enabled=google_login_enabled())

    @app.route("/admin/login/google")
    def login_google():
        if not google_login_enabled():
            flash("Google login is not configured for this deployment.", "error")
            return redirect(url_for("login"))

        state = secrets.token_urlsafe(32)
        session["google_oauth_state"] = state
        session["google_oauth_next"] = safe_admin_next(request.args.get("next"))

        params = {
            "client_id": app.config["GOOGLE_CLIENT_ID"],
            "redirect_uri": google_oauth_redirect_uri(),
            "response_type": "code",
            "scope": "openid email profile",
            "access_type": "online",
            "prompt": "select_account",
            "state": state,
        }
        google_auth_url = "https://accounts.google.com/o/oauth2/v2/auth?" + urlencode(params)
        return redirect(google_auth_url)

    @app.route("/admin/oauth/callback")
    def google_callback():
        if request.args.get("error"):
            flash("Google sign-in was cancelled or failed.", "error")
            return redirect(url_for("login"))

        state = request.args.get("state", "")
        saved_state = session.pop("google_oauth_state", "")
        if not state or not saved_state or not hmac.compare_digest(state, saved_state):
            flash("Google sign-in could not be verified. Please try again.", "error")
            return redirect(url_for("login"))

        code = request.args.get("code")
        if not code:
            flash("Google sign-in did not return an authorization code.", "error")
            return redirect(url_for("login"))

        token_payload = {
            "code": code,
            "client_id": app.config["GOOGLE_CLIENT_ID"],
            "client_secret": app.config["GOOGLE_CLIENT_SECRET"],
            "redirect_uri": google_oauth_redirect_uri(),
            "grant_type": "authorization_code",
        }
        token_req = urllib_request.Request(
            "https://oauth2.googleapis.com/token",
            data=urlencode(token_payload).encode(),
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            method="POST",
        )
        try:
            with urllib_request.urlopen(token_req, timeout=20) as token_response:
                token_data = json.loads(token_response.read().decode())
        except (HTTPError, URLError, ValueError):
            flash("Google authentication failed while exchanging the code.", "error")
            return redirect(url_for("login"))

        access_token = token_data.get("access_token")
        if not access_token:
            flash("Google did not return an access token.", "error")
            return redirect(url_for("login"))

        userinfo_req = urllib_request.Request(
            "https://www.googleapis.com/oauth2/v3/userinfo",
            headers={"Authorization": f"Bearer {access_token}"},
            method="GET",
        )
        try:
            with urllib_request.urlopen(userinfo_req, timeout=20) as userinfo_response:
                user = json.loads(userinfo_response.read().decode())
        except (HTTPError, URLError, ValueError):
            flash("Google user information could not be loaded.", "error")
            return redirect(url_for("login"))

        email = (user.get("email") or "").lower()
        if not email or not user.get("email_verified"):
            flash("Only verified Google accounts can access the admin dashboard.", "error")
            return redirect(url_for("login"))

        if not allowed_google_email(email):
            flash("This Google account is not authorized for admin access.", "error")
            return redirect(url_for("login"))

        session.clear()
        session["admin"] = True
        session["role"] = "admin"
        session["admin_name"] = user.get("name") or email.split("@", 1)[0]
        session["auth_provider"] = "google"
        return redirect(safe_admin_next(session.pop("google_oauth_next", "")))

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
        avg_cols = ", ".join(f"AVG(CASE WHEN fb.source='student' THEN fb.r_{k} END) AS a_{k}" for k in CRITERIA_KEYS)
        rows = db.execute(
            f"""SELECT f.*, COUNT(fb.id) AS n,
                       AVG(CASE WHEN fb.source='student' THEN fb.avg_rating END) AS avg_rating,
                       SUM(fb.sentiment_label = 'positive') AS pos,
                       SUM(fb.sentiment_label = 'neutral')  AS neu,
                       SUM(fb.sentiment_label = 'negative') AS neg,
                       {avg_cols}
                FROM faculty f
                LEFT JOIN feedback fb
                       ON fb.faculty_id = f.id AND fb.cycle = ? AND fb.status = 'approved'
                GROUP BY f.id
                ORDER BY (COUNT(fb.id) = 0),
                         AVG(CASE WHEN fb.source='student' THEN fb.avg_rating END) DESC, f.name""", (cyc,)).fetchall()

        totals = db.execute(
            """SELECT COUNT(*) AS n,
                      AVG(CASE WHEN source='student' THEN avg_rating END) AS avg,
                      SUM(sentiment_label='negative') AS neg
               FROM feedback WHERE cycle = ? AND status = 'approved'""", (cyc,)).fetchone()
        pending = db.execute("SELECT COUNT(*) FROM feedback WHERE status='pending'").fetchone()[0]
        rejected = db.execute("SELECT COUNT(*) FROM feedback WHERE cycle=? AND status='rejected'",
                              (cyc,)).fetchone()[0]

        criteria_avg = {}
        for k in CRITERIA_KEYS:
            r = db.execute(
                f"SELECT AVG(r_{k}) FROM feedback WHERE cycle=? AND status='approved' AND source='student'",
                (cyc,)).fetchone()[0]
            criteria_avg[k] = r

        sentiment_distribution = {label: 0 for label in ("positive", "neutral", "negative")}
        for row in db.execute("""SELECT sentiment_label, COUNT(*) AS n FROM feedback
                                WHERE cycle=? AND status='approved' AND comment IS NOT NULL
                                GROUP BY sentiment_label""", (cyc,)):
            if row["sentiment_label"] in sentiment_distribution:
                sentiment_distribution[row["sentiment_label"]] = row["n"]
        topic_distribution = db.execute("""SELECT topic, COUNT(*) AS n FROM feedback
                                  WHERE cycle=? AND status='approved' AND comment IS NOT NULL
                                  GROUP BY topic ORDER BY n DESC, topic""", (cyc,)).fetchall()
        topic_sentiment = db.execute("""SELECT topic, sentiment_label, COUNT(*) AS n FROM feedback
                               WHERE cycle=? AND status='approved' AND comment IS NOT NULL
                                 AND sentiment_label IN ('positive','neutral','negative')
                               GROUP BY topic, sentiment_label ORDER BY topic""", (cyc,)).fetchall()
        trend = db.execute("""SELECT substr(created_at,1,10) AS day, sentiment_label, COUNT(*) AS n
                     FROM feedback WHERE cycle=? AND status='approved' AND comment IS NOT NULL
                       AND sentiment_label IN ('positive','neutral','negative')
                     GROUP BY day, sentiment_label ORDER BY day""", (cyc,)).fetchall()
        recent_feedback = db.execute("""SELECT fb.comment, fb.sentiment_label, fb.confidence,
                                  fb.topic, fb.created_at, f.name AS faculty_name,
                                  COALESCE(fb.subject_override,f.subject) AS subject
                           FROM feedback fb JOIN faculty f ON f.id=fb.faculty_id
                           WHERE fb.cycle=? AND fb.status='approved' AND fb.comment IS NOT NULL
                           ORDER BY fb.created_at DESC LIMIT 8""", (cyc,)).fetchall()
        suggestion_rows = db.execute("""SELECT topic, topic_evidence, sentiment_label, comment
                               FROM feedback WHERE cycle=? AND status='approved'
                                 AND comment IS NOT NULL""", (cyc,)).fetchall()
        suggestions = evidence_suggestions(suggestion_rows)

        return render_template("dashboard.html", rows=rows, totals=totals, pending=pending,
                       rejected=rejected, cyc=cyc, cycles=all_cycles(),
                       criteria_avg=criteria_avg, is_open=window_open(),
                       sentiment_distribution=sentiment_distribution,
                       topic_distribution=topic_distribution,
                       topic_sentiment=topic_sentiment, trend=trend,
                       recent_feedback=recent_feedback, suggestions=suggestions)

    @app.route("/faculty")
    @roles_required("faculty")
    def faculty_dashboard():
        faculty_id = session.get("faculty_id")
        if not faculty_id:
            abort(403)
        return redirect(url_for("faculty_report", fid=faculty_id, cycle=selected_cycle()))

    @app.route("/admin/faculty/<int:fid>")
    @roles_required("admin", "faculty")
    def faculty_report(fid):
        if session.get("role") == "faculty" and session.get("faculty_id") != fid:
            abort(403)
        db = get_db()
        cyc = selected_cycle()
        fac = db.execute("SELECT * FROM faculty WHERE id = ?", (fid,)).fetchone()
        if not fac:
            abort(404)
        avg_cols = ", ".join(f"AVG(CASE WHEN source='student' THEN r_{k} END) AS a_{k}" for k in CRITERIA_KEYS)
        stats = db.execute(
            f"""SELECT COUNT(*) AS n,
                       AVG(CASE WHEN source='student' THEN avg_rating END) AS avg,
                       AVG(sentiment) AS sent,
                       SUM(sentiment_label='positive') AS pos,
                       SUM(sentiment_label='neutral')  AS neu,
                       SUM(sentiment_label='negative') AS neg, {avg_cols}
                FROM feedback WHERE faculty_id=? AND cycle=? AND status='approved'""",
            (fid, cyc)).fetchone()
        comments = db.execute(
                        """SELECT id, comment, sentiment_label, sentiment, confidence, topic,
                                            topic_evidence, themes, flags, model_name, original_sentiment_label,
                                            original_topic, manual_corrected_at, avg_rating, created_at, cycle
                             FROM feedback WHERE faculty_id=? AND cycle=? AND status='approved'
                                 AND comment IS NOT NULL ORDER BY created_at DESC""", (fid, cyc)).fetchall()

        distribution = {i: 0 for i in range(1, 6)}
        for r in db.execute("SELECT avg_rating FROM feedback WHERE faculty_id=? AND cycle=? "
                    "AND status='approved' AND source='student'", (fid, cyc)):
            distribution[min(5, max(1, round(r["avg_rating"])))] += 1

        theme_counts = {}
        for c in comments:
            for t in json.loads(c["themes"]):
                theme_counts[t] = theme_counts.get(t, 0) + 1
        themes = sorted(theme_counts.items(), key=lambda kv: -kv[1])
        topic_counts = db.execute("""SELECT topic, COUNT(*) AS n FROM feedback
                            WHERE faculty_id=? AND cycle=? AND status='approved'
                              AND comment IS NOT NULL GROUP BY topic ORDER BY n DESC""",
                            (fid, cyc)).fetchall()
        topic_sentiment = db.execute("""SELECT topic, sentiment_label, COUNT(*) AS n FROM feedback
                               WHERE faculty_id=? AND cycle=? AND status='approved'
                                 AND comment IS NOT NULL
                               GROUP BY topic, sentiment_label ORDER BY topic""",
                            (fid, cyc)).fetchall()
        suggestions = evidence_suggestions(comments)

        scored = [(k, label, stats[f"a_{k}"]) for k, label in CRITERIA
                  if stats[f"a_{k}"] is not None]
        weak = [(SUGGESTIONS[k], label, v) for k, label, v in sorted(scored, key=lambda x: x[2])
                if v < 3.5][:3]

        return render_template("faculty_report.html", fac=fac, stats=stats, comments=comments,
                               distribution=distribution, themes=themes, weak=weak, cyc=cyc,
                               cycles=all_cycles(), topic_counts=topic_counts,
                               topic_sentiment=topic_sentiment, suggestions=suggestions)

    @app.route("/admin/faculty/<int:fid>/report.pdf")
    @roles_required("admin", "faculty")
    def download_faculty_report(fid):
        if session.get("role") == "faculty" and session.get("faculty_id") != fid:
            abort(403)
        db = get_db()
        cyc = selected_cycle()
        faculty_row = db.execute("SELECT * FROM faculty WHERE id=?", (fid,)).fetchone()
        if not faculty_row:
            abort(404)
        response_count = db.execute("SELECT COUNT(*) FROM feedback WHERE faculty_id=? AND cycle=? AND status='approved'",
                                   (fid, cyc)).fetchone()[0]
        sentiment_counts = {label: 0 for label in ("positive", "neutral", "negative")}
        for row in db.execute("""SELECT sentiment_label, COUNT(*) AS n FROM feedback
                        WHERE faculty_id=? AND cycle=? AND status='approved'
                          AND comment IS NOT NULL GROUP BY sentiment_label""", (fid, cyc)):
            if row["sentiment_label"] in sentiment_counts:
                sentiment_counts[row["sentiment_label"]] = row["n"]
        topic_counts = db.execute("""SELECT topic, COUNT(*) AS n FROM feedback
                            WHERE faculty_id=? AND cycle=? AND status='approved'
                              AND comment IS NOT NULL GROUP BY topic ORDER BY n DESC""",
                            (fid, cyc)).fetchall()
        sentiment_rows = db.execute("""SELECT topic, sentiment_label, COUNT(*) AS n FROM feedback
                              WHERE faculty_id=? AND cycle=? AND status='approved'
                                AND comment IS NOT NULL GROUP BY topic, sentiment_label""",
                              (fid, cyc)).fetchall()
        matrix = {}
        for row in sentiment_rows:
            matrix.setdefault(row["topic"], {})[row["sentiment_label"]] = row["n"]
        suggestion_rows = db.execute("""SELECT topic, topic_evidence, sentiment_label, comment
                               FROM feedback WHERE faculty_id=? AND cycle=? AND status='approved'
                                 AND comment IS NOT NULL""", (fid, cyc)).fetchall()
        model_info = ("TF-IDF + Logistic Regression is active; historical labels may be rule-generated."
                      if app.extensions.get("sentiment_model") else
                      "Legacy lexicon analyzer is active; no trained TF-IDF model is loaded.")
        content = build_pdf_report({
            "faculty": faculty_row, "cycle": cyc, "response_count": response_count,
            "sentiment_counts": sentiment_counts,
            "topic_counts": [(row["topic"], row["n"]) for row in topic_counts],
            "topic_sentiment": sorted(matrix.items()),
            "suggestions": evidence_suggestions(suggestion_rows),
            "model_info": model_info,
            "generated_at": datetime.now().strftime("%d %b %Y %H:%M"),
        })
        db.execute("INSERT INTO report_metadata(faculty_id, cycle, generated_at, generated_by) VALUES(?,?,?,?)",
                   (fid, cyc, datetime.now().isoformat(timespec="seconds"),
                    session.get("username", "faculty")))
        db.commit()
        safe_cycle = re.sub(r"[^A-Za-z0-9]+", "_", cyc).strip("_")
        return Response(content, mimetype="application/pdf", headers={
            "Content-Disposition": f"attachment; filename=faculty_report_{fid}_{safe_cycle}.pdf"})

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

    @app.route("/admin/users", methods=["GET", "POST"])
    @admin_required
    def manage_users():
        db = get_db()
        if request.method == "POST":
            action = request.form.get("action")
            if action == "add":
                username = request.form.get("username", "").strip()
                password = request.form.get("password", "")
                role = request.form.get("role", "faculty")
                faculty_id = request.form.get("faculty_id", type=int)
                faculty = db.execute("SELECT id FROM faculty WHERE id=?", (faculty_id,)).fetchone()
                if not re.fullmatch(r"[A-Za-z0-9_.-]{3,40}", username):
                    flash("Username must be 3–40 letters, numbers, dots, dashes or underscores.", "error")
                elif len(password) < 8:
                    flash("Use a password with at least 8 characters.", "error")
                elif role not in ("admin", "faculty") or (role == "faculty" and not faculty):
                    flash("Choose a valid role and faculty member.", "error")
                else:
                    try:
                        db.execute("INSERT INTO users(username, password_hash, role, faculty_id, created_at) VALUES(?,?,?,?,?)",
                                   (username, generate_password_hash(password), role,
                                    faculty_id if role == "faculty" else None,
                                    datetime.now().isoformat(timespec="seconds")))
                        db.commit()
                        flash(f"Created {role} account for {username}.", "ok")
                    except sqlite3.IntegrityError:
                        flash("That username is already in use.", "error")
            elif action == "delete":
                user_id = request.form.get("id", type=int)
                if user_id == session.get("user_id"):
                    flash("You cannot delete the account you are currently using.", "error")
                else:
                    db.execute("DELETE FROM users WHERE id=?", (user_id,))
                    db.commit()
                    flash("User account removed.", "ok")
            return redirect(url_for("manage_users"))
        users = db.execute("""SELECT u.*, f.name AS faculty_name FROM users u
                              LEFT JOIN faculty f ON f.id=u.faculty_id ORDER BY u.username""").fetchall()
        faculty = db.execute("SELECT id, name FROM faculty ORDER BY name").fetchall()
        return render_template("users.html", users=users, faculty=faculty)

    @app.route("/admin/feedback")
    @roles_required("admin", "faculty")
    def feedback_details():
        db = get_db()
        filters = {
            "sentiment": request.args.get("sentiment", ""),
            "topic": request.args.get("topic", ""),
            "date_from": request.args.get("date_from", ""),
            "date_to": request.args.get("date_to", ""),
            "subject": request.args.get("subject", ""),
            "faculty_id": request.args.get("faculty_id", ""),
            "q": request.args.get("q", "").strip(),
        }
        query = """SELECT fb.id, fb.comment, fb.sentiment_label, fb.confidence, fb.topic,
                          fb.topic_evidence, fb.created_at, fb.cycle, fb.model_name,
                          fb.original_sentiment_label, fb.original_topic, fb.manual_corrected_at,
                          COALESCE(fb.subject_override, f.subject) AS subject,
                          f.name AS faculty_name
                   FROM feedback fb JOIN faculty f ON f.id=fb.faculty_id
                   WHERE fb.status='approved' AND fb.comment IS NOT NULL"""
        values = []
        if session.get("role") == "faculty":
            query += " AND fb.faculty_id=?"
            values.append(session.get("faculty_id"))
        elif filters["faculty_id"].isdigit():
            query += " AND fb.faculty_id=?"
            values.append(int(filters["faculty_id"]))
        if filters["sentiment"] in ("positive", "neutral", "negative"):
            query += " AND fb.sentiment_label=?"
            values.append(filters["sentiment"])
        if filters["topic"]:
            query += " AND fb.topic=?"
            values.append(filters["topic"])
        for key, operator in (("date_from", ">="), ("date_to", "<=")):
            if filters[key]:
                try:
                    datetime.strptime(filters[key], "%Y-%m-%d")
                except ValueError:
                    flash(f"Invalid {key.replace('_', ' ')} date.", "error")
                    filters[key] = ""
                if filters[key]:
                    query += f" AND substr(fb.created_at,1,10) {operator} ?"
                    values.append(filters[key])
        if filters["subject"]:
            query += " AND COALESCE(fb.subject_override, f.subject) LIKE ?"
            values.append(f"%{filters['subject']}%")
        if filters["q"]:
            query += " AND (fb.comment LIKE ? OR f.name LIKE ? OR COALESCE(fb.subject_override,f.subject) LIKE ?)"
            values.extend([f"%{filters['q']}%"] * 3)
        query += " ORDER BY fb.created_at DESC LIMIT 500"
        rows = db.execute(query, values).fetchall()
        faculty = db.execute("SELECT id, name FROM faculty WHERE active=1 ORDER BY name").fetchall()
        return render_template("feedback_details.html", rows=rows, filters=filters,
                               faculty=faculty, topics=sorted(set(["Other", *[
                                   "Teaching Method", "Communication", "Explanation/Clarity",
                                   "Punctuality", "Syllabus Completion", "Doubt Solving",
                                   "Classroom Interaction", "Assignments/Practical Work"]])))

    @app.route("/admin/feedback/<int:feedback_id>/correct", methods=["POST"])
    @admin_required
    def correct_feedback(feedback_id):
        db = get_db()
        row = db.execute("SELECT * FROM feedback WHERE id=?", (feedback_id,)).fetchone()
        if not row:
            abort(404)
        changes = []
        sentiment = request.form.get("sentiment", "")
        topic = request.form.get("topic", "")
        valid_topics = {"Other", "Teaching Method", "Communication", "Explanation/Clarity",
                        "Punctuality", "Syllabus Completion", "Doubt Solving",
                        "Classroom Interaction", "Assignments/Practical Work"}
        if sentiment and sentiment not in ("positive", "neutral", "negative"):
            abort(400)
        if topic and topic not in valid_topics:
            abort(400)
        now = datetime.now().isoformat(timespec="seconds")
        for field, corrected in (("sentiment", sentiment), ("topic", topic)):
            if corrected and corrected != row["sentiment_label" if field == "sentiment" else "topic"]:
                original = row["original_sentiment_label" if field == "sentiment" else "original_topic"]
                original = original or row["sentiment_label" if field == "sentiment" else "topic"]
                db.execute("INSERT INTO corrections(feedback_id, field, original_label, corrected_label, corrected_at, corrected_by) VALUES(?,?,?,?,?,?)",
                           (feedback_id, field, original, corrected, now, session.get("username", "admin")))
                changes.append((field, corrected))
        for field, corrected in changes:
            column = "sentiment_label" if field == "sentiment" else "topic"
            db.execute(f"UPDATE feedback SET {column}=? WHERE id=?", (corrected, feedback_id))
        if changes:
            db.execute("UPDATE feedback SET manual_corrected_at=? WHERE id=?", (now, feedback_id))
            db.commit()
            flash("Correction saved and retained for future training.", "ok")
        else:
            flash("No labels changed.", "ok")
        referrer = request.referrer or ""
        target = referrer if referrer.startswith("/") and not referrer.startswith("//") else url_for("feedback_details")
        return redirect(target)

    @app.route("/admin/import", methods=["GET", "POST"])
    @admin_required
    def import_feedback():
        db = get_db()
        faculty = db.execute("SELECT id, name FROM faculty WHERE active=1 ORDER BY name").fetchall()
        if request.method == "POST":
            uploaded = request.files.get("file")
            if not uploaded or not uploaded.filename:
                flash("Choose a CSV file to upload.", "error")
                return render_template("import.html", faculty=faculty), 400
            try:
                content = uploaded.stream.read().decode("utf-8-sig")
                reader = csv.DictReader(io.StringIO(content))
                if not reader.fieldnames:
                    raise ValueError("The CSV file has no header row.")
                fields = {field.strip().lower(): field for field in reader.fieldnames if field}
                if "feedback" not in fields:
                    raise ValueError("Required column missing: feedback.")
                staged, errors, seen = [], [], set()
                for line_number, raw in enumerate(reader, start=2):
                    if line_number > 10002:
                        errors.append("Maximum 10,000 data rows per upload.")
                        break
                    row = {name: (raw.get(original) or "").strip() for name, original in fields.items()}
                    comment = row.get("feedback", "")
                    if not comment or len(comment) > MAX_COMMENT:
                        errors.append(f"Row {line_number}: feedback must contain 1–{MAX_COMMENT} characters.")
                        continue
                    if row.get("sentiment") and row["sentiment"].lower() not in ("positive", "neutral", "negative"):
                        errors.append(f"Row {line_number}: sentiment must be positive, neutral or negative.")
                        continue
                    faculty_name = row.get("faculty", "")
                    faculty_row = db.execute("SELECT id FROM faculty WHERE name=? AND active=1", (faculty_name,)).fetchone() if faculty_name else None
                    faculty_id = faculty_row["id"] if faculty_row else request.form.get("faculty_id", type=int)
                    if not faculty_id or not db.execute("SELECT id FROM faculty WHERE id=? AND active=1", (faculty_id,)).fetchone():
                        errors.append(f"Row {line_number}: select a faculty member or provide a valid faculty column.")
                        continue
                    if faculty_name and not faculty_row:
                        errors.append(f"Row {line_number}: faculty '{faculty_name}' was not found.")
                        continue
                    raw_date = row.get("date", "")
                    try:
                        created_at = datetime.fromisoformat(raw_date).isoformat(timespec="seconds") if raw_date else datetime.now().isoformat(timespec="seconds")
                    except ValueError:
                        errors.append(f"Row {line_number}: date must use ISO format such as 2026-09-27.")
                        continue
                    unique = (faculty_id, re.sub(r"\s+", " ", comment.lower()).strip())
                    if unique in seen:
                        errors.append(f"Row {line_number}: duplicate feedback in this file.")
                        continue
                    seen.add(unique)
                    staged.append((faculty_id, comment, row.get("subject") or None, created_at,
                                   row.get("sentiment", "").lower() or None))
                if errors:
                    flash("Upload not imported. " + " ".join(errors[:8]), "error")
                    return render_template("import.html", faculty=faculty), 400
                for faculty_id, comment, subject, created_at, supplied_label in staged:
                    analysis = analyze(comment, None)
                    prediction = predict_sentiment(comment, app.extensions.get("sentiment_model")) if app.extensions.get("sentiment_model") else None
                    label = supplied_label or (prediction["label"] if prediction else analysis["label"])
                    confidence = prediction["confidence"] if prediction and not supplied_label else None
                    model_name = "CSV labeled input" if supplied_label else ("TF-IDF + Logistic Regression" if prediction else "Legacy lexicon fallback")
                    topic_result = detect_topic(comment)
                    db.execute("""INSERT INTO feedback
                        (faculty_id, cycle, student_hash, r_clarity, r_knowledge, r_punctuality,
                         r_interaction, r_syllabus, r_fairness, avg_rating, comment, sentiment,
                         sentiment_label, themes, topic, topic_evidence, confidence, model_name,
                         original_sentiment_label, original_topic, subject_override, source, flags,
                         status, created_at)
                         VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                        (faculty_id, current_cycle(), "import-" + secrets.token_hex(20),
                         0, 0, 0, 0, 0, 0, 0, comment, analysis["score"], label,
                         json.dumps(analysis["themes"]), topic_result["topic"],
                         json.dumps(topic_result["evidence"]), confidence, model_name,
                         label, topic_result["topic"], subject, "import",
                         json.dumps(analysis["flags"]), "pending" if analysis["flags"] else "approved",
                         created_at))
                db.commit()
                flash(f"Imported {len(staged)} feedback rows. Flagged rows are in the review queue.", "ok")
                return redirect(url_for("feedback_details"))
            except (UnicodeDecodeError, csv.Error, ValueError) as exc:
                flash(f"Could not read CSV: {exc}", "error")
                return render_template("import.html", faculty=faculty), 400
        return render_template("import.html", faculty=faculty)

    @app.route("/admin/model-performance", methods=["GET", "POST"])
    @admin_required
    def model_performance():
        db = get_db()
        if request.method == "POST":
            rows = db.execute("""SELECT comment, sentiment_label FROM feedback
                                WHERE comment IS NOT NULL AND sentiment_label IN ('negative','neutral','positive')
                                  AND status='approved' ORDER BY id""").fetchall()
            try:
                report = train_and_evaluate(rows)
                app.extensions["sentiment_model"] = load_model()
                db.execute("INSERT INTO model_runs(application_model, training_count, metrics_json, created_at, created_by) VALUES(?,?,?,?,?)",
                           (report["application_model"], report["unique_examples"], json.dumps(report),
                            datetime.now().isoformat(timespec="seconds"), session.get("username", "admin")))
                set_setting("model_name", report["application_model"])
                db.commit()
                flash("Logistic Regression model trained and evaluation saved.", "ok")
            except ValueError as exc:
                flash(str(exc), "error")
            return redirect(url_for("model_performance"))
        run = db.execute("SELECT * FROM model_runs ORDER BY id DESC LIMIT 1").fetchone()
        report = json.loads(run["metrics_json"]) if run else None
        return render_template("model_performance.html", report=report, run=run,
                               model_active=bool(app.extensions.get("sentiment_model")))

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
