# Faculty Feedback Checker

A web app where students give anonymous feedback on their faculty, and an
automatic **checker** reads every comment before it reaches a report.

**What the checker does**

| Check | What happens |
|---|---|
| Sentiment | Each comment is scored from -1 to +1 and labelled positive, neutral or negative (handles "not good", "very helpful", "too fast", etc.) |
| Themes | Finds what the comment is about: teaching pace, doubts, punctuality, notes, exams, practicals, behaviour... |
| Abusive language | Held for admin review (English and common Hindi/Marathi slang) |
| Random typing | "asdfgh", "aaaaaa" held for review |
| Personal details | Phone numbers and emails held for review |
| Comment vs. rating mismatch | "Terrible, boring" with 5-star ratings is held for review |
| Duplicates | One feedback per student per faculty per cycle. The roll number is stored only as an HMAC hash |

Clean feedback is counted immediately. Held feedback waits in the **Review queue**, where
the admin can approve it, keep the ratings but remove the comment, or reject it.

## Features

**Students**
- Marksheet-style form: 6 criteria rated 1 to 5, plus an optional comment
- Anonymous, mobile friendly, no login needed

**Admin**
- Dashboard: faculty ranking, ratings, sentiment bar, averages per criterion
- Faculty report: criteria scores, rating distribution, themes, suggested focus areas, all comments
- Review queue for flagged feedback
- Add, hide and delete faculty; set the cycle name; open or close the feedback window
- Download a cycle as CSV, print a report
- Switch between past cycles

## Run it

You need Python 3.9 or newer.

```bash
cd faculty_feedback_checker

# 1. (recommended) create a virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 2. install the only dependency (Flask)
pip install -r requirements.txt

# 3. optional: load demo faculty and feedback
python seed.py

# 4. start the app
python app.py
```

Open <http://127.0.0.1:5000>.

- Student form: `/`
- Admin: `/admin/login`. Default login is **admin / admin123**

### Change the admin password (do this before real use)

```bash
# macOS / Linux
ADMIN_USER=principal ADMIN_PASSWORD='a-strong-password' python app.py

# Windows PowerShell
$env:ADMIN_PASSWORD = "a-strong-password"; python app.py
```

`SECRET_KEY` can also be set as an environment variable. If it is not set, a random key is
created once in `instance/secret.key`. **Keep that file. If it changes, duplicate detection
resets because roll hashes are derived from it.**

## Run the tests

```bash
python -m unittest discover -s tests -v
```

## Project layout

```
faculty_feedback_checker/
├── app.py            Flask app: routes, database, admin, CSV export
├── analyzer.py       The checker: sentiment, themes, moderation flags
├── seed.py           Demo data (python seed.py --reset to start over)
├── requirements.txt
├── templates/        Jinja2 pages
├── static/style.css  All styling
├── tests/            25 automated tests
└── instance/         Created on first run: feedback.db (SQLite) and secret.key
```

## Customising

- **Rating criteria**: edit `CRITERIA` in `app.py`, and the matching `r_...` columns in `SCHEMA`
  (delete `instance/feedback.db` afterwards so it is rebuilt).
- **Words the checker knows**: edit the `POSITIVE`, `NEGATIVE`, `ABUSIVE` and `THEMES` lists in `analyzer.py`.
- **Improvement tips**: `SUGGESTIONS` in `analyzer.py`.

## Notes and limits

- The sentiment checker is rule-based. It is fast, works offline and is easy to explain in a
  viva, but it will miss sarcasm and slang it has not been taught. Treat it as a first filter,
  not a judge; that is why flagged items go to a human.
- For a real deployment, run behind HTTPS with a production server such as `gunicorn app:app`,
  and set a strong `ADMIN_PASSWORD`.
- Averages based on fewer than 5 responses are marked with `*` on the dashboard.
