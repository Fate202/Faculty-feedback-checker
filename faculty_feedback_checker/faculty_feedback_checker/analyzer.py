"""
Feedback checker: the analysis engine.

Pure Python, no external libraries, so the project runs anywhere.
For every submitted feedback it works out:

  * sentiment   - a score from -1 (very negative) to +1 (very positive) and a label
  * themes      - what the student is talking about (pace, doubts, notes, ...)
  * flags       - reasons a human should look at the comment before it counts
                  (abusive language, gibberish, personal info, comment vs. rating mismatch)

Comments that are flagged go to the admin review queue instead of the
faculty reports.
"""
import math
import re

# --------------------------------------------------------------------------
# Sentiment lexicon (word -> weight, roughly -3 .. +3)
# --------------------------------------------------------------------------
POSITIVE = {
    "excellent": 3, "outstanding": 3, "amazing": 3, "fantastic": 3, "brilliant": 3,
    "superb": 3, "wonderful": 3, "best": 2.5, "great": 2.5, "awesome": 2.5,
    "inspiring": 2.5, "inspirational": 2.5, "perfect": 2.5, "love": 2.5, "loved": 2.5,
    "good": 2, "helpful": 2, "clear": 2, "clearly": 2, "understandable": 2,
    "engaging": 2, "interesting": 2, "friendly": 2, "supportive": 2, "patient": 2,
    "knowledgeable": 2, "organised": 2, "organized": 2, "structured": 1.5,
    "approachable": 2, "encouraging": 2, "motivating": 2, "motivated": 2,
    "enjoy": 2, "enjoyed": 2, "enjoyable": 2, "easy": 1.5, "simple": 1,
    "punctual": 2, "regular": 1, "prepared": 1.5, "detailed": 1.5, "thorough": 2,
    "practical": 1.5, "relevant": 1.5, "useful": 2, "valuable": 2, "fair": 1.5,
    "respectful": 2, "kind": 2, "polite": 2, "dedicated": 2, "passionate": 2,
    "creative": 1.5, "effective": 2, "improved": 1.5, "improve": 1, "learn": 1,
    "learned": 1.5, "learnt": 1.5, "understood": 1.5, "understand": 1,
    "recommend": 2, "recommended": 2, "satisfied": 2, "happy": 2, "thank": 1.5,
    "thanks": 1.5, "grateful": 2, "smooth": 1.5, "interactive": 2, "lively": 1.5,
    "explains": 1, "explained": 1, "well": 1, "nice": 1.5, "cool": 1, "handy": 1.5,
    "up-to-date": 1.5, "confident": 1.5, "genuine": 1.5, "sincere": 1.5,
}

NEGATIVE = {
    "terrible": -3, "horrible": -3, "awful": -3, "worst": -3, "pathetic": -3,
    "useless": -3, "hate": -2.5, "hated": -2.5, "bad": -2, "poor": -2,
    "boring": -2.5, "confusing": -2, "confused": -2, "confuse": -2, "unclear": -2,
    "rude": -2.5, "arrogant": -2.5, "rushed": -2, "rushing": -2, "slow": -1.5,
    "late": -1.5, "irregular": -2, "unprepared": -2, "disorganised": -2,
    "disorganized": -2, "unfair": -2.5, "biased": -2.5, "harsh": -2,
    "strict": -1, "dull": -2, "monotonous": -2, "sleepy": -2, "lazy": -2,
    "ignore": -2, "ignores": -2, "ignored": -2, "ignoring": -2, "difficult": -1.5,
    "hard": -1, "tough": -1, "struggle": -1.5, "struggled": -1.5, "struggling": -1.5,
    "waste": -2.5, "wasted": -2.5, "disappointed": -2.5, "disappointing": -2.5,
    "unhelpful": -2.5, "incomplete": -1.5, "outdated": -2, "repetitive": -1.5,
    "lacking": -1.5, "lacks": -1.5, "lack": -1.5, "missing": -1, "cancel": -1,
    "cancelled": -1.5, "canceled": -1.5, "skips": -1.5, "skipped": -1.5,
    "shouting": -2, "shouts": -2, "yells": -2, "insulting": -3, "insults": -3,
    "partial": -1.5, "favouritism": -2.5, "favoritism": -2.5, "complaint": -1.5,
    "problem": -1, "problems": -1, "issue": -1, "issues": -1, "never": -0.5,
    "worse": -2.5, "mess": -2, "messy": -2, "frustrating": -2.5, "annoying": -2.5,
    "unprofessional": -3, "careless": -2, "negligent": -2.5,
}

# multi-word phrases scored separately
PHRASES = {
    "waste of time": -2.5, "too fast": -1.8, "too slow": -1.5, "goes off topic": -1.5,
    "off topic": -1.2, "on time": 1.5, "up to date": 1.5, "well organised": 2,
    "well organized": 2, "clears doubts": 2, "clear our doubts": 2,
    "no doubt": 0.5, "does not explain": -2, "doesn't explain": -2,
    "reads from slides": -1.5, "reading slides": -1.5, "reads slides": -1.5,
    "real world": 1.5, "real life": 1.5, "hands on": 1.5, "hands-on": 1.5,
}

NEGATORS = {"not", "no", "never", "none", "cannot", "cant", "without", "hardly", "barely",
            "dont", "doesnt", "didnt", "wasnt", "isnt", "arent", "wont", "wouldnt", "couldnt"}
INTENSIFIERS = {"very": 1.4, "extremely": 1.6, "really": 1.3, "so": 1.2, "too": 1.2,
                "absolutely": 1.5, "highly": 1.4, "totally": 1.4, "super": 1.4}
DIMINISHERS = {"slightly": 0.6, "somewhat": 0.7, "bit": 0.7, "little": 0.7, "fairly": 0.8}

# --------------------------------------------------------------------------
# Themes: name -> word stems that signal it
# --------------------------------------------------------------------------
THEMES = {
    "Teaching pace": ["fast", "slow", "pace", "speed", "rush", "hurry"],
    "Clarity of explanation": ["explain", "clear", "unclear", "understand", "concept",
                               "confus", "example", "simple", "lucid"],
    "Doubts and questions": ["doubt", "question", "ask", "interact", "discussion",
                             "respon", "approach", "queries", "query"],
    "Punctuality and attendance": ["late", "punctual", "on time", "attendance", "cancel",
                                   "irregular", "bunk", "skip"],
    "Notes and study material": ["notes", "material", "ppt", "slides", "book", "reference",
                                 "resource", "handout", "pdf"],
    "Assignments and exams": ["assignment", "exam", "test", "marks", "grading", "grade",
                              "paper", "evaluat", "quiz", "internal", "deadline"],
    "Practicals and industry": ["practical", "lab", "project", "hands-on", "real-world",
                                "industry", "application", "placement", "internship"],
    "Behaviour and attitude": ["rude", "polite", "friendly", "respect", "kind", "behav",
                               "attitude", "strict", "patient", "shout", "supportive",
                               "helpful", "approachable"],
    "Subject knowledge": ["knowledge", "knowledgeable", "expert", "experience", "command",
                          "depth", "concepts"],
}

# --------------------------------------------------------------------------
# Moderation lists
# --------------------------------------------------------------------------
ABUSIVE = {
    "stupid", "idiot", "idiots", "fool", "dumb", "moron", "bastard", "crap", "shit",
    "fuck", "fucking", "fucker", "bitch", "asshole", "jerk", "loser", "scum", "trash",
    "chutiya", "madarchod", "bhenchod", "behenchod", "harami", "gandu", "kamina",
    "kutta", "kutte", "saala", "saale", "bakwas", "bewakoof", "nalayak",
}

KEYBOARD_RUNS = ("asdf", "qwer", "zxcv", "hjkl", "qazw", "wasd", "poiu", "lkjh")

EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
PHONE_RE = re.compile(r"(?<!\d)(?:\+?91[\s-]?)?[6-9]\d{9}(?!\d)")
REPEAT_CHAR_RE = re.compile(r"([a-z])\1{3,}")


def tokenize(text):
    text = text.lower().replace("’", "'")
    tokens = re.findall(r"[a-z][a-z'\-]*", text)
    # normalise n't contractions: "doesn't" -> "doesnt"
    return [t.replace("'", "") for t in tokens]


def _sentiment(text, tokens):
    total = 0.0

    lowered = " " + " ".join(tokens) + " "
    for phrase, weight in PHRASES.items():
        p = phrase.replace("'", "").replace("-", " ")
        hay = lowered.replace("-", " ")
        total += weight * hay.count(" " + p + " ")

    for i, tok in enumerate(tokens):
        weight = POSITIVE.get(tok) or NEGATIVE.get(tok)
        if not weight:
            continue
        window = tokens[max(0, i - 3):i]
        if any(w in NEGATORS or w.endswith("nt") for w in window):
            weight = -weight * 0.75
        prev = tokens[i - 1] if i else ""
        if prev in INTENSIFIERS:
            weight *= INTENSIFIERS[prev]
        elif prev in DIMINISHERS:
            weight *= DIMINISHERS[prev]
        total += weight

    exclaims = min(text.count("!"), 3)
    if total:
        total += math.copysign(0.3 * exclaims, total)

    score = total / math.sqrt(total * total + 15)
    return round(score, 3)


def label_for(score):
    if score >= 0.2:
        return "positive"
    if score <= -0.2:
        return "negative"
    return "neutral"


def _themes(tokens, text):
    lowered = text.lower()
    found = []
    for name, stems in THEMES.items():
        for stem in stems:
            if " " in stem or "-" in stem:
                hit = stem in lowered
            else:
                hit = any(t.startswith(stem) for t in tokens)
            if hit:
                found.append(name)
                break
    return found


def _is_gibberish(tokens, text):
    if REPEAT_CHAR_RE.search(text.lower()):
        return True
    if any(run in text.lower() for run in KEYBOARD_RUNS):
        return True
    words = [t for t in tokens if len(t) >= 4]
    if not words:
        return False
    vowelless = [w for w in words if not re.search(r"[aeiouy]", w)]
    return len(vowelless) / len(words) >= 0.5


def analyze(comment, avg_rating):
    """Analyse one feedback. Returns dict(score, label, themes, flags)."""
    comment = (comment or "").strip()
    if not comment:
        return {"score": None, "label": "none", "themes": [], "flags": []}

    tokens = tokenize(comment)
    score = _sentiment(comment, tokens)
    label = label_for(score)
    flags = []

    if any(t in ABUSIVE for t in tokens):
        flags.append("Abusive or insulting language")
    if EMAIL_RE.search(comment) or PHONE_RE.search(comment):
        flags.append("Contains personal contact details")
    if _is_gibberish(tokens, comment):
        flags.append("Looks like random typing")
    if len(tokens) >= 6 and len(set(tokens)) / len(tokens) < 0.4:
        flags.append("Repeated words")
    if avg_rating is not None:
        if avg_rating >= 4.0 and score <= -0.4:
            flags.append("Comment is negative but ratings are high")
        elif avg_rating <= 2.0 and score >= 0.4:
            flags.append("Comment is positive but ratings are low")

    return {"score": score, "label": label, "themes": _themes(tokens, comment), "flags": flags}


# --------------------------------------------------------------------------
# Improvement suggestions shown on each faculty report
# --------------------------------------------------------------------------
SUGGESTIONS = {
    "clarity": "Use more worked examples and pause to check understanding before moving on.",
    "knowledge": "Share reference reading and connect topics to current industry practice.",
    "punctuality": "Start and end lectures on schedule and inform students early about changes.",
    "interaction": "Leave time for doubts in every session and invite questions from quieter students.",
    "syllabus": "Share a weekly plan so students can see how the syllabus is being covered.",
    "fairness": "Publish marking schemes and return assignments with feedback on time.",
}
