"""Independent keyword-based main-topic classification for feedback text."""
import re


TOPIC_TERMS = {
    "Teaching Method": ("teach*", "teaching method", "teaching style", "lecture*", "slide*",
                        "board", "demonstration", "demo", "method*"),
    "Communication": ("communicat*", "inform*", "announcement*", "instruction*", "message*",
                      "announce*"),
    "Explanation/Clarity": ("explain*", "clear*", "unclear", "confus*", "understand*",
                            "concept*", "example*", "clarity"),
    "Punctuality": ("punctual*", "late", "on time", "attendance", "absent", "cancel*"),
    "Syllabus Completion": ("syllabus", "curricul*", "portion", "coverage", "complet*",
                            "schedule", "finish*"),
    "Doubt Solving": ("doubt*", "quer*", "solv*", "answer*", "clarify doubts"),
    "Classroom Interaction": ("interact*", "discuss*", "particip*", "engag*", "involv*",
                              "questions in class"),
    "Assignments/Practical Work": ("assign*", "practical*", "lab*", "project*", "homework",
                                   "exam*", "assess*", "grad*", "mark*", "experiment*"),
}


def detect_topic(text):
    """Return one main topic and the matched phrases that support it."""
    normalized = re.sub(r"[^a-z0-9\s]", " ", (text or "").lower())
    normalized = re.sub(r"\s+", " ", normalized).strip()
    scores = {}
    for topic, terms in TOPIC_TERMS.items():
        matches = []
        for term in terms:
            normalized_term = term.lower()
            if normalized_term.endswith("*"):
                hit = re.search(r"\b" + re.escape(normalized_term[:-1]) + r"\w*\b", normalized)
            else:
                hit = re.search(r"\b" + re.escape(normalized_term) + r"\b", normalized)
            if hit:
                matches.append(hit.group(0))
        if matches:
            scores[topic] = matches
    if not scores:
        return {"topic": "Other", "evidence": []}
    topic = max(scores, key=lambda name: (len(scores[name]), -list(TOPIC_TERMS).index(name)))
    return {"topic": topic, "evidence": scores[topic]}