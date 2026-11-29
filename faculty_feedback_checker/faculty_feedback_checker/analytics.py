"""Evidence-only aggregate insights for dashboard and report surfaces."""
import json
from collections import Counter, defaultdict


TOPIC_SUGGESTIONS = {
    "Teaching Method": "Consider varying the teaching format and checking whether the chosen approach supports different learning needs.",
    "Communication": "Consider sharing course updates and expectations through a consistent, timely channel.",
    "Explanation/Clarity": "Consider adding worked examples and short understanding checks before moving to the next concept.",
    "Punctuality": "Consider communicating schedule changes early and keeping sessions on the published timetable.",
    "Syllabus Completion": "Consider sharing a progress plan and reviewing coverage regularly with the class.",
    "Doubt Solving": "Consider reserving time for questions and making a clear route for unresolved doubts.",
    "Classroom Interaction": "Consider adding structured opportunities for students to contribute during class.",
    "Assignments/Practical Work": "Consider clarifying task expectations and connecting practical work to course outcomes.",
}


def evidence_suggestions(rows, minimum_negative=2):
    """Recommend only when multiple real feedback items share a negative topic."""
    grouped = defaultdict(list)
    for row in rows:
        if row["sentiment_label"] != "negative" or not row["comment"]:
            continue
        topic = row["topic"] or "Other"
        if topic in TOPIC_SUGGESTIONS:
            grouped[topic].append(row)

    suggestions = []
    for topic, items in sorted(grouped.items(), key=lambda pair: (-len(pair[1]), pair[0])):
        if len(items) < minimum_negative:
            continue
        terms = Counter()
        for item in items:
            try:
                terms.update(json.loads(item["topic_evidence"] or "[]"))
            except (TypeError, ValueError):
                continue
        observed = [term for term, _ in terms.most_common(4)]
        observation = (f"{len(items)} feedback comments tagged {topic} were classified as negative.")
        if observed:
            observation += " Recurring detected terms: " + ", ".join(observed) + "."
        suggestions.append({
            "topic": topic,
            "negative_count": len(items),
            "observation": observation,
            "suggestion": TOPIC_SUGGESTIONS[topic],
            "evidence_terms": observed,
        })
    return suggestions