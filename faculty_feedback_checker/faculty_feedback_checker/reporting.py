"""PDF rendering for anonymized faculty feedback reports."""
from html import escape
from io import BytesIO

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)


def build_pdf_report(data):
    """Build a downloadable report from already-aggregated, identity-free data."""
    output = BytesIO()
    document = SimpleDocTemplate(
        output, pagesize=letter, rightMargin=0.65 * inch, leftMargin=0.65 * inch,
        topMargin=0.65 * inch, bottomMargin=0.65 * inch)
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="ReportTitle", parent=styles["Title"],
                              textColor=colors.HexColor("#163a45"), alignment=TA_LEFT,
                              spaceAfter=8))
    styles.add(ParagraphStyle(name="Section", parent=styles["Heading2"],
                              textColor=colors.HexColor("#176b61"), spaceBefore=12,
                              spaceAfter=6))
    styles.add(ParagraphStyle(name="BodySmall", parent=styles["BodyText"],
                              fontSize=9, leading=13))

    def table(rows, widths=None):
        result = Table(rows, colWidths=widths, repeatRows=1, hAlign="LEFT")
        result.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e7f1ef")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#163a45")),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#d7e1e2")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1),
             [colors.white, colors.HexColor("#f7faf9")]),
            ("FONTSIZE", (0, 0), (-1, -1), 8.5),
            ("LEFTPADDING", (0, 0), (-1, -1), 7),
            ("RIGHTPADDING", (0, 0), (-1, -1), 7),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ]))
        return result

    faculty = data["faculty"]
    story = [
        Paragraph("Faculty Feedback Analysis", styles["ReportTitle"]),
        Paragraph(f"{escape(faculty['name'])} &nbsp;|&nbsp; {escape(faculty['subject'])} &nbsp;|&nbsp; {escape(data['cycle'])}", styles["BodyText"]),
        Paragraph(f"Department: {escape(faculty['department'])} &nbsp;&nbsp; Responses: {data['response_count']} &nbsp;&nbsp; Generated: {escape(data['generated_at'])}", styles["BodySmall"]),
        Spacer(1, 10),
        Paragraph("Sentiment distribution", styles["Section"]),
        table([["Sentiment", "Responses", "Share"]] + [
            [label.title(), str(count), f"{(100 * count / data['response_count']):.1f}%" if data["response_count"] else "0.0%"]
            for label, count in data["sentiment_counts"].items()
        ]),
        Paragraph("Topic distribution", styles["Section"]),
        table([["Topic", "Responses"]] + [[escape(topic), str(count)] for topic, count in data["topic_counts"]]),
        Paragraph("Topic-wise sentiment", styles["Section"]),
        table([["Topic", "Positive", "Neutral", "Negative"]] + [
            [escape(topic), str(counts.get("positive", 0)), str(counts.get("neutral", 0)), str(counts.get("negative", 0))]
            for topic, counts in data["topic_sentiment"]
        ]),
    ]

    story.append(Paragraph("Recurring concerns and evidence-based suggestions", styles["Section"]))
    if data["suggestions"]:
        for item in data["suggestions"]:
            story.append(Paragraph(f"<b>{escape(item['topic'])}</b> &nbsp;|&nbsp; {escape(item['observation'])}", styles["BodySmall"]))
            story.append(Paragraph(f"Suggestion: {escape(item['suggestion'])}", styles["BodySmall"]))
            story.append(Spacer(1, 5))
    else:
        story.append(Paragraph("No topic has at least two negative feedback comments in this report scope.", styles["BodySmall"]))

    story.extend([
        Paragraph("Model information", styles["Section"]),
        Paragraph(escape(data["model_info"]), styles["BodySmall"]),
        Spacer(1, 8),
        Paragraph("Feedback is anonymized in this report. Model labels are estimates and should be interpreted alongside the original comments and response counts.", styles["BodySmall"]),
    ])
    document.build(story)
    return output.getvalue()