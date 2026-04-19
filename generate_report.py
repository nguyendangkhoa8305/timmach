"""
Generate PDF Report for Heart Disease ML Project
"""

from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, PageBreak
from reportlab.lib.units import inch
import os

def generate_pdf_report():
    """
    Generate a comprehensive PDF report with text and images
    """
    # File paths
    report_dir = 'reports'
    figures_dir = os.path.join(report_dir, 'figures')
    summary_file = os.path.join(report_dir, 'summary.txt')
    output_pdf = os.path.join(report_dir, 'heart_disease_ml_report.pdf')

    # Create PDF document
    doc = SimpleDocTemplate(output_pdf, pagesize=letter)
    styles = getSampleStyleSheet()
    story = []

    # Title
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=24,
        spaceAfter=30,
        alignment=1  # Center
    )
    story.append(Paragraph("Heart Disease Prediction ML Project Report", title_style))
    story.append(Spacer(1, 12))

    # Read and add summary text
    if os.path.exists(summary_file):
        with open(summary_file, 'r', encoding='utf-8') as f:
            summary_text = f.read()

        # Split into paragraphs and add
        paragraphs = summary_text.split('\n\n')
        for para in paragraphs:
            if para.strip():
                story.append(Paragraph(para.replace('\n', '<br/>'), styles['Normal']))
                story.append(Spacer(1, 12))

    story.append(PageBreak())

    # Add images
    image_files = [
        'correlation_heatmap.png',
        'numerical_histograms.png',
        'categorical_distributions.png',
        'target_distribution.png',
        'feature_vs_target.png',
        'metrics_comparison.png',
        'roc_curves_comparison.png',
        'confusion_matrix_random_forest.png',  # Best model confusion matrix
        'roc_curve_random_forest.png'  # Best model ROC
    ]

    for img_file in image_files:
        img_path = os.path.join(figures_dir, img_file)
        if os.path.exists(img_path):
            # Add image title
            img_title = img_file.replace('_', ' ').replace('.png', '').title()
            story.append(Paragraph(f"<b>{img_title}</b>", styles['Heading2']))
            story.append(Spacer(1, 6))

            # Add image (resize to fit page)
            img = Image(img_path, width=6*inch, height=4*inch)
            story.append(img)
            story.append(Spacer(1, 12))

            # Page break after major images
            if img_file in ['correlation_heatmap.png', 'metrics_comparison.png']:
                story.append(PageBreak())

    # Build PDF
    doc.build(story)
    print(f"PDF report generated: {output_pdf}")

if __name__ == "__main__":
    generate_pdf_report()