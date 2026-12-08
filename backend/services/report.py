import io
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen.canvas import Canvas

def build_pdf(analysis, detections, annotated_path):
    stream = io.BytesIO(); pdf = Canvas(stream, pagesize=A4); width, height = A4
    pdf.setTitle("RoadGuard AI Analysis Report"); pdf.setFont("Helvetica-Bold", 20); pdf.drawString(48, height-55, "RoadGuard AI — Inspection Report")
    pdf.setFont("Helvetica", 10); y = height-85
    for text in (f"File: {analysis['original_filename']}", f"Analysed: {analysis['created_at']}", f"Total detected damage: {analysis['total_detections']}"):
        pdf.drawString(48, y, text); y -= 18
    pdf.setFont("Helvetica-Bold", 12); pdf.drawString(48,y-10,"Detections"); y -= 30; pdf.setFont("Helvetica",10)
    for d in detections:
        pdf.drawString(48,y,f"{d['category']} — {d['confidence']:.1%}  |  ({d['x1']}, {d['y1']}) to ({d['x2']}, {d['y2']})"); y -= 16
        if y < 70: pdf.showPage(); y = height-55
    if annotated_path and annotated_path.is_file():
        if y < 270: pdf.showPage(); y = height-55
        pdf.setFont("Helvetica-Bold",12); pdf.drawString(48,y,"Annotated image");
        try: pdf.drawImage(str(annotated_path),48,y-250,width=width-96,height=230,preserveAspectRatio=True,anchor="c")
        except Exception: pass
    pdf.save(); stream.seek(0); return stream
