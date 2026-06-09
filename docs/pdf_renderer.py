import fitz  # PyMuPDF
import os

pdf_path = "e:/middleout-lattice/docs/lattice_patent_spec.pdf"
output_dir = "e:/middleout-lattice/docs/renders"
os.makedirs(output_dir, exist_ok=True)

doc = fitz.open(pdf_path)
for page_num in range(len(doc)):
    page = doc.load_page(page_num)
    pix = page.get_pixmap(dpi=150)  # Render at 150 DPI for clear text
    output_path = os.path.join(output_dir, f"page_{page_num+1}.png")
    pix.save(output_path)
    print(f"Saved: {output_path}")
