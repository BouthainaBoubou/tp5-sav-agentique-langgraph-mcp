# Vérifie que le manuel PDF s'ouvre bien et qu'il contient la partie sur les voyants.

import pymupdf
from app.config import MANUELS_DIR


CHEMIN = MANUELS_DIR / "epson_l3250_guide.pdf" 

# Ouvrir le PDF
doc = pymupdf.open(CHEMIN)
print("Nombre de pages :", doc.page_count)

# Compter toutes les images du PDF (ce sont les figures qu'on mettra dans ChromaDB)
nb_images = sum(len(page.get_images()) for page in doc)
print("Nombre d'images :", nb_images)

# Chercher les pages qui expliquent les voyants
for page in doc:
    if "Checking Lights and Printer Status" in page.get_text():
        print("Section voyants trouvée à la page", page.number + 1)