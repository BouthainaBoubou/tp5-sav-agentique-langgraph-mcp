# Diagnostic avant l'ingestion des images :
# 1) quelles images uniques contient le PDF, et de quelle taille ?
# 2) comment les icônes des voyants sont-elles codées sur la page 22 ?

import pymupdf

from app.config import MANUELS_DIR

doc = pymupdf.open(MANUELS_DIR / "epson_l3250_guide.pdf")

# 1) Images uniques : une même image (même xref) peut revenir sur plusieurs pages
vues = {}  # xref -> (page où on la voit en premier, nombre d'apparitions, largeur, hauteur)
for page in doc:
    for img in page.get_images(full=True):
        xref, largeur, hauteur = img[0], img[2], img[3]
        if xref in vues:
            p, n, l, h = vues[xref]
            vues[xref] = (p, n + 1, l, h)  # on compte une apparition de plus
        else:
            vues[xref] = (page.number + 1, 1, largeur, hauteur)

print("Images uniques :", len(vues))
for xref, (p, n, l, h) in sorted(vues.items(), key=lambda x: x[1][0]):
    print(f"  page {p:3d} | {l:4d}x{h:<4d} px | utilisée {n} fois")

# 2) Polices de la page 22 (le tableau des voyants).
#    Une police de symboles expliquerait les lettres "H" et "b" à la place des icônes.
print("\nPolices de la page 22 :")
for police in doc[21].get_fonts():  # doc[21] = page 22 (Python compte à partir de 0)
    print("  ", police[3])

# 3) Nombre de dessins vectoriels sur la page 22 (icônes dessinées en traits ?)
print("\nDessins vectoriels page 22 :", len(doc[21].get_drawings()))