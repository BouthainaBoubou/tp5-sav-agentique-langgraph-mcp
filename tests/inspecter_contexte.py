# tests/inspecter_contexte.py
# Diagnostic : affiche EXACTEMENT ce que la base contient sur les voyants (pages 21 et 22),
# pour savoir si la bonne réponse ("power light flashing = printer busy") est dans la base.

from app.base_vecteurs import get_collection

collection = get_collection()

# 1) Descriptions des captures de tableaux de voyants (faites par qwen3-vl à l'étape 4)
for page in (21, 22):
    resultat = collection.get(ids=[f"epson_l3250_guide_page{page}_image"])
    print(f"===== CAPTURE page {page} =====")
    if resultat["documents"]:
        print(resultat["documents"][0])
    else:
        print("absente de la base")
    print()

# 2) Morceaux de TEXTE de la page 21
resultat = collection.get(where={"$and": [{"type": "texte"}, {"page": 21}]})
for doc in resultat["documents"]:
    print("===== TEXTE page 21 =====")
    print(doc)
    print()