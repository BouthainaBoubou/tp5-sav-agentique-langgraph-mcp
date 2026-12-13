# Pose une question en français et affiche les 3 passages les plus proches du manuel.

from app.base_vecteurs import get_collection

collection = get_collection()
question = "Que signifie le voyant d'alimentation qui clignote ?"

# Chroma transforme la question en vecteur (bge-m3) et cherche les plus proches
resultats = collection.query(query_texts=[question], n_results=3)

# Afficher chaque passage avec sa page et sa distance (plus petit = plus proche)
for doc, meta, dist in zip(resultats["documents"][0], resultats["metadatas"][0], resultats["distances"][0]):
    print(f"--- page {meta['page']} | distance {dist:.3f}")
    print(doc[:300], "\n")
