# tests/test_garantie.py
# Teste l'outil consulter_garantie, la lecture seule, puis l'agent garantie avec l'exemple 2.

import sqlite3

from app.agent_garantie import consulter_garantie, ouvrir_registre_lecture_seule, repondre_garantie

# 1) L'outil seul, sur trois cas : garanti, expiré, inconnu
print("=== 1) Outil seul ===")
for numero in ["PX200-0042", "PX200-0017", "PX200-9999"]:
    print(consulter_garantie.invoke({"numero_serie": numero}))

# 2) Preuve de la lecture seule : une écriture doit être refusée
print()
print("=== 2) Tentative d'écriture ===")
connexion = ouvrir_registre_lecture_seule()
try:
    connexion.execute("DELETE FROM garanties")
    print("PROBLÈME : l'écriture a été acceptée")
except sqlite3.OperationalError as erreur:
    print("Écriture refusée, comme prévu :", erreur)
finally:
    connexion.close()

# 3) L'agent garantie avec la question de l'exemple 2 de l'énoncé
print()
print("=== 3) Agent garantie, exemple 2 ===")
print(repondre_garantie(
    "Est-ce que mon imprimante est encore sous garantie ? Son numéro de série est PX200-0042."
))