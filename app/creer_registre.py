# app/creer_registre.py
# Crée le registre des garanties (SQLite). À lancer UNE fois.
# C'est le seul script qui écrit dans ce fichier : l'agent garantie, lui, l'ouvre en lecture seule.
# Données de démonstration : aucun registre réel de numéros de série n'est public.

import sqlite3

from app.config import GARANTIE_DB

# (numéro de série, modèle, date d'achat AAAA-MM-JJ, durée de garantie en mois)
APPAREILS = [
    ("PX200-0042", "Epson L3250 (réf. PX-200)", "2025-06-15", 24),  # exemple 2 de l'énoncé : encore garanti
    ("PX200-0017", "Epson L3250 (réf. PX-200)", "2023-03-10", 24),  # garantie expirée
    ("PX200-0105", "Epson L3250 (réf. PX-200)", "2026-01-20", 12),  # garanti, achat récent
    ("PX200-0230", "Epson L3250 (réf. PX-200)", "2024-12-01", 24),  # expire bientôt
]


def main():
    GARANTIE_DB.parent.mkdir(parents=True, exist_ok=True)  # dossier data/ s'il manque
    connexion = sqlite3.connect(GARANTIE_DB)
    # On repart de zéro si le script est relancé
    connexion.execute("DROP TABLE IF EXISTS garanties")
    connexion.execute(
        "CREATE TABLE garanties ("
        "numero_serie TEXT PRIMARY KEY, modele TEXT, date_achat TEXT, duree_mois INTEGER)"
    )
    connexion.executemany("INSERT INTO garanties VALUES (?, ?, ?, ?)", APPAREILS)
    connexion.commit()
    connexion.close()
    print(f"Registre créé : {len(APPAREILS)} appareils dans {GARANTIE_DB.name}")


if __name__ == "__main__":
    main()