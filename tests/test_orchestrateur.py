# tests/test_orchestrateur.py
# Lance les 2 exemples de l'énoncé et compare la catégorie et l'agent obtenus aux attendus.
# Le serveur MCP doit être lancé (pour l'exemple 1).

import asyncio

from app.orchestrateur import graphe, traiter_demande

EXEMPLES = [
    {
        "nom": "Exemple 1 - Assistance documentaire",
        "question": "Mon imprimante PX-200 affiche un voyant clignotant. "
                    "Que signifie le pictogramme sur la photo jointe ?",
        "image_ref": "img_px200_01",
        "categorie_attendue": "documentation",
        "agent_attendu": "agent_documentaire",
    },
    {
        "nom": "Exemple 2 - Vérification de garantie",
        "question": "Est-ce que mon imprimante est encore sous garantie ? Son numéro de série est PX200-0042.",
        "image_ref": None,
        "categorie_attendue": "garantie",
        "agent_attendu": "agent_garantie",
    },
]


async def main():
    # Schéma du graphe en Mermaid (à coller sur mermaid.live pour le compte rendu)
    print(graphe.get_graph().draw_mermaid())

    for exemple in EXEMPLES:
        print("=" * 70)
        print(exemple["nom"])
        etat = await traiter_demande(exemple["question"], exemple["image_ref"])

        ok = (etat["categorie"] == exemple["categorie_attendue"]
              and etat["agent"] == exemple["agent_attendu"])
        print("Catégorie :", etat["categorie"], "| Agent :", etat["agent"], "|", "OK" if ok else "ÉCART")
        print("Chemin suivi :")
        for etape in etat["trace"]:
            print("   ", etape)
        print("Réponse finale :")
        print(etat["reponse_finale"])


asyncio.run(main())