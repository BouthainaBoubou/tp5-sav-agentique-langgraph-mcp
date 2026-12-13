# tests/test_documentaire.py
# Teste l'agent documentaire avec l'exemple 1 de l'énoncé (le serveur MCP doit être lancé).

import asyncio

from app.agent_documentaire import repondre_documentation

reponse = asyncio.run(repondre_documentation(
    "Mon imprimante PX-200 affiche un voyant clignotant. Que signifie le pictogramme sur la photo jointe ?",
    "img_px200_01",
))
print(reponse)