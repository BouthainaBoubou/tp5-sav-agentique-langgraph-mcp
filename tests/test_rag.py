# tests/test_rag.py
# Teste l'agent RAG seul, avant de le publier sur le serveur MCP.

from app.agent_rag import rag_multimodal

# Test 1 : question texte seulement
print("=== Test 1 : sans photo ===")
print(rag_multimodal("Que signifie le voyant d'alimentation qui clignote sur ma PX-200 ?"))

print()
# Test 2 : la question de l'exemple 1 de l'énoncé, avec la photo
print("=== Test 2 : exemple 1 avec img_px200_01 ===")
print(rag_multimodal(
    "Mon imprimante PX-200 affiche un voyant clignotant. Que signifie le pictogramme sur la photo jointe ?",
    "img_px200_01",
))