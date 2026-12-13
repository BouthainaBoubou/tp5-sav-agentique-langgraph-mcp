# tests/test_mcp.py
# Teste le serveur MCP comme un client : connexion, liste des outils, appel de rag_multimodal.

import asyncio

from langchain_mcp_adapters.client import MultiServerMCPClient

from app.config import MCP_URL


async def main():
    # Client MCP : un serveur nommé "documentation", joint en Streamable HTTP
    client = MultiServerMCPClient({
        "documentation": {"transport": "streamable_http", "url": MCP_URL},
    })

    # 1) Quels outils le serveur publie-t-il ?
    outils = await client.get_tools()
    print("Outils publiés :", [outil.name for outil in outils])

    # 2) Appel de l'outil distant, avec un cas qui est bien dans le manuel (page 21)
    rag = outils[0]
    reponse = await rag.ainvoke({"question": "Le voyant papier de ma PX-200 clignote, que faire ?", "image_ref": ""})
    print(reponse)


asyncio.run(main())  # les clients MCP sont asynchrones