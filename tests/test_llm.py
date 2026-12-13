# Test rapide avant de construire les agents :
# 1) Ollama répond-il ?  2) Les embeddings marchent-ils ?
# 3) Le modèle sait-il appeler un outil ? (indispensable pour les agents)

from langchain_core.tools import tool
from langchain_ollama import ChatOllama, OllamaEmbeddings

from app.config import LLM_MODEL, EMBED_MODEL, OLLAMA_URL


# Un faux outil, seulement pour voir si le modèle pense à l'appeler
@tool
def consulter_garantie(numero_serie: str) -> str:
    """Donne l'état de la garantie d'un appareil à partir de son numéro de série."""
    return f"Garantie de {numero_serie} : valide (test)"


def main():
    # 1) Test du chat : on pose une question simple
    llm = ChatOllama(model=LLM_MODEL, base_url=OLLAMA_URL, temperature=0)
    reponse = llm.invoke("Réponds en une phrase : à quoi sert un service après-vente ?")
    print("1) Chat :", reponse.content)

    # 2) Test des embeddings : un texte devient une liste de nombres
    emb = OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_URL)
    vecteur = emb.embed_query("voyant clignotant imprimante")
    print("2) Embedding : vecteur de taille", len(vecteur))

    # 3) Test de l'appel d'outil : on donne l'outil au modèle
    #    et on regarde s'il décide de l'appeler avec le bon numéro
    llm_outils = llm.bind_tools([consulter_garantie])
    reponse = llm_outils.invoke("Mon imprimante PX200-0042 est-elle encore sous garantie ?")
    print("3) Appel d'outil :", reponse.tool_calls)


if __name__ == "__main__":
    main()
