# Service après-vente agentique — LangGraph, RAG multimodal et MCP


Un système multi-agents traite deux types de demandes d'un service après-vente :
le **dépannage** d'une imprimante (question + photo facultative) et la **vérification de garantie** (numéro de série).

## Architecture

```mermaid
flowchart TD
    START([START : question + photo]) --> ORCH[Orchestrateur LangGraph]
    ORCH -->|catégorie documentation| DOC[agent_documentaire]
    ORCH -->|catégorie garantie| GAR[agent_garantie]
    DOC -->|réponse| ORCH
    GAR -->|réponse| ORCH
    ORCH -->|réponse finale| FIN([END])

    DOC -.->|client MCP, Streamable HTTP| MCP[Serveur MCP : outil rag_multimodal]
    MCP --> RAG[Agent RAG multimodal]
    RAG -->|passages + figures| CHROMA[(ChromaDB)]

    GAR -.->|outil local| CG[consulter_garantie]
    CG --> DB[(garanties.db en lecture seule)]

    PDF[Manuel PDF Epson L3250] --> ING[Ingestion]
    ING -->|texte + descriptions d'images, embeddings bge-m3| CHROMA
```

| Composant | Rôle |
|---|---|
| Orchestrateur | Classe la demande dans **une seule** catégorie, choisit l'agent, termine dès qu'une réponse finale existe |
| `agent_documentaire` | Appelle l'outil distant `rag_multimodal` via un client MCP |
| Serveur MCP | Publie `rag_multimodal` en Streamable HTTP (`http://127.0.0.1:8000/mcp`) |
| Agent RAG | Décrit la photo, cherche des passages et des figures dans le manuel, rédige une réponse sourcée |
| `agent_garantie` | Appelle l'outil local `consulter_garantie` |
| `consulter_garantie` | Lit le registre SQLite en lecture seule et calcule la fin de garantie |

## Technologies

- **LangGraph** : orchestrateur (graphe d'états)
- **LangChain** (`create_agent`) : les agents
- **MCP** (`FastMCP`, `langchain-mcp-adapters`) : serveur et client de l'outil distant
- **Ollama** : modèles locaux, `qwen3-vl` 4B (texte + images) et `bge-m3` (embeddings multilingues)
- **ChromaDB** : base vectorielle
- **PyMuPDF** : lecture du PDF, extraction des figures et captures de pages
- **SQLite** : registre des garanties
- **uv** : gestion de l'environnement Python

## Structure du projet

```
tp5/
├── app/
│   ├── config.py              # tous les réglages (modèles, dossiers, adresse MCP)
│   ├── base_vecteurs.py       # ouverture de la collection ChromaDB
│   ├── ingestion.py           # PDF -> texte + images décrites -> ChromaDB
│   ├── redecrire_captures.py  # tentative avec qwen3-vl:8b (abandonnée, voir compte rendu)
│   ├── agent_rag.py           # agent RAG multimodal (réponse sourcée)
│   ├── serveur_mcp.py         # serveur MCP qui publie rag_multimodal
│   ├── agent_documentaire.py  # agent qui appelle rag_multimodal via le client MCP
│   ├── creer_registre.py      # création du registre des garanties
│   ├── agent_garantie.py      # agent + outil local consulter_garantie
│   └── orchestrateur.py       # graphe LangGraph
├── tests/                     # un test par étape (test_orchestrateur.py = test final)
├── data/
│   ├── manuels/               # epson_l3250_guide.pdf
│   ├── images/                # img_px200_01.jpg (photo du client)
│   ├── figures/               # images extraites du PDF
│   └── garanties.db           # registre (créé par creer_registre.py)
├── chroma_db/                 # base vectorielle (créée par ingestion.py)
└── docs/
    └── compte_rendu.md
```

## Installation

Prérequis : Python 3.12, [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com).

```bash
# 1. Dépendances Python
uv sync

# 2. Modèles Ollama
ollama pull qwen3-vl:4b
ollama pull bge-m3
ollama create qwen3-vl-16k -f Modelfile   # qwen3-vl 4B avec un contexte de 16 384 tokens
```

Contenu du fichier `Modelfile` :
```
FROM qwen3-vl:4b
PARAMETER num_ctx 16384
```

```bash
# 3. Manuel : télécharger le guide d'utilisation de l'Epson L3250 sur le site d'assistance Epson
#    et l'enregistrer sous data/manuels/epson_l3250_guide.pdf

# 4. Remplir la base vectorielle (une seule fois, 10 à 17 minutes)
uv run python -m app.ingestion

# 5. Créer le registre des garanties
uv run python -m app.creer_registre
```

## Lancer la démonstration

Terminal 1, le serveur MCP (attendre `Uvicorn running`) :
```bash
uv run python -m app.serveur_mcp
```

Terminal 2, les deux exemples de l'énoncé :
```bash
uv run python -m tests.test_orchestrateur
```

## Résultats

| Exemple | Catégorie attendue | Agent attendu | Résultat |
|---|---|---|---|
| 1. « Mon imprimante PX-200 affiche un voyant clignotant… » + `img_px200_01` | documentation | agent_documentaire | ✅ OK, réponse sourcée (pages du manuel) |
| 2. « Est-ce que mon imprimante est encore sous garantie ? … PX200-0042 » | garantie | agent_garantie | ✅ OK, sous garantie jusqu'au 15/06/2027 |

## Remarques sur les données

- **Manuel** : guide d'utilisation officiel de l'**Epson L3250**. Dans ce projet, « PX-200 » (le nom utilisé dans l'énoncé) est le nom interne de cette imprimante.
- **Photo** : gros plan réel du panneau de commande de l'Epson L3250.
- **Registre des garanties** : jeu de démonstration (4 appareils), car aucun registre réel de numéros de série n'est public.

Choix techniques, difficultés et limites : voir [docs/compte_rendu.md](docs/compte_rendu.md).

## Auteur

Bouthaina Bouargane — EMSI Casablanca, 5e année IADATA.