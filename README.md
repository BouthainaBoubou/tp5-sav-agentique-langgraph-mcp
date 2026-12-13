# Service après-vente agentique — LangGraph, RAG multimodal et MCP


Un système multi-agents traite deux types de demandes d'un service après-vente :
- le **dépannage** d'une imprimante, à partir d'une question et éventuellement d'une photo du panneau de commande ;
- la **vérification de garantie**, à partir d'un numéro de série.

## Architecture

![Architecture du SAV agentique](docs/captures/architecture.png)

| Composant | Rôle |
|---|---|
| Orchestrateur LangGraph | Classe la demande dans **une seule** catégorie, choisit l'agent, termine dès qu'une réponse finale existe |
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
│   └── images/                # img_px200_01.jpg (photo du client)
└── docs/
    ├── compte_rendu.md        # compte rendu détaillé du TP
    └── captures/              # schéma d'architecture et sorties des tests
```

Ces fichiers ne sont pas dans le dépôt, car ils sont recréés pendant l'installation :
`data/manuels/` (le manuel PDF), `data/figures/` (les images extraites), `data/garanties.db` (le registre) et `chroma_db/` (la base vectorielle).

## Installation

Prérequis : Windows avec PowerShell, Python 3.12, [uv](https://docs.astral.sh/uv/) et [Ollama](https://ollama.com).
Toutes les commandes se lancent à la racine du projet (`tp5`).

**Étape 1 — Installer les dépendances Python**
```powershell
uv sync
```

**Étape 2 — Télécharger les modèles Ollama**
```powershell
ollama pull qwen3-vl:4b
ollama pull bge-m3
```

**Étape 3 — Créer le modèle `qwen3-vl-16k`** (qwen3-vl 4B avec un contexte de 16 384 tokens)
```powershell
Set-Content -Path Modelfile -Value "FROM qwen3-vl:4b`nPARAMETER num_ctx 16384"
ollama create qwen3-vl-16k -f Modelfile
```

**Étape 4 — Ajouter le manuel de l'imprimante**
Télécharger le **User's Guide (v3.0)** de l'Epson L3250 sur la page d'assistance Epson
(https://www.epson.eu/en_EU/support/sc/epson-l3250/s/s2058, rubrique *Manuals & Documentation*),
puis l'enregistrer sous ce nom exact :
```
data/manuels/epson_l3250_guide.pdf
```

**Étape 5 — Remplir la base vectorielle** (une seule fois, 10 à 17 minutes)
```powershell
uv run python -m app.ingestion
```

**Étape 6 — Créer le registre des garanties**
```powershell
uv run python -m app.creer_registre
```

## Lancer la démonstration

Il faut deux terminaux, et l'ordre est important.

**Terminal 1 — démarrer le serveur MCP**, puis attendre la ligne `Uvicorn running` :
```powershell
uv run python -m app.serveur_mcp
```

**Terminal 2 — lancer les deux exemples de l'énoncé :**
```powershell
uv run python -m tests.test_orchestrateur
```

Si le terminal 2 affiche `ConnectError`, c'est que le serveur MCP n'est pas démarré.

## Résultats

| Exemple | Catégorie attendue | Agent attendu | Résultat |
|---|---|---|---|
| 1. « Mon imprimante PX-200 affiche un voyant clignotant… » + `img_px200_01` | documentation | agent_documentaire | ✅ OK, réponse sourcée (pages du manuel) |
| 2. « Est-ce que mon imprimante est encore sous garantie ? … PX200-0042 » | garantie | agent_garantie | ✅ OK, sous garantie jusqu'au 15/06/2027 |

![Test final des deux exemples](docs/captures/test_final.png)

## Remarques sur les données

- **Manuel** : User's Guide officiel de l'**Epson L3250** (v3.0, 186 pages). « PX-200 », le nom utilisé dans l'énoncé, est considéré comme le nom interne de cette imprimante.
- **Photo** : gros plan réel du panneau de commande de l'Epson L3250, recadré à partir d'une miniature de vidéo YouTube publique.
- **Registre des garanties** : jeu de démonstration de 4 appareils, car aucun registre réel de numéros de série n'est public.

## Limites

- Une photo fixe ne peut pas montrer un voyant qui clignote.
- Les icônes du manuel sont stockées dans une police spéciale : le modèle 4B les décrit parfois mal.
- Une réponse documentaire prend environ 1 min 20 s sur un PC qui fait surtout tourner le modèle sur le processeur.

Choix techniques, difficultés rencontrées et limites en détail : voir le [compte rendu](docs/compte_rendu.md).

## Auteur

Bouthaina Bouargane 