# Compte rendu — Activité pratique n°5 : service après-vente agentique

**Module :** IA générative — EMSI Casablanca, 5e année IADATA
**Auteur :** Bouthaina Bouargane
**Thème :** IA agentique avec LangChain, LangGraph et MCP

---

## 1. Contexte et objectif

Le service après-vente d'un distributeur d'appareils électroniques veut automatiser deux types de demandes :

1. **Le dépannage** : le client pose une question, avec éventuellement une photo du panneau ou de l'écran de l'appareil.
2. **La vérification de garantie** : le client donne le numéro de série de son appareil.

L'objectif du TP est de construire un système multi-agents piloté par un **orchestrateur LangGraph**. L'orchestrateur classe chaque demande dans **une seule** catégorie et la confie à un agent spécialisé. L'agent rend ensuite la main à l'orchestrateur, qui termine dès qu'une réponse finale existe.

Deux contraintes techniques sont imposées :
- l'agent documentaire utilise un **outil distant** `rag_multimodal`, publié par un **serveur MCP** et appelé par un **client MCP** ;
- l'agent garantie utilise un **outil local** `consulter_garantie`, qui lit un registre en **lecture seule**.

---

## 2. Architecture réalisée

### 2.1 Schéma d'ensemble

```mermaid
flowchart TD
    START([START : question + photo]) --> ORCH[Orchestrateur LangGraph]

    subgraph DOCAG[agent_documentaire]
        LLM1[LLM qwen3-vl 4B] <--> TN1[ToolNode]
    end
    subgraph GARAG[agent_garantie]
        LLM2[LLM qwen3-vl 4B] <--> TN2[ToolNode]
    end

    ORCH -->|catégorie documentation| DOCAG
    ORCH -->|catégorie garantie| GARAG
    DOCAG -->|réponse| ORCH
    GARAG -->|réponse| ORCH
    ORCH -->|réponse finale| FIN([END])

    TN1 -.->|client MCP, Streamable HTTP| MCP[Serveur MCP]
    MCP --> RAG[Outil rag_multimodal : agent RAG]
    RAG <--> CHROMA[(ChromaDB)]

    TN2 --> CG[Outil local consulter_garantie]
    CG --> DB[(garanties.db, lecture seule)]

    PDF[Manuel PDF Epson L3250] --> TXT[Texte découpé]
    PDF --> IMG[Images : captures de pages + figures]
    IMG -->|description par qwen3-vl| DESC[Descriptions en texte]
    TXT -->|embeddings bge-m3| CHROMA
    DESC -->|embeddings bge-m3| CHROMA
```

### 2.2 Correspondance avec le schéma de l'énoncé

| Schéma de l'énoncé | Notre projet |
|---|---|
| Agent orchestrateur | nœud `orchestrateur` dans `app/orchestrateur.py` |
| Agent dépanneur | `agent_documentaire` (nom utilisé dans le texte de l'énoncé) |
| Agent vérificateur de garantie | `agent_garantie` |
| LLM + ToolNode sous chaque agent | boucle interne créée par `create_agent` de LangChain : le LLM décide d'appeler un outil, le ToolNode l'exécute |
| Serveur MCP, Streamable HTTP | `app/serveur_mcp.py`, adresse `http://127.0.0.1:8000/mcp` |
| RAG multimodal @tool | outil MCP `rag_multimodal`, qui lance l'agent RAG de `app/agent_rag.py` |
| Outil de vérification @tool | `consulter_garantie`, décoré avec `@tool` |
| PDF → Texte / Images → Embeddings → ChromaDB | `app/ingestion.py` |

Les `ToolNode` ne sont pas visibles dans le graphe principal. Ils existent bien, mais à l'intérieur de chaque agent : `create_agent` construit pour chaque agent un petit graphe « LLM ↔ ToolNode ».

### 2.3 Déroulement d'une demande (exemple 1)

```mermaid
sequenceDiagram
    participant C as Client
    participant O as Orchestrateur
    participant D as agent_documentaire
    participant S as Serveur MCP
    participant R as Agent RAG
    participant V as ChromaDB
    C->>O: question + référence img_px200_01
    O->>O: classification = documentation
    O->>D: transmet la demande
    D->>S: appel de rag_multimodal(question, image_ref)
    S->>R: lance l'agent RAG
    R->>R: qwen3-vl décrit la photo
    R->>V: recherche 4 passages + 3 captures + 2 figures
    V-->>R: extraits avec numéros de page
    R-->>S: réponse sourcée
    S-->>D: résultat de l'outil
    D-->>O: réponse finale
    O-->>C: END
```

---

## 3. Environnement et choix techniques

| Élément | Choix | Raison |
|---|---|---|
| Environnement Python | **uv**, Python 3.12 | installation rapide et reproductible (`uv sync`) |
| Orchestration | **LangGraph** 1.2.23 | graphe d'états avec routage conditionnel, demandé par l'énoncé |
| Agents | **LangChain** 1.5.2, `create_agent` | agent = LLM + outils + consigne, en une ligne |
| Outil distant | **MCP** 1.30.0 (`FastMCP`), **langchain-mcp-adapters** 0.3.2 | serveur et client MCP en Streamable HTTP |
| LLM | **qwen3-vl 4B** via **Ollama** (`qwen3-vl-16k`, contexte 16 384 tokens) | lit le texte **et** les images, sait appeler des outils, tourne en local |
| Embeddings | **bge-m3** via Ollama (vecteurs de 1024 dimensions) | multilingue : questions en français, manuel en anglais |
| Base vectorielle | **ChromaDB** 1.5.9, distance cosinus | simple, enregistrée sur le disque |
| Lecture du PDF | **PyMuPDF** | texte, images et captures de pages |
| Registre | **SQLite** | ouverture en lecture seule possible (`mode=ro`) |

Tous les modèles tournent **en local** avec Ollama : aucune clé API n'est nécessaire et aucune donnée ne quitte le PC. En contrepartie, les performances dépendent du matériel (voir section 7).

---

## 4. Données

### 4.1 Le manuel

Nous avons utilisé un **vrai manuel** : le guide d'utilisation officiel de l'**Epson L3250** (186 pages, 74 images). L'énoncé parle d'une imprimante « PX-200 ». Nous avons gardé les identifiants de l'énoncé (`PX-200`, `PX200-0042`, `img_px200_01`) pour que les exemples restent identiques, et nous considérons que **PX-200 est le nom interne de l'Epson L3250**. La consigne de l'agent RAG le précise.

### 4.2 La photo du client

`data/images/img_px200_01.jpg` est un gros plan réel du panneau de commande de l'Epson L3250, recadré à partir d'une miniature de vidéo YouTube publique : bouton marche, voyants et boutons Wi-Fi, boutons de copie, bouton stop, voyants encre et papier.

![Photo img_px200_01](../data/images/img_px200_01.jpg)

### 4.3 Le registre des garanties

Aucun registre réel de numéros de série n'est public : ce sont des données privées des distributeurs. Nous avons donc créé un **registre de démonstration** (`app/creer_registre.py`) de 4 appareils :

| Numéro de série | Date d'achat | Durée | Cas testé |
|---|---|---|---|
| PX200-0042 | 15/06/2025 | 24 mois | exemple 2 de l'énoncé, encore garanti |
| PX200-0017 | 10/03/2023 | 24 mois | garantie expirée |
| PX200-0105 | 20/01/2026 | 12 mois | achat récent |
| PX200-0230 | 01/12/2024 | 24 mois | garantie qui expire bientôt |

Les dates et les durées sont choisies pour les tests. Ce ne sont pas les conditions officielles d'Epson.

---

## 5. Réalisation, étape par étape

### 5.1 Ingestion du manuel dans ChromaDB (`app/ingestion.py`)

**Le texte.** Chaque page est découpée en morceaux d'environ 1000 caractères, avec 150 caractères communs entre deux morceaux voisins pour ne pas couper une explication en deux. On supprime les morceaux presque vides et ceux de la table des matières. Résultat : **326 morceaux de texte**.

**Les images.** Une analyse du PDF a montré que les icônes des voyants ne sont pas des images : elles sont dessinées avec des polices spéciales (`TP.Publication.Group.Icons`). Dans le texte extrait, elles deviennent des lettres (« H light », « b light »). Extraire les images du PDF ne suffit donc pas pour les voyants. Nous avons combiné deux sources :
- **4 captures de pages** (pages 21, 22, 118 et 119), celles qui contiennent un tableau « Light / Status », converties en PNG à 110 dpi ;
- **44 figures** du PDF, en gardant seulement les images uniques d'au moins 100 × 100 pixels.

Chaque image est **décrite en texte par qwen3-vl**, puis la description est transformée en vecteur par bge-m3, dans la même collection que le texte. Résultat : **48 images**, soit **374 éléments** au total.

Ce choix (image → description → embedding de texte) permet de comparer directement la question du client, qui est du texte, avec le contenu des images.

### 5.2 Agent RAG multimodal (`app/agent_rag.py`)

La fonction `rag_multimodal(question, image_ref)` fonctionne en 3 temps :

1. **La photo.** Si une référence est donnée, qwen3-vl décrit les icônes visibles. Si la photo est introuvable, c'est **le code** qui ajoute un avertissement au début de la réponse.
2. **La recherche obligatoire.** Le code, et non le LLM, interroge ChromaDB avec la question et la description de la photo : **4 passages de texte, 3 captures de tableaux de voyants et 2 figures**.
3. **La rédaction.** Un agent (`create_agent`) rédige une réponse en français à partir des extraits, et termine par une ligne `Sources :` avec les pages utilisées. Il dispose aussi de deux outils, `chercher_passages` et `chercher_figures`, s'il a besoin de chercher davantage.

La consigne de l'agent impose de ne répondre qu'à partir des extraits, de ne pas deviner quelle icône se cache derrière une lettre, de ne pas mélanger deux lignes d'un tableau de voyants, et rappelle que la L3250 a des réservoirs d'encre et pas de cartouches.

### 5.3 Serveur MCP (`app/serveur_mcp.py`)

Le serveur publie un seul outil, `rag_multimodal(question, image_ref="")`, en **Streamable HTTP** :

```python
serveur = FastMCP("sav-documentation", host=MCP_HOST, port=MCP_PORT, stateless_http=True)

@serveur.tool()
def rag_multimodal(question: str, image_ref: str = "") -> str:
    return lancer_agent_rag(question, image_ref or None)
```

`stateless_http=True` : l'outil ne garde rien d'un appel à l'autre, donc il n'est pas nécessaire d'ouvrir une session.

### 5.4 Registre et agent garantie (`app/creer_registre.py`, `app/agent_garantie.py`)

L'outil local `consulter_garantie` ouvre le registre **en lecture seule** :

```python
adresse = GARANTIE_DB.as_uri() + "?mode=ro"   # ro = read only
sqlite3.connect(adresse, uri=True)
```

C'est **Python qui calcule** la date de fin de garantie (date d'achat + durée) et le nombre de jours restants. Le LLM se contente de formuler la réponse à partir du résultat de l'outil, ce qui évite les erreurs de calcul de dates.

### 5.5 Agent documentaire (`app/agent_documentaire.py`)

L'agent récupère les outils du serveur avec un **client MCP** :

```python
client_mcp = MultiServerMCPClient({
    "documentation": {"transport": "streamable_http", "url": MCP_URL},
})
outils = await client_mcp.get_tools()
```

Deux réglages :
- `return_direct = True` : la réponse sourcée de l'agent RAG est renvoyée **telle quelle**, sans être réécrite par un deuxième LLM qui pourrait perdre les sources ;
- un **appel de secours** : si le LLM n'appelle pas l'outil, le code l'appelle lui-même.

### 5.6 Orchestrateur LangGraph (`app/orchestrateur.py`)

**L'état partagé** (`EtatSAV`) contient la question, la référence de la photo, la catégorie, l'agent choisi, la réponse finale et une `trace` du chemin suivi.

**La classification** utilise `with_structured_output` : le LLM ne peut répondre que `documentation` ou `garantie`, ce qui garantit une seule catégorie par demande. Si le format n'est pas respecté, une règle par mots-clés prend le relais.

**Le graphe :**

```python
constructeur.add_edge(START, "orchestrateur")
constructeur.add_conditional_edges("orchestrateur", routeur,
                                   ["agent_documentaire", "agent_garantie", END])
constructeur.add_edge("agent_documentaire", "orchestrateur")
constructeur.add_edge("agent_garantie", "orchestrateur")
```

Le `routeur` renvoie `END` dès qu'une réponse finale existe, et sinon l'agent choisi. Chaque agent revient toujours à l'orchestrateur : c'est le comportement demandé par l'énoncé.

---

## 6. Tests et résultats

### 6.1 Un test par étape

| Test | Ce qu'il vérifie | Résultat |
|---|---|---|
| `tests/test_llm.py` | connexion à Ollama : chat et embeddings | ✅ (l'appel d'outil est prouvé par les tests garantie et final) |
| `tests/verifier_base.py` | contenu de ChromaDB | ✅ 326 textes + 48 images |
| `tests/test_rag.py` | agent RAG seul | ✅ réponse avec ses sources |
| `tests/test_mcp.py` | serveur MCP : liste des outils + appel | ✅ `['rag_multimodal']` |
| `tests/test_garantie.py` | outil, lecture seule, agent garantie | ✅ écriture refusée : `attempt to write a readonly database` |
| `tests/test_documentaire.py` | agent documentaire via MCP | ✅ appel avec `image_ref='img_px200_01'` |
| `tests/test_orchestrateur.py` | les 2 exemples de l'énoncé | ✅ 2/2 OK |

![Contenu de ChromaDB](captures/verifier_base.png)
![Test de la lecture seule](captures/test_garantie.png)

### 6.2 Exemple 1 — Assistance documentaire

**Demande :** « Mon imprimante PX-200 affiche un voyant clignotant. Que signifie le pictogramme sur la photo jointe ? » + `img_px200_01`

**Chemin suivi :**
```
orchestrateur : catégorie 'documentation' -> agent_documentaire
agent_documentaire : réponse produite -> orchestrateur
orchestrateur : réponse finale reçue -> END
```

**Réponse obtenue :**
> Le voyant allumé représentant le symbole de la puissance indique que l'imprimante PX-200 (Epson L3250) est en marche normalement. Ce signe est décrit comme un état opérationnel normal dans le manuel, sans nécessiter d'action spécifique. Les autres voyants, tels que ceux du Wi-Fi ou du papier, sont éteints, ce qui confirme que le problème ne concerne pas une connexion réseau ou un blocage de papier. […]
> Sources : epson_l3250_guide.pdf, page 20, page 21, page 118

Catégorie `documentation` et agent `agent_documentaire` : **conformes à l'énoncé**. Les pages citées font toutes partie des pages trouvées par la recherche. Durée : environ **1 min 20 s**.

### 6.3 Exemple 2 — Vérification de garantie

**Demande :** « Est-ce que mon imprimante est encore sous garantie ? Son numéro de série est PX200-0042. »

**Chemin suivi :**
```
orchestrateur : catégorie 'garantie' -> agent_garantie
agent_garantie : réponse produite -> orchestrateur
orchestrateur : réponse finale reçue -> END
```

**Outil appelé :** `consulter_garantie {'numero_serie': 'PX200-0042'}`

**Réponse obtenue :**
> Votre imprimante Epson L3250 (réf. PX-200) est encore sous garantie. La garantie, valable jusqu'au 15/06/2027, vous reste 184 jours.

Catégorie `garantie` et agent `agent_garantie` : **conformes à l'énoncé**.

![Test final des deux exemples](captures/test_final.png)
![Serveur MCP pendant l'exemple 1](captures/serveur_mcp.png)

---

## 7. Difficultés rencontrées et solutions

| Problème | Cause | Solution |
|---|---|---|
| Les icônes des voyants apparaissent comme « H » ou « b » dans le texte | icônes dessinées avec une police spéciale, pas avec des images | captures des pages de voyants, décrites par qwen3-vl |
| L'agent RAG répondait sans chercher, en citant des pages inventées | le modèle 4B ne respecte pas toujours la consigne « appelle toujours les outils » | la recherche est faite **par le code**, avant que l'agent rédige |
| Réponse fausse sur le voyant d'alimentation qui clignote | ce cas n'est pas dans le manuel PDF, et la description de la page 22 confond les voyants | diagnostic avec `tests/inspecter_contexte.py`, choix de questions présentes dans le manuel |
| Redescription des voyants avec qwen3-vl:8b trop lente (page 21 jamais terminée) | modèle calculé à 77 % sur le CPU, images à 200 dpi trop lourdes | piste abandonnée, on garde le 4B à 110 dpi (script `redecrire_captures.py` conservé comme trace) |
| L'agent n'indiquait pas que la photo était absente | même cause : la consigne était ignorée | avertissement ajouté **par le code** |
| Le mot « cartouches » dans les réponses | le modèle traduisait « ink pad » par cartouche | consigne précisant que la L3250 a des réservoirs |
| Rédaction bloquée pendant plus de 18 minutes | le modèle répétait la même phrase en boucle | `num_predict` (700 tokens pour la rédaction, 300 pour la photo) |
| La description de la photo citait un « triangle ! » absent | la consigne donnait des exemples d'icônes, que le modèle a recopiés | consigne sans exemples : « décris seulement ce que tu vois » |
| Message `ClosedResourceError` côté serveur | fermeture de session MCP | `stateless_http=True` |
| `ConnectError` pendant le test final | serveur MCP pas lancé | lancer le serveur avant le test |

**La leçon principale :** avec un petit modèle local, tout ce qui est critique doit être garanti par le **code** (recherche, calcul des dates, avertissements, limite de longueur), et pas seulement demandé dans une consigne.

---

## 8. Limites

1. **Une photo fixe ne montre pas un clignotement.** Pour l'exemple 1, l'agent s'est appuyé sur la photo (voyant allumé) plutôt que sur la phrase du client (« voyant clignotant »).
2. **La qualité des descriptions d'images dépend du modèle 4B.** Sur la page 22, il confond certains voyants. Les réponses sur les cas à deux voyants sont donc à vérifier.
3. **Les images sont cherchées à travers leurs descriptions**, pas avec des embeddings d'images. Si la description est fausse, la recherche l'est aussi.
4. **Le temps de réponse** est d'environ 1 min 20 s pour l'exemple 1, sur un PC dont la carte graphique ne peut pas contenir tout le modèle.
5. **Le registre des garanties est un jeu de démonstration**, et le serveur MCP n'a pas d'authentification.

---

## 9. Améliorations possibles

- Utiliser un modèle de vision plus grand sur une vraie carte graphique pour redécrire les tableaux de voyants.
- Retrouver le nom de chaque icône directement à partir des caractères de la police `TP.Publication.Group.Icons`, sans passer par la vision.
- Ajouter des embeddings d'images (type CLIP) à côté des descriptions en texte.
- Demander au client si le voyant clignote ou reste allumé quand ce n'est pas clair (human-in-the-loop dans LangGraph).
- Construire un petit jeu de questions de test avec les réponses attendues, pour mesurer la qualité des réponses.
- Ajouter une authentification au serveur MCP et conteneuriser le projet avec Docker.

---

## 10. Conclusion

Le système répond à l'énoncé : l'orchestrateur LangGraph classe chaque demande dans une seule catégorie, confie le travail au bon agent et termine dès qu'une réponse finale est disponible. L'agent documentaire utilise un outil distant publié par un serveur MCP, derrière lequel un agent RAG cherche des passages et des figures dans un vrai manuel et produit une réponse sourcée. L'agent garantie interroge un registre en lecture seule. Les deux exemples de l'énoncé donnent la catégorie et l'agent attendus.

Le travail montre aussi qu'un système agentique fiable ne repose pas seulement sur le LLM : avec un petit modèle local, ce sont le découpage en étapes, les tests à chaque étape et les garanties placées dans le code qui rendent le résultat fiable.