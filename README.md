# RAG Intelligent Documents

**Système intelligent de recherche sémantique et de question-réponse sur des documents PDF et TXT, basé sur une architecture Retrieval-Augmented Generation (RAG).**
<p align="center">
  <a href="docs/images/DEMONSTRATION.mp4">
    <img src="docs/images/RAG_IMAGE.PNG" width="850" alt="Démonstration de RAG Intelligent Documents">
  </a>
</p>

<p align="center">
  <strong>▶ CLIQUEZ SUR L'IMAGE POUR VOIR LA DÉMONSTRATION VIDÉO</strong>
</p>

[![Python](https://img.shields.io/badge/Python-3.14-blue?logo=python)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Interface-Streamlit-FF4B4B?logo=streamlit)](https://streamlit.io/)
[![Qdrant](https://img.shields.io/badge/Vector%20Database-Qdrant-red)](https://qdrant.tech/)
[![Docker](https://img.shields.io/badge/Container-Docker-2496ED?logo=docker)](https://www.docker.com/)

---

## Présentation

RAG Intelligent Documents est une application qui permet d'interroger des documents en langage naturel.

Le système transforme les documents en représentations vectorielles, recherche les passages sémantiquement pertinents et transmet le contexte récupéré à un modèle de langage afin de générer une réponse contextualisée.

L'objectif est de limiter les hallucinations en imposant au modèle de répondre exclusivement à partir des informations présentes dans les documents fournis.

## Fonctionnalités

- Importation et traitement de documents PDF et TXT.
- Extraction automatique du contenu textuel.
- Découpage intelligent des documents en fragments (*chunking*).
- Génération d'embeddings multilingues.
- Stockage et recherche vectorielle avec Qdrant.
- Recherche sémantique des passages pertinents.
- Génération de réponses contextualisées avec Gemini.
- Présentation des sources utilisées pour chaque réponse.
- Affichage des scores de similarité.
- API REST développée avec FastAPI.
- Interface utilisateur interactive avec Streamlit.
- Tests automatisés avec Pytest.

## Architecture technique

```mermaid
flowchart TD
    A["Documents PDF / TXT"] --> B["Ingestion"]
    B --> C["Extraction du texte"]
    C --> D["Découpage en chunks"]
    D --> E["Génération des embeddings"]
    E --> F[("Qdrant Vector Database")]

    G["Question utilisateur"] --> H["Recherche sémantique"]
    F --> H
    H --> I["Passages pertinents"]
    I --> J["Gemini LLM"]
    J --> K["Réponse contextualisée"]
    I --> L["Sources et scores"]
    K --> M["API FastAPI"]
    L --> M
    M --> N["Interface Streamlit"]
```

## Stack technologique

| Composant | Technologie | Rôle |
|---|---|---|
| Langage | Python | Développement |
| Ingestion | PyMuPDF | Extraction PDF |
| Traitement | LangChain Text Splitters | Découpage documentaire |
| Embeddings | Sentence Transformers | Vectorisation sémantique |
| Modèle d'embeddings | paraphrase-multilingual-MiniLM-L12-v2 | Embeddings multilingues |
| Base vectorielle | Qdrant | Stockage et recherche vectorielle |
| LLM | Google Gemini | Génération des réponses |
| Backend | FastAPI | API REST |
| Frontend | Streamlit | Interface utilisateur |
| Infrastructure | Docker | Conteneurisation de Qdrant |
| Tests | Pytest | Validation automatisée |
| Gestion des dépendances | uv | Environnement Python |

## Pipeline RAG

### 1. Ingestion documentaire

Les fichiers PDF et TXT sont chargés puis leur contenu textuel est extrait.

### 2. Découpage documentaire

Les textes sont découpés en fragments de 800 caractères avec un chevauchement de 120 caractères afin de préserver le contexte entre les segments.

### 3. Vectorisation

Chaque fragment est transformé en vecteur numérique de 384 dimensions à l'aide du modèle multilingue Sentence Transformers.

### 4. Indexation

Les vecteurs et leurs métadonnées sont enregistrés dans Qdrant avec une mesure de similarité cosinus.

### 5. Retrieval

Lorsqu'un utilisateur pose une question, le système recherche les fragments les plus pertinents dans la base vectorielle.

### 6. Génération augmentée

Les passages récupérés sont transmis à Gemini avec des instructions strictes pour produire une réponse fondée sur le contexte documentaire.

### 7. Traçabilité

L'application restitue la réponse ainsi que les sources documentaires et les scores de similarité associés.

**Important :** un score de similarité mesure la proximité sémantique entre une question et un passage. Il ne représente pas une probabilité de véracité de la réponse.

## Structure du projet

```text
RAG-Intelligent-Documents/
│
├── src/
│   ├── api/
│   │   └── main.py
│   ├── embeddings/
│   │   └── embedding_service.py
│   ├── generation/
│   │   └── generation_service.py
│   ├── ingestion/
│   │   ├── document_loader.py
│   │   └── text_splitter.py
│   ├── retrieval/
│   │   └── vector_store.py
│   ├── ui/
│   │   └── app.py
│   └── rag_service.py
│
├── scripts/
├── tests/
├── docker-compose.yml
├── pyproject.toml
├── uv.lock
├── .env.example
├── .gitignore
└── README.md
```
## Aperçu de l'application

### Interface principale
![Interface RAG](docs/images/RAG_IMAGE.PNG)

### Question et réponse générée
![Requête utilisateur](docs/images/REQUETE_1.PNG)

### Recherche sémantique et scores
![Scores de similarité](docs/images/Score_similarite.PNG)

## Installation et configuration

### Prérequis

- Python 3.14
- uv
- Docker Desktop
- Une clé API Google Gemini

### 1. Cloner le dépôt

```bash
git clone https://github.com/russelpere8-crypto/RAG-Intelligent-Documents.git
cd RAG-Intelligent-Documents
```

### 2. Installer les dépendances

```bash
uv sync
```

### 3. Configurer les variables d'environnement

Créer un fichier `.env` à partir de `.env.example`.

```env
LLM_PROVIDER=gemini
LLM_API_KEY=votre_cle_api
LLM_MODEL=gemini-3.5-flash-lite

QDRANT_URL=http://localhost:6333
QDRANT_COLLECTION=documents

EMBEDDING_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
```

Remplacer `votre_cle_api` par sa propre clé API Gemini.

**Sécurité :** le fichier `.env` contenant les secrets n'est pas versionné sur GitHub.

### 4. Démarrer Qdrant

```bash
docker compose up -d
```

Qdrant est accessible sur :

```text
http://localhost:6333
```

### 5. Démarrer le backend

```bash
uv run uvicorn src.api.main:app --host 127.0.0.1 --port 8000 --workers 1
```

Documentation interactive de l'API :

http://127.0.0.1:8000/docs

### 6. Démarrer l'interface utilisateur

Dans un second terminal :

```bash
uv run streamlit run src/ui/app.py
```

L'interface est accessible à l'adresse indiquée par Streamlit, généralement :

http://localhost:8501

## API REST

| Méthode | Endpoint | Description |
|---|---|---|
| GET | `/health` | Vérification de l'état de l'API |
| POST | `/documents/upload` | Importation et indexation d'un document |
| POST | `/chat` | Questionnement des documents indexés |

### Exemple de requête

```json
{
  "question": "Explique-moi les jointures SQL.",
  "k": 4
}
```

La réponse contient :
- La question posée.
- La réponse générée.
- Les sources documentaires récupérées.
- Les scores de similarité.
- Les extraits de texte associés.

## Tests et validation

Le projet dispose d'une suite de tests automatisés couvrant notamment :

- L'extraction documentaire.
- Le découpage des textes.
- La génération des embeddings.
- La recherche vectorielle.
- Le service RAG.
- L'API REST.
- Les fonctionnalités de génération.

Exécuter les tests :

```bash
uv run python -m pytest -q
```

**Résultat obtenu pendant le développement : 39 tests réussis, 4 avertissements.**

## Perspectives d'amélioration

- Évaluation quantitative de la qualité du retrieval.
- Comparaison de plusieurs stratégies de chunking.
- Optimisation du classement des passages récupérés.
- Gestion avancée des documents et de leurs versions.
- Authentification et gestion des utilisateurs.
- Déploiement cloud.
- Observabilité et suivi des performances.

## Auteur

**Russel Pere**

Étudiant en cycle ingénieur à l'ESIGELEC.

Centres d'intérêt : Data Engineering, Intelligence Artificielle et systèmes intelligents.

- GitHub : https://github.com/russelpere8-crypto
- Projet : https://github.com/russelpere8-crypto/RAG-Intelligent-Documents

---

*Projet développé dans le cadre de la conception d'une solution intelligente de recherche et d'exploitation de connaissances documentaires.*
