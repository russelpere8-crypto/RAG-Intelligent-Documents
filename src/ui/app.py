

import requests
import streamlit as st


API_URL = "http://localhost:8000"

st.set_page_config(
    page_title="RAG Intelligent Documents",
    page_icon="📚",
    layout="wide",
)

st.title("📚 RAG Intelligent Documents")
st.caption(
    "Interrogez vos documents et consultez les sources "
    "utilisées pour chaque réponse."
)

# État de la session
if "messages" not in st.session_state:
    st.session_state.messages = []

if "uploaded_files" not in st.session_state:
    st.session_state.uploaded_files = []

# Barre latérale
with st.sidebar:
    st.header("📁 Documents")

    uploaded_file = st.file_uploader(
        "Importer un document",
        type=["pdf", "txt"],
    )

    if st.button(
        "Indexer le document",
        disabled=uploaded_file is None,
    ):
        try:
            with st.spinner("Indexation en cours..."):
                response = requests.post(
                    f"{API_URL}/documents/upload",
                    files={
                        "file": (
                            uploaded_file.name,
                            uploaded_file.getvalue(),
                            uploaded_file.type,
                        )
                    },
                    timeout=120,
                )

            if response.status_code == 200:
                result = response.json()

                if uploaded_file.name not in st.session_state.uploaded_files:
                    st.session_state.uploaded_files.append(
                        uploaded_file.name
                    )

                st.success(
                    f"{result['chunks_indexed']} passages indexés !"
                )
            else:
                st.error(
                    response.json().get(
                        "detail",
                        "Erreur d'indexation.",
                    )
                )

        except requests.RequestException as error:
            st.error(f"API inaccessible : {error}")

    st.divider()
    st.subheader("Documents indexés")

    if st.session_state.uploaded_files:
        for filename in st.session_state.uploaded_files:
            st.write(f"📄 {filename}")
    else:
        st.info("Aucun document importé pendant cette session.")

# Conversation
st.subheader("💬 Posez vos questions")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message["role"] == "assistant":
            for index, source in enumerate(
                message.get("sources", []),
                start=1,
            ):
                with st.expander(f"📄 Source {index} : {source['source']}"):
                    if source.get("page") is not None:
                        st.write(f"Page : {source['page']}")

                    if source.get("chunk_id") is not None:
                        st.write(f"Passage : {source['chunk_id']}")

                    st.metric(
                        "Score de similarité",
                        f"{source['score']:.4f}",
                    )

                    st.markdown("**Contenu retrouvé**")
                    st.write(source["content"])

question = st.chat_input("Posez une question sur vos documents...")

if question:
    st.session_state.messages.append(
        {"role": "user", "content": question}
    )

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Recherche dans les documents..."):
            try:
                response = requests.post(
                    f"{API_URL}/chat",
                    json={"question": question, "k": 4},
                    timeout=120,
                )

                if response.status_code == 200:
                    result = response.json()
                    answer = result["answer"]
                    sources = result.get("sources", [])
                else:
                    answer = response.json().get(
                        "detail",
                        "Une erreur est survenue.",
                    )
                    sources = []

            except requests.RequestException:
                answer = (
                    "Impossible de contacter l'API. "
                    "Vérifiez que le serveur fonctionne."
                )
                sources = []

        st.markdown(answer)

        for index, source in enumerate(sources, start=1):
            with st.expander(f"📄 Source {index} : {source['source']}"):
                if source.get("page") is not None:
                    st.write(f"Page : {source['page']}")

                if source.get("chunk_id") is not None:
                    st.write(f"Passage : {source['chunk_id']}")

                st.metric(
                    "Score de similarité",
                    f"{source['score']:.4f}",
                )

                st.markdown("**Contenu retrouvé**")
                st.write(source["content"])

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "sources": sources,
        }
    )
