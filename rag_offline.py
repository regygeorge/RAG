"""
rag_offline.py
================

This script demonstrates how to build a simple retrieval‑augmented generation (RAG)
system using only open‑source Python libraries.  The example assumes you
already have your knowledge base (a collection of text files) stored locally and
that you wish to perform question answering offline.  To accomplish this, the
script uses three main components:

1. **Embeddings:**  SentenceTransformers from the `sentence‑transformers`
   library is used to convert textual passages into fixed‑length vector
   representations.  The pretrained model "all‑MiniLM‑L6‑v2" offers a good
   balance between quality and speed and is relatively small, making it
   suitable for CPU inference.  You can replace it with any other
   open‑source embedding model.

2. **Vector database:**  FAISS (Facebook AI Similarity Search) is an
   open‑source library for efficient similarity search and clustering of
   dense vectors.  The script builds a simple Euclidean (L2) index for the
   embeddings.  More advanced indices (e.g. IVF, HNSW) can be substituted
   for large‑scale datasets.

3. **Language model:**  An open‑source LLM from Hugging Face is used for
   generation.  The TinyLlama 1.1B chat model is small enough to run on
   CPU.  Any other open‑source model (LLaMA, Mistral, Gemma, etc.) can be used
   provided that it fits your hardware.

The RAG process is as follows:

```
query → embed → retrieve top‑k documents → build context → generate answer
```

For offline use, make sure to download the embedding model, the LLM weights
and tokenizer while connected to the internet.  The `cache_dir` option allows
you to specify where these files should be stored so that they are accessible
without network connectivity.

To run this script you need to install the following packages (ideally while
online so they can be cached for offline use):

    pip install sentence-transformers faiss-cpu transformers torch

You can then run the script as a standalone module, or you can import the
`RAGPipeline` class into your own application.

"""

from pathlib import Path
from typing import List, Tuple

import numpy as np

# Importing here so that modules are only required when using this script.
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM
import faiss


class RAGPipeline:
    """Simple Retrieval‑Augmented Generation pipeline.

    Attributes
    ----------
    embedding_model : SentenceTransformer
        Model used to convert text into dense embeddings.
    llm_model : AutoModelForCausalLM
        Language model used to generate answers from context and query.
    llm_tokenizer : AutoTokenizer
        Tokenizer corresponding to `llm_model`.
    index : faiss.Index
        FAISS index storing document chunk embeddings.
    index_to_doc : dict[int, str]
        Mapping from index position to the corresponding document text.
    """

    def __init__(
        self,
        embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        llm_model_name: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        cache_dir: str | None = None,
    ) -> None:
        """Initialise the RAG pipeline.

        Parameters
        ----------
        embedding_model_name : str
            Name of the sentence transformer model to use for embeddings.
        llm_model_name : str
            Name of the generative language model to use for answering queries.
        cache_dir : str or None
            Directory where model weights should be cached.  This is useful
            offline: if models are downloaded ahead of time into this directory
            they will load from there even when internet is unavailable.
        """
        # Load embedding model
        self.embedding_model = SentenceTransformer(embedding_model_name, cache_folder=cache_dir)
        # Determine embedding dimension for building FAISS index later
        self.embedding_dim = self.embedding_model.get_sentence_embedding_dimension()

        # Load language model and tokenizer
        self.llm_tokenizer = AutoTokenizer.from_pretrained(llm_model_name, cache_dir=cache_dir)
        self.llm_model = AutoModelForCausalLM.from_pretrained(
            llm_model_name,
            device_map="auto",  # automatically uses CPU/GPU if available
            torch_dtype="auto",
            cache_dir=cache_dir,
        )

        # Initialise empty FAISS index and mapping
        # We use a simple flat (exact) index here; for large datasets consider IVF or HNSW
        self.index = faiss.IndexFlatL2(self.embedding_dim)
        self.index_to_doc: dict[int, str] = {}

    def ingest_documents(self, documents: List[str], chunk_size: int = 500, overlap: int = 50) -> None:
        """Ingest a list of documents into the vector store.

        This function splits long documents into smaller overlapping chunks,
        computes embeddings for each chunk, and inserts them into the FAISS
        index.  The original text for each chunk is stored in
        `index_to_doc` for later retrieval.

        Parameters
        ----------
        documents : list[str]
            A list of raw document strings.
        chunk_size : int
            Maximum number of characters per chunk.
        overlap : int
            Number of characters to overlap between consecutive chunks.  This
            helps preserve context between chunks.
        """
        # Helper to split a single document into overlapping chunks
        def split_text(text: str, size: int, overlap: int) -> List[str]:
            chunks = []
            start = 0
            while start < len(text):
                end = min(start + size, len(text))
                chunk = text[start:end]
                chunks.append(chunk)
                start += size - overlap
            return chunks

        all_chunks: List[str] = []
        for doc in documents:
            all_chunks.extend(split_text(doc, chunk_size, overlap))

        # Compute embeddings for all chunks
        embeddings = self.embedding_model.encode(all_chunks, batch_size=32, show_progress_bar=True)
        embeddings = embeddings.astype(np.float32)

        # Add vectors to index and populate mapping
        current_count = self.index.ntotal
        self.index.add(embeddings)
        for i, chunk in enumerate(all_chunks):
            self.index_to_doc[current_count + i] = chunk

    def query(self, question: str, top_k: int = 3, max_tokens: int = 256) -> Tuple[str, List[str]]:
        """Generate an answer to a question using the RAG pipeline.

        Parameters
        ----------
        question : str
            The user question to answer.
        top_k : int
            Number of most similar document chunks to retrieve.
        max_tokens : int
            Maximum number of tokens to generate from the language model.

        Returns
        -------
        answer : str
            The generated answer string.
        sources : list[str]
            List of document chunks used as context.
        """
        # Convert the query into an embedding
        query_vec = self.embedding_model.encode([question]).astype(np.float32)
        # Perform similarity search
        distances, indices = self.index.search(query_vec, top_k)
        # Retrieve the associated text chunks
        retrieved = [
            self.index_to_doc[idx]
            for idx in indices[0]
            if idx != -1 and idx in self.index_to_doc
        ]

        if not retrieved:
            return "No relevant documents found. Please upload data first.", []

        
        # Build context by concatenating chunks separated by two newlines
        context = "\n\n".join(retrieved)
        # Construct a prompt for the chat model.  The exact format depends on
        # the chosen model; here we use a simple system/user/assistant layout.
        prompt = (
            "<|system|>\n"
            "You are a helpful assistant.  Answer the question based strictly on the provided context.\n"
            "If the context does not contain enough information, reply: 'I don't know'.\n\n"
            "Context:\n"
            f"{context}\n\n"
            "<|user|>\n"
            f"{question}\n"
            "<|assistant|>"
        )
        # Tokenise the prompt
        input_ids = self.llm_tokenizer(prompt, return_tensors="pt").input_ids.to(self.llm_model.device)
        # Generate a response from the language model
        output_ids = self.llm_model.generate(
            input_ids,
            max_length=input_ids.shape[1] + max_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
        )
        # Decode the generated tokens, excluding the prompt prefix
        generated_text = self.llm_tokenizer.decode(output_ids[0][input_ids.shape[1]:], skip_special_tokens=True)
        # Postprocess to remove any model‑specific stop strings
        answer = generated_text.strip()
        return answer, retrieved


if __name__ == "__main__":
    # Example usage
    import argparse

    parser = argparse.ArgumentParser(description="Run a simple offline RAG demo.")
    parser.add_argument("--docs", type=str, nargs="*", default=[], help="Paths to text documents.")
    parser.add_argument("--question", type=str, required=False, help="Question to ask.")
    parser.add_argument("--cache_dir", type=str, default=None, help="Directory to cache model weights.")
    args = parser.parse_args()

    # Read documents from file paths, or use a small built‑in example
    doc_texts: List[str] = []
    for path in args.docs:
        p = Path(path)
        if p.is_file():
            doc_texts.append(p.read_text())
    if not doc_texts:
        doc_texts = [
            "Vector databases are specialized database systems designed to store, manage, and search vector embeddings efficiently.",
            "Retrieval‑Augmented Generation (RAG) combines information retrieval with text generation.",
        ]

    # Initialize pipeline
    pipeline = RAGPipeline(cache_dir=args.cache_dir)
    pipeline.ingest_documents(doc_texts)
    # If a question is provided, answer it
    if args.question:
        ans, src = pipeline.query(args.question)
        print("Answer:\n", ans)
        print("Sources:\n", src)
