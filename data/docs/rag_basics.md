# RAG Basics

Retrieval-Augmented Generation, usually called RAG, combines search with generation.

A normal language model answers from what it learned during training. A RAG system first looks up relevant external knowledge and then answers using that knowledge. This makes it more useful for domain-specific information and more current information.

RAG is typically used when you have private documents, changing business knowledge, manuals, policies, or notes that are not fully represented in the model weights.

The core flow is simple: load documents, split them into chunks, index the chunks, retrieve relevant chunks for a query, and generate an answer from the retrieved context.

One major advantage of RAG is that it can reduce hallucinations because the answer can be grounded in retrieved material. Another advantage is that you can update the knowledge base by changing documents instead of retraining the model.
