# Generation

Generation is the final step where the system answers using the retrieved context.

In a full RAG application, this step is usually handled by a large language model with a prompt that includes the user's question and the retrieved chunks.

A safe generation pattern is to instruct the model to answer only from the supplied context and to say when the answer is not supported by the context.

Even when the generator is advanced, the overall system still depends heavily on retrieval quality and context formatting.
