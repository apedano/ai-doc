# AI Agents

With the LLMs seen so far we have to major limitations:

* Knowledge limited to the **cutoff date**
* LLM cannot take any action on the environment other than generating tokens.

## Limitations of knowledge lack

To mitigate the lack of knowledge we could <u>add the missing info to the prompt</u>:

* Limited context size (GPT-6 Astra has ~ 1M tokens)
* Price is **per token**
* LLM tend to perform worse with larger inputs 

**Needle in the haystack problem**: we give different input size and we place a information put in different places and we ask the LLM to answer a question where that info is needed. <u>With longer input sizes has more trouble retrieving the information</u>.

## RAG (Retrieval-Augmented Generation)

> Augment the prompt with relavant information to answer to it


```mermaid
flowchart LR
    classDef info fill:#2196F3, stroke:#1565C0, stroke-width: 2px, color:#fff
    classDef info fill:#2196F3, stroke:#1565C0, stroke-width: 2px, color:#fff
    A["RETRIEVE<br/>Find relevant documents by comparing the query with the knowledge base"] 
    I[INFO]:::info
    Q[PROMPT]:::info
    B["AUGMENT<br/>Add retrieved information to the prompt"]
    C["GENERATE<br/>Generate a response from the augmented prompt"]
    Q --> A
    A --> I
    Q --> B
    I --> B
    B --> C
```

### Retrieval stage - Document indexing

Due to the natual language ambiguities of the prompt we need to find documents matching the knowledger base. 

That's why the document base is indexed

![alt text](img/document_index.png)

1. Each document is split into overlapping chunks 
2. Each chuck is embedded to a numeric vector
3. the embedding is store into a vector database for retrieval at inference time

The indexing based on <u>hyperparameters</u>:
   
*  **Embedding size**: we want to create not too big chunks but enough to contain useful info (~ 1k size)
*  **Chunk size**: ~ 100tokens
*  **Overlap**: we don't want to loose information because of the cut (brake a sentence or split a piece of information) (~10%).
  
### Retrieval step 1: candidate retrieval

Initial selection of potentially applicable documents 

* **Method 1**

### Retrieval step 2: ranking

Ranks the documents selected on step 1. 


