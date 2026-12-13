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

### Retrieval step 2: ranking

Ranks the documents selected on step 1. 

## Candidate retrieval method 1 - Semantic search via embedding similarity

> Compare query embedding with document chunks embedding using a similarity operator to obtain a score. Take chunks with higher score

![alt text](img/embedding_similarity.png)

We can obtain embedding using <span style="color: red;"><strong>decoder-only models</strong></span>:

```mermaid
flowchart LR
    classDef info fill:#2196F3, stroke:#1565C0, stroke-width: 2px, color:#fff
    classDef class2 fill:#d1efed, stroke:#1565C0, stroke-width: 2px, color:#81bfb7

    A[QUERY]:::info
    B[Embedding model]
    C["[ 0.18<br/>  ...<br/>  -0.85 ]"]:::class2
    D[CHUNK]:::info
    E[Embedding model]
    F["[ 0.42<br/>  ...<br/>  0.18 ]"]:::class2
    A --> B
    B --> C
    D --> E
    E --> F
```

**ADVANTAGE**: we can <u>precompute the chunk embeddings</u>. Only the query embedding and the similarity are calculated at inference time. <span style="color: red;"><strong>Relatevely cheap</strong></span>.

**DISANVANTAGE**: the retrieval is based on <span style="color: red;"><strong>semantic similarity</strong></span>: fetch chunks that are similar in their meaning compared to the query. This might not be enough. A chunk might have a more similar content compared to the query but the actual answer to the query might be in less semantically similar chunk

## Candidate retrieval method 2 - Keyword match BM25

The score is attributed to the chunks with higher matches of keywords in the chunks

**DISANVANTAGE**: due to language ambiguities this might not be enough

## Candidate retrieval method 3 - Hybrid approach 

> Combine semnatic embedding similarity and keyword matching with BM25

This might mitigate the disanvantages of both method 1 and mehtod 2.

**DISANVANTAGE**: There are still discrepancies due also to the different nature of the language used in the queries (mostly questions) and the chuncks (potentially more formal sentences with a different style), considering the <u>we are using the same encoder-only model for both</u> (we must do so to keep consistency in the embedding assignement)

### Mitigation: Hypothetical Document Embedding (HyDE)

>The query is transfrmed to a document (<u>FAKE DOCUMENT</u>) in order to be better comparable to the document chunks

### Mitigation: Splitting questions

Sometimes query contain multiple questions, making it harder to assign a unique embedding. The solutions rewrites the query splitting the multiple questions 

https://chatgpt.com/c/6b1eb759-b144-83eb-bf30-00212f076cf8








### Allucinated results example

_Chunk A — Production database_

"Architect have decided that the new backup strategy on prod environment is every 6 hours, with the first one on midnight. 

The production PostgreSQL database is backed up every 6 hours. Full backups are retained for 30 days. WAL archiving enables point-in-time recovery." <u>Production database</u>

_Chunk B — Development database_

"The development PostgreSQL database is backed up every 24 hours. Full backups are retained for 7 days. WAL archiving is disabled."
<u>Development database</u>

_Chunk C — PostgreSQL backup strategy_

"PostgreSQL backup strategies include periodic full backups, incremental backups, and continuous WAL archiving. Point-in-time recovery requires a valid base backup and the necessary WAL files."
<u>General documentation</u>

The query: _How frequently is the production database backed up?_

might have more similarity with the <u>General documentation</u> because the question and and _Chunk B_ and and _Chunk C_ share a strong semantic relationship around PostgreSQL, backup strategies, and recovery. In such scenarios _Chunk A_ containing the actual answer might be discarded by the similarity comparison, leading to <span style="color: red;"><strong>allucinated results</strong></span>.









