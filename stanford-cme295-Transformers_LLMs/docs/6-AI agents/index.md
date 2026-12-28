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

### Mitigation: Contextual Retrieval

**PROBLEM**: even with overlaps it might be difficult to understand what is the for a specific chunk.

> Use a trained LLM to <span style="color:red"><strong>assign context information</strong></span> to each chunk before embedding, giving both the chunck and the originating document to the LLM as inputs


```mermaid
flowchart LR
    classDef info fill:#2196F3, stroke:#1565C0, stroke-width: 2px, color:#fff
    classDef class2 fill:#d1efed, stroke:#1565C0, stroke-width: 2px, color:#81bfb7



    A[Document]:::info
    B[Context LLM]
    D[Chunk]:::info
    E[Embedding model]
    F[Context info]:::info
    A --> B
    D --> B
    B --> F
    F --> E
    D --> E
    
```

The embedding is applied to the combination of context and chunk

```
Document context

This chunk describes troubleshooting the IBM MQ connection used by the OLO KOR application to communicate with queue manager Q20O1.

Original chunk

When MQRC_JSSE_ERROR (2397) occurs, verify the compatibility between the TLS protocol and cipher suite configured on the client and queue manager.
```

> This makes retrieval more effective when the original chunk lacks sufficient context.

A valid optimization might be to <span style="color:red"><strong>use prompt caching for the contextualization prompt</strong></span>:

We can define a repeated prompt to the contextualization LLM like for each chunk:

```mermaid
flowchart LR
    classDef info fill:#2196F3, stroke:#1565C0, stroke-width: 2px, color:#fff
    classDef class2 fill:#d1efed, stroke:#1565C0, stroke-width: 2px, color:#81bfb7



    A["<u>Cached PROMPT</u> </br> SYSTEM:
You are a document contextualization
assistant.

DOCUMENT:
[Full 20,000-token IBM MQ document]

TASK:
Generate a concise contextual
description for the supplied chunk."]:::info
    B[Context LLM]
    D[Chunk]:::info
    E[Embedding model]
    F[Context info]:::info
    A --> B
    D --> B
    D -. for each chunk .-> D
    B --> F
    F --> E
    D --> E
    
```

> The model can <u>reuse the cached representation of the document and common instructions</u>, rather than processing the entire prefix as a new input every time.

## Retrieval step 2: (re-)ranking

Now that we have all retrieved chunks (order of magnitute ~100).

We can do that now that the space of chunks is veru much reduced after the first retrieval step

> Retrieved chunks and the prompt are given as input to an <span style="color:red"><strong>ENCODER-ONLY model</strong></span> to produce a score for each chunk. 

The input to the decoder only would be like

`[CLS]<prompt>[SEP]<chunk x>[EOS]`

The ENCODER-ONLY tranformer is used to summerize reletions between the tokens of the intput and the ones of the chunk (<u>taking advantage of the cross attention between tokens</u>):

As we have see with BERT, the `[CLS]` contextual vector output represents information about the whole input sequence.  So, the `[CLS]` output represents a sort of <span style="color:red"><strong>similarity score</strong></span> for the combination of input and chunk. The score is projected to a space $[0,1]$

Repeating this procedure for all the retrieved chucks we can classify them by score

![alt text](img/score_ranking.png)


## Tool calling

We have seen that LLM can extend their knowledge base with RAG, processing information more recent that the cutoff-date.

But, still, LLMs cannot perform actions.

How tool calling works.

* The LLM has a set of <span style="color:red"><strong>function APIs</strong></span> 
* The LLM has a <span style="color:red"><strong>backend system</strong></span> it can use to make API function calls

1. The LLM identifies, in the query functions to call and their arguments


```mermaid  
flowchart LR
    classDef class1 fill:#2a9d8f, stroke:#2a9d8f, stroke-width: 2px, color:#ffffff
    classDef class2 fill:#e9c46a, stroke:#f4a261, stroke-width: 2px, color:#000000
    classDef code fill:#000000, stroke:#ffffff, stroke-width: 2px, color:#ffffff

    A[Where is Cuddy Bear?]:::class1
    LLM:::class2 
    F["call <code style="color:#53ff45">my_position()</code> with <code style="color:#53ff45">find_teddy_bear()</code>" ]:::code
    A --> LLM
    LLM --> F
     
```

A <span style="color:red"><strong>function call</strong></span> or tool call refers to a special kind of response we can get from the model if it examines a prompt, and then determines that in order to follow the instructions in the prompt, it needs to call one of the tools we made available to it.

If the model receives a prompt like `“what is the weather in Paris?”` in an API request, it could respond to that prompt with a tool call for the `get_weather tool`, with `Paris` as the location argument.


2. Execute function call

```mermaid  
flowchart LR
    classDef class1 fill:#2a9d8f, stroke:#2a9d8f, stroke-width: 2px, color:#ffffff
    classDef class3 fill:#ce6494, stroke:#f4a261, stroke-width: 2px, color:#000000
    classDef code fill:#000000, stroke:#ffffff, stroke-width: 2px, color:#ffffff
    classDef json fill:#ffffff, stroke:#58a6ff, stroke-width: 2px, color:#000000

    F["<code style="color:#53ff45">find_teddy_bear(location)</code>" ]:::code
    Backend:::class3
    J["{<code>'name':'Teddy',...}</code>"]:::json
    F --> Backend
    Backend --> J
```

A <span style="color:red"><strong>function call output</strong></span> or tool call output refers to the <u>response a tool generates using the input from a model’s tool call</u>. 

The tool call output can either be structured JSON or plain text, and it should contain a reference to a specific model tool call (referenced by `call_id` in the examples to come). To complete our weather example:

In the example of the weather in Paris, the tool call output might return a JSON object (for example, `{"temperature": "25", "unit": "C"}`, indicating a current temperature of 25 degrees), Image contents, or File contents.

1. LLM uses the call resutls to generate response

```mermaid  
flowchart LR
    classDef class1 fill:#2a9d8f, stroke:#2a9d8f, stroke-width: 2px, color:#ffffff
    classDef class3 fill:#ce6494, stroke:#f4a261, stroke-width: 2px, color:#000000
    classDef code fill:#000000, stroke:#ffffff, stroke-width: 2px, color:#ffffff
    classDef json fill:#ffffff, stroke:#58a6ff, stroke-width: 2px, color:#000000

    
    J["{<code>'name':'Teddy',...}</code>"]:::json
    LLM:::class2
    A[Response]:::class1
    J --> LLM --> A
```

We then send all of the tool definition, the original prompt, the model’s tool call, and the tool call output back to the model to finally receive a text response like:



### API function structure

A typical API function is a Python implementation with a method that is exactly the name the LLM will use to identify it.

```python
from dataclasses import dataclass
from geopy.distance import geodesic
import requests

@dataclass
class TeddyBearInfo:
 name: str
 distance_meters: float
 mood: str
 message: str

def find_teddy_bear(location: tuple[float, float]) -> TeddyBearInfo:
 """
 Finds the nearest teddy bear to the given GPS coordinates.
 Parameters:
 location: A (latitude, longitude) pair representing the user's current
 location.
 Returns:
 TeddyBearInfo: Information about the nearest teddy bear found.
 """
 # Call API to get the closest teddy bear
 user_lat, user_lon = location
 api_url = "https://api.to.teddy.bears.com/v1/closest"
 try:
    response = requests.get(
        api_url,
        params={"latitude": user_lat, "longitude": user_lon},
        timeout=5
    )
    response.raise_for_status()
    closest_teddy_bear = response.json()
 except requests.RequestException as e:
 raise RuntimeError(f"Failed to fetch teddy bear data from API: {e}")
```

```python
# Extract coordinates from API response
 bear_lat, bear_lon = closest_teddy_bear["coords"]
 # Compute distance to the bear using geopy (returns distance in meters)
 distance = geodesic((user_lat, user_lon), (bear_lat, bear_lon)).meters
 return TeddyBearInfo(
    name=closest_teddy_bear["name"],
    distance_meters=round(distance, 2),
    mood=closest_teddy_bear["mood"],
    message=f"{closest_teddy_bear['name']} is {closest_teddy_bear['mood']} "
        f"and only {round(distance, 2)} meters away!"
 )

```

* The <u>method documentation</u>  is given as input to the LLM, so that it can know what it does and the I/O parameters
* The implementation is not known to the LLM
* The parameters have to be interpretable to the LLM so they should be <u>readable</u> (the `TeddyBearInfo` structure makes clear what is the name/intent of each parameter)

### API functions 

Information retrieval

* <span style="color:red"><strong>WebSearch</strong></span>: shown by models with `Searching the web`, `Searching 5 websites` etc..
  
* <span style="color:red"><strong>Weather, stocks, trackers</strong></span>:
  
* <span style="color:red"><strong>Codebase</strong></span>: github

Computation

* <span style="color:red"><strong>Calculations</strong></span>: LLM prediction can also give the result of a computation from the input, but it is not deterministic neither efficient. The LLM could predict inputs and calls to some calculation API tool
  
* <span style="color:red"><strong>Code execution</strong></span>: typically Python code. For instance a plot generation in the answer can be achieved by a call to a plotter API function
  
Actions

* <span style="color:red"><strong>email send</strong></span>:
  
* <span style="color:red"><strong>script execution</strong></span>:

## Train LLMs to use tools

### **1\. Historical Approach: Supervised Fine-Tuning (SFT)**

Historically, tool-calling capabilities were <u>baked directly into model weights</u> via **Supervised Fine-Tuning (SFT)** using next-token prediction. 

This process relied on two distinct stages of training examples:

* **Stage 1 — Tool Argument Prediction:** Training pairs consisting of user queries and function API definitions, where the model was trained to <u>predict the exact tool call and its required input arguments</u> 

```mermaid  
flowchart LR
    classDef class1 fill:#2a9d8f, stroke:#2a9d8f, stroke-width: 2px, color:#ffffff
    classDef class3 fill:#ce6494, stroke:#f4a261, stroke-width: 2px, color:#000000
    classDef code fill:#000000, stroke:#ffffff, stroke-width: 2px, color:#ffffff
    classDef json fill:#ffffff, stroke:#58a6ff, stroke-width: 2px, color:#000000

    
    I["<code>[function APIs]</code><br>Find a bear in Paris"]:::json
    LLM["LLM (sft)"]:::class2
    A["<code>location=(48.12,33.44)</code><br>with <code>find_teddy_bear()</code>"]:::class1
    I -. training set .-> LLM --> A
    I -. expected .-> A
```

* **Stage 2 — Natural Language Translation:** Training pairs that took structured, interpretable backend outputs (such as enums or class objects) and taught the model to translate them back into natural language for the end user.

```mermaid  
flowchart LR
    classDef class1 fill:#2a9d8f, stroke:#2a9d8f, stroke-width: 2px, color:#ffffff
    classDef class3 fill:#ce6494, stroke:#f4a261, stroke-width: 2px, color:#000000
    classDef code fill:#000000, stroke:#ffffff, stroke-width: 2px, color:#ffffff
    classDef json fill:#ffffff, stroke:#58a6ff, stroke-width: 2px, color:#000000

    
    I["<code>{'name':'Teddy',...}</code>"]:::json
    LLM["LLM (sft)"]:::class2
    A["The bear in Paris is ..."]:::class1
    I -. training set .-> LLM --> A
    I -. expected .-> A
```

The <span style="color:red"><strong>problem is scalability</strong></span>.

What happens when:
- A new API is introduced?
- An existing API changes its parameters?
- A completely different tool becomes available?
- The model needs to interact with an unfamiliar database?

---

### **2\. The Shift to In-Context Prompting**

Today, specific tool calls are **no longer baked into model weights**. Instead:

* Instead of teaching the model every possible tool, <span style="color:red"><strong>post-training focuses on teaching general capabilities</strong></span>:Writing Python code, Understanding function signatures, Constructing structured arguments, Decomposing computational problems, Handling structured input and output, Debugging errors,  Reasoning about program execution..

> Therefore, given a task and an available function with a known interface, LLM can figure out how to invoke that function and interpret its result.


* Tool usage is driven dynamically via **in-context prompting** by providing function signatures, argument types, and docstrings directly in the context window.

```mermaid  
flowchart LR
    classDef class1 fill:#2a9d8f, stroke:#2a9d8f, stroke-width: 2px, color:#ffffff
    classDef class3 fill:#ce6494, stroke:#f4a261, stroke-width: 2px, color:#000000
    classDef note fill:#ffd60a, stroke:#fb8500, stroke-width: 2px, color:#000000
    classDef code fill:#000000, stroke:#ffffff, stroke-width: 2px, color:#ffffff
    classDef json fill:#ffffff, stroke:#58a6ff, stroke-width: 2px, color:#000000


    
    A["`<pre style='text-align:left; font-family:monospace; margin:0;'>def query_database(
    sql: str,
    database: str
) -> list[dict]:
    &quot;&quot;&quot;
    Execute a SQL query against a database.
    Returns rows as structured dictionaries.
    &quot;&quot;&quot;</pre>`"]:::class1
    B["Find the five customers with the highest revenue."]:::class1
    LLM["LLM"]:::class3
    CW>The two inputs will be part of the context window of the model]:::note
    RC>The model determines that a database query is appropriate and constructs the arguments.]:::note
    R["`Reasoning<br><pre style='text-align:left; font-family:monospace; margin:0;'>{
        &quot;sql: &quot;SELECT customer_id,
                        SUM(revenue) AS total
                FROM sales
                GROUP BY customer_id
                ORDER BY total DESC
                LIMIT 5&quot;,
        &quot;database&quot;: &quot;sales_db&quot;
        }</pre>`"]:::code
    T["`Tool execution<br><pre style='text-align:left; font-family:monospace; margin:0;'>   query_database(...)
        |
        v
Database engine</pre>`"]:::code

    TR["`Structured tool response <br><pre style='text-align:left; font-family:monospace; margin:0;'>[
  {&quot;customer_id&quot;: 101, &quot;total&quot;: 95000},
  {&quot;customer_id&quot;: 205, &quot;total&quot;: 87000}
]</pre>`"]:::code
    O["Response<br>Customer 101 has the highest revenue..."]:::class1

    A ==> LLM
    B ==> LLM
    LLM ==> R
    R ==> T
    T ==> TR
    TR==>O
    CW --> A
    CW --> B
    RC--> R
    
```

> By manipulating the context-window we can change tools without trianing the model weights


---

### **3\. Automated Prompt Optimization via Steering Models**

Because tool usage now relies heavily on tool descriptions rather than updating model weights, "training" often means coaching the model by optimizing its tool descriptions:

* **Dataset &amp; Expert Labels:** Developers curate a set of representative user queries paired with expert ground-truth target responses.
* **Feedback Loop:** The target model generates outputs using its current tool descriptions.
* **Steering LLM:** A secondary "steering" LLM compares the target model's actual output against the expected ground-truth label, iteratively <u>rewriting and refining the tool descriptions in the prompt</u> until the model consistently produces the desired response.

```mermaid
flowchart LR
    D["Representative user queries<br>+ expert ground-truth responses"] --> T["Target model"]
    P["Refined tool descriptions"] --> T
    T --> O["Generated output"]
    O --> S["Steering LLM"]
    D --> S
    S --> C{"Matches ground truth?"}
    C -- No: refine --> P
    C -- Yes --> R["Desired response produced consistently"]
```

## Tool selection 

**Conflicts in functions APIs**

Due to the vastity of APIs available to the LLM, there might be overlaps for specific tasks: for the same prompt a Docs API or a Google Drive call could be used to generate the answer

Conflicts can be <span style="color: green;"><strong>benign</strong></span>

![alt text](img/benign_conflict.png)

or non benign due to a misinterpretation of the prompt (`list_files` or using GPS via `find_teddy_bear`)

![alt text](img/misinterpreted.png)

Tool selection

![alt text](img/tool_selection.png)


* **user profile**: base selection of a certain use profile (engineer, architect, surgeon)
* **settings**: potentially manually select the preferred tools to use per-user
* **memory**, conversation: stored interactions and context could be the base for the selection of the tools

* **router**: lightweight LLM trained to extract list of selected tools

The resulting APIs list can be added to the context windows of the main LLM at inference time

## Standardized with MCP (Model Context Protocol)

> The protocol solves the problem of having to implement a standardized way of tool calling for multiple AI applications (models, IDEs etc..) aimed to use resusable functionalities. 

MCP as a `USB-C` interface for AI applications: instead of implementing a different integration for every database, filesystem, API, or service, an AI application can connect to an MCP server through a <span style="color: red;"><strong>common protocol</strong></span>.

![alt text](img/mcp_example.png)

### MCP server

The <span style="color: red;"><strong>MCP server</strong></span> acts as an adapter between the AI application and the underlying systems.

An MCP server exposes three main types of capabilities/<span style="color: red;"><strong>buckets</strong></span>:
1. <u>TOOLS</u> – Actions the LLM can execute. 
2. <u>PROMPTS</u> – Reusable prompt templates that guide the LLM.
3. <u>RESOURCES</u> – Data and contextual information the LLM can read.

EXAMPLE: 

Let's imagine an MCP server called `company-support` that provides access to an internal support system.

### TOOLS

| Tool | Description |
|---|---|
| `search_tickets` | Search support tickets |
| `get_ticket` | Retrieve a ticket |
| `close_ticket` | Close a ticket |
| `create_ticket` | Create a new ticket |

A tool has:
- A name.
- A description explaining what it does.
- An input schema describing its arguments.
- An implementation executed by the MCP server.

Example tool definition (simplified):

```
{
  "name": "search_tickets",
  "description": "Search support tickets",
  "inputSchema": {
    "type": "object",
    "properties": {
      "status": {
        "type": "string"
      },
      "assignee": {
        "type": "string"
      }
    },
    "required": ["status"]
  }
}
```

As example the user inputs `Find all open tickets assigned to Alessandro.`, the client `company-support` 
(MCP client) sends a `tools/call` request to the MCP server for `search_tickets` with the input

```json
{
  "status": "open",
  "assignee": "Alessandro"
}
```

The <u>MCP server execute the call </u> to the requested tool and returns the output to the client

```json
{
  "tickets": [
    {
      "id": 101,
      "title": "Login failure",
      "status": "open"
    },
    {
      "id": 105,
      "title": "Database timeout",
      "status": "open"
    }
  ]
}
```

the receiving LLM produces the response in natural language like `Alessandro has open tickets 101 and 105 assigned` 

### PROMPTS

Prompts are predefined templates that help users and applications perform common tasks consistently.

Supppose to have the `analyze_incident` prompt in the example system (Its purpose is to guide the LLM through a structured incident investigation.)

```json
You are a senior support engineer.

Analyze the following incident:

Ticket ID: {ticket_id}

Follow these steps:
1. Identify the problem.
2. Analyze the probable root cause.
3. Identify related tickets.
4. Suggest remediation steps.
5. Produce a concise incident report.
```

The prompt provides a parameter `ticket_id` used in the client as

```json
{
  "name": "analyze_incident",
  "arguments": {
    "ticket_id": "101"
  }
}
```

The server returns the prompt messages, which the client can include in the LLM conversation.

The LLM then uses these instructions to perform the analysis.

Important distinction: <span style="color: red;"><strong>A prompt is not an executable operation. It provides reusable instructions to the LLM</strong></span>.

### RESOURCES – Information the LLM can access

Resources expose contextual data through the MCP server.

Think of them as standardized, addressable data sources.

For example, the support MCP server might expose:

| Resource URI | Description |
|---|---|
| `company://docs/support-policy` | Support policies |
| `company://docs/architecture` | System architecture |
| `company://tickets/101` | Ticket 101 details |
| `company://metrics/availability` | Service availability |

The MCP client calls the Server with the URI and gets the requested resources back from the client

The MCP client can provide this information to the LLM as context.

The LLM can then use it when answering questions or analyzing incidents.

Important distinction: <span style="color: red;"><strong>Resources provide information; they do not represent operations to execute</strong></span>.

### MCP flow example

User prompt: `Investigate ticket 101, check our support policy, and suggest how to resolve it.`

![alt text](img/mcp_flow.png)


## Prompt caching for costs optimization

Tool calling requires additional token consumption for 
doc chunks, tool definition, chunk context; all of these are added to the <u>context window so that means more token consumption and therefore more costs for the model</u>.

Many models change 10x-40x less costs for chached prompts; 
each model plan defines a TTL for prompt caching so that re-applying the same prompt withing that time range gets a cache hit. 

Suppose the context window is composed of 

```mermaid
flowchart LR
  classDef success fill:#d4edda, stroke:#28a745, color:#155724;

    c1[User prompt] --> Sub1

    subgraph Sub1 [Context Window]
        direction LR
        n1[Tool Definition]
        n2[User context]
        n3[User prompt]
    end

```

The cache hit can be used for fixed parts of the windows context.



* Tool definition is the result of the tool selection phase and we consider them fixed for multiple user prompt
* User context contains info about the user (GPS position, current time, preferences) that might be useful for tool arguments extractions (they can be periodically renewed)

> The model user does not see the entire context window. The model exposes only the user prompt part

## Agent Harness

> The combination of an <span style="color: red;"><strong>LLM model</strong></span> (the <u>brain</u>) and the <span style="color: red;"><strong>surrounding</strong></span> anabling the model to observe the environment and maked actions on it (<u>body and nervous system</u>)

![alt text](img/harness_schema.png)

## ReAct (Reason and Act)

> Paradigm allowing a harness to solve tasks in a reactive way

It is made of a loop 

![alt text](img/react.png)

A typical ReAct cycle looks like

```
Thought: What should I investigate?
Action: kubectl get pods
Observation: Pod is in CrashLoopBackOff

Thought: I need to understand why it is restarting.
Action: kubectl logs
Observation: Failed to connect to database

Thought: This looks like a database connectivity issue.
Action: kubectl describe pod
Observation: Database connection configuration is present.

Thought: I have enough evidence to identify the likely cause.
Final Answer: ...
```

## Harnes with React example

### Scenario

> "Investigate why my Kubernetes application `olo-kor-api` in namespace `olo-kor-el-ont` is failing, identify the root cause, and suggest a fix."

### Architecture

![alt text](img/harnes-react-arch.png)

### Step 1: first ReAct iteration

* **LLM (Thought)**: I need to understand the health of the application. First, inspect all pods in the namespace.

* **LLM (Action)**: `kubectl get pods -n olo-kor-el-ont`

* **Harness responsibilities**:
1. Receives the tool call.
2. Checks whether kubectl is an available tool.
3. Checks execution permissions.
4. Executes the command.
5. Captures stdout and stderr.
6. Returns the observation to the LLM.

* **Observation**: 
```
NAME              READY   STATUS
olo-kor-api-7c8f9 0/1     CrashLoopBackOff
olo-kor-api-7c8f10 1/1    Running
postgres-0        1/1     Running
```

### Step 2: second ReAct iteration

* **LLM (Thought)**: One replica is crashing. The database pod `postgres-0` is running, so I should inspect the application logs before assuming the database itself is unhealthy.

* **LLM (Action)**: `kubectl logs olo-kor-api-7c8f9 \
  -n olo-kor-el-ont --previous`

* **Harness action resolution**

* **Observation**

```
ERROR HikariPool-1
Connection attempt failed.

Caused by:
java.net.UnknownHostException:
postgres-service
```

### Step 3: third ReAct iteration

* **LLM (Thought)**: The application cannot resolve `postgres-service`. I should check whether this Kubernetes Service exists.

* **LLM (Action)**: `kubectl get svc -n olo-kor-el-ont`

* **Harness action resolution**

* **Observation**
```
NAME                  TYPE
postgres-db-service   ClusterIP
olo-kor-api-service   ClusterIP
```

### Step 4: fourth ReAct iteration

* **LLM (Thought)**: I have a likely root cause. I should inspect the Deployment environment variables to establish whether the application is configured with the incorrect hostname.

* **LLM (Action)**: `kubectl get deployment olo-kor-api \
  -n olo-kor-el-ont -o yaml`

* **Harness action resolution**

* **Observation**
```
env:
  - name: DB_HOST
    value: postgres-service
```

*** Step 5 – Final response

The LLM produces a conclusion based on the observations:

_Root cause identified_

The Deployment references `postgres-service`, but the actual Kubernetes Service is `postgres-db-service`.

_Suggested fix_:
```
env:
  - name: DB_HOST
    value: postgres-db-service
```


Recommended next steps:
1. Update the Deployment configuration or the corresponding ConfigMap.
2. Deploy the corrected configuration.
3. Verify that the application resolves the hostname and connects to PostgreSQL.


## A2A (Agent to Agent) standard

Lo standard A2A (Agent2Agent) è un protocollo aperto per far comunicare, scoprire e coordinare tra loro agenti AI costruiti su framework, linguaggi o piattaforme diverse—oggi ospitato dalla Linux Foundation dopo il lancio iniziale di Google nell'aprile 2025; puoi iniziare a implementarlo consultando la documentazione ufficiale del protocollo A2A.

Come funziona in breve

• Ruoli principali: un A2A Client avvia la richiesta e un A2A Server (agente remoto) espone l'endpoint per eseguire il lavoro.
• Discovery (Agent Card): l'agente remoto pubblica un documento JSON con identità, skill, endpoint e requisiti di autenticazione (spesso su percorsi ben noti).
• Modello dati: gira intorno a Task (con ciclo di vita e stato), Message, Part (testo, file, dati strutturati) e Artifact (risultati prodotti).
• Trasporto e aggiornamenti: usa HTTPS con JSON-RPC 2.0 (e supporto a gRPC/schemi definiti), supportando sia il polling sia lo streaming tramite Server-Sent Events (SSE) e notifiche push per task lunghi.
• Sicurezza: si appoggia a TLS, JWT, OpenID Connect e schemi in stile OpenAPI, mantenendo "opachi" memoria e ragionamento interno degli agenti.

A2A vs MCP

• A2A serve per la delega e il coordinamento tra agenti (soprattutto oltre confini di servizio, team o azienda).
• MCP (Model Context Protocol) serve a collegare un agente a strumenti, API e fonti dati.

Quando ha senso usarlo (e quando no)

• Ha senso quando hai microservizi separati, agenti di fornitori terzi o cicli di rilascio indipendenti.
• Meno indicato per agenti nello stesso processo gestiti dallo stesso team, dove la latenza di rete e la complessità operativa non ripagano.


https://youtu.be/nU2a2lm6vDE?t=4722




