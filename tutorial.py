import os
import subprocess
import sys
from getpass import getpass
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from pinecone import Pinecone
from langchain_pinecone import PineconeVectorStore
from langchain_anthropic import ChatAnthropic
from langchain_tavily import TavilySearch
from typing import List, Literal
from typing_extensions import TypedDict
from pydantic import BaseModel, Field
from langchain_core.documents import Document
from langgraph.graph import StateGraph, START, END
from IPython.display import Image, display


## API KEYS
try:
    from dotenv import load_dotenv

    load_dotenv()
except Exception:
    pass

if not os.getenv("ANTHROPIC_API_KEY"):
    os.environ["ANTHROPIC_API_KEY"] = getpass("Enter ANTHROPIC_API_KEY: ")

if not os.getenv("TAVILY_API_KEY"):
    os.environ["TAVILY_API_KEY"] = getpass("Enter TAVILY_API_KEY: ")

if not os.getenv("PINECONE_API_KEY"):
    os.environ["PINECONE_API_KEY"] = getpass("Enter PINECONE_API_KEY: ")

# print("CLAUDE_API_KEY configured: ", bool(os.getenv("CLAUDE_API_KEY")))
# print("TAVILY_API_KEY configured: ", bool(os.getenv("TAVILY_API_KEY")))
# print("PINECONE_API_KEY configured: ", bool(os.getenv("PINECONE_API_KEY")))


## LOAD DOCUMENTS FOR KNOWLEDGE BASE
SOURCE_URL = "https://docs.langchain.com/oss/python/langgraph/agentic-rag"

loader = WebBaseLoader(
    web_paths=(SOURCE_URL,),
    requests_kwargs={
        "headers": {"User-Agent": "Mozilla/5.0 Agentic-RAG-Industry-Demo"}
    },
)

raw_docs = loader.load()

# print("Loaded documents: ", len(raw_docs))
# print("Source: ",raw_docs[0].metadata.get("source"))
# print("\nPreview:\n")
# print(raw_docs[0].page_content[:1500])

## SPLIT DOCUMENTS INTO CHUNKS
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000, chunk_overlap=150, add_start_index=True
)

chunks = splitter.split_documents(raw_docs)

# print("Total chunks: ", len(chunks))
# print("\nFirst Chunk Preview\n")
# print(chunks[0].page_content[:900])

## Create Free Local Embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    encode_kwargs={"normalize_embeddings": True},
)

sample_vector = embeddings.embed_query("What is Agentic RAG?")
# print("Embedding dimensions: ", len(sample_vector))

## CREATING A VECTOR DATABASE

INDEX_NAME = "industry-agentic-rag-kb"
NAMESPACE = "langgraph-agentic-rag"

# # Connect to Pinecone
# pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])

# # Create the index only if it does not already exist.
# existing_indexes = [index_info["name"] for index_info in pc.list_indexes()]

# if INDEX_NAME not in existing_indexes:
#     pc.create_index(
#         name=INDEX_NAME,
#         dimension=384,       # all-MiniLM-L6-v2 embedding dimension
#         metric="cosine",
#         spec=ServerlessSpec(
#             cloud="aws",
#             region="us-east-1",
#         ),
#     )

#     while not pc.describe_index(INDEX_NAME).status["ready"]:
#         time.sleep(1)

# # print("Pinecone index ready: ", INDEX_NAME)

# vectorstore = PineconeVectorStore.from_documents(
#     documents = chunks,
#     embedding = embeddings,
#     index_name = INDEX_NAME,
#     namespace = NAMESPACE,
# )

# retriever = vectorstore.as_retriever(
#     search_kwargs = {
#         "k": 4,
#         "namespace": NAMESPACE,
#     }
# )

# print("Pinecone vector database and retriever are ready.")

## LOADING AN EXISTING VECTOR DATABASE

# Connect to Pinecone
pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])

# Load existing Pinecone index
index = pc.Index(INDEX_NAME)

# Connect existing index with LangChain
vectorstore = PineconeVectorStore(
    index=index,
    embedding=embeddings,
    namespace=NAMESPACE,
)

# Create retriever
retriever = vectorstore.as_retriever(
    search_kwargs={
        "k": 4,
        "namespace": NAMESPACE,
    }
)

# print("Existing Pinecone index loaded:", INDEX_NAME)

## TESTING PRIVATE KB RETRIEVAL

test_question = "What happens if retrieved documents are not relevant in Agentic RAG?"

kb_docs = retriever.invoke(test_question)

# for i, doc in enumerate(kb_docs,1):
#     print(f'\n---KB Result {i}---')
#     print("Source: ", doc.metadata.get("source"))
#     print(doc.page_content[:700])

## INITIALIZING LLM (CLAUDE HERE)

llm = ChatAnthropic(model="claude-sonnet-5-5", max_tokens=4096)

messages = [
    ("human", "Explain Agentic RAG in one sentence."),
]

response = llm.invoke(messages)

# print(response.content)

## INITIALIZING WEB SEARCH (TAVILY HERE)

web_search = TavilySearch(
    max_search=5, topic="general", include_answer=True, include_raw_content=False
)


## BUILDING DEFINED DATA STRUCTURE


class RouteDecision(BaseModel):
    route: Literal["kb", "direct"] = Field(
        description=(
            "Use kb for questions needing Agentic RAG docs; "
            "direct for greetings/simple chat."
        )
    )


class EvidenceGrade(BaseModel):
    grade: Literal["good", "weak"] = Field(
        description=(
            "good means evidence can answer the question; "
            "weak means not enough evidence."
        )
    )


class AgentState(TypedDict):
    question: str
    current_query: str
    kb_docs: List[Document]
    web_results: str
    kb_grade: str
    web_grade: str
    answer: str
    source_used: str
    retry_count: str


## NODE 1 - Route the Question
router_llm = llm.with_structured_output(RouteDecision, method="json_schema")


def route_question(state: AgentState):
    question = state["question"]

    decision = router_llm.invoke(f"""
    You are a router for an Agentic RAG assistant.

    Route to "kb" if the user asks about:
    - Agentic RAG
    - LangGraph Agentic RAG workflow
    - retrieval grading
    - query rewriting
    - RAG architecture
    - retriever tools
    - web fallback in RAG

    Route to "direct" only for greetings, thanks, or very simple conversation.

    Question:
    {question}

    Return your response as valid JSON.
    Example:
    {{"route": "kb"}}
    """)
    print("[Router]", decision.route)

    return {"current_query": question, "source_used": decision.route}


## NODE 2 - Retrieve the KB
def route_after_router(state: AgentState) -> Literal["retrieve_kb", "direct_answer"]:
    if state["source_used"] == "kb":
        return "retrieve_kb"
    else:
        return "direct_answer"


def retrieve_kb(state: AgentState):
    query = state["current_query"]
    docs = retriever.invoke(query)
    print(f"[KB Retriever] Query: {query}")
    print(f"[KB Retriever] Retrieved: {len(docs)} chunks")

    return {"kb_docs": docs}


## NODE 3 - Grade Private KB Evidence

kb_grader_llm = llm.with_structured_output(EvidenceGrade, method="json_schema")


def grade_kb_evidence(state: AgentState):
    question = state["question"]

    context = "\n\n".join(
        f"Source: {doc.metadata.get('source')}\n{doc.page_content}"
        for doc in state["kb_docs"]
    )

    grade = kb_grader_llm.invoke(f"""
You are an evidence grader.

Question:
{question}

Private KB evidence:
{context}

Can this private KB evidence answer the question?
Return "good" if it can answer.
Return "weak" if it cannot answer or is incomplete.

Return your response as valid JSON.
Example:
{{"grade": "good"}}
""")

    print("[KB Grader]", grade.grade)
    return {"kb_grade": grade.grade}


def decide_after_kb_grade(
    state: AgentState,
) -> Literal["generate_from_kb", "search_web"]:
    if state["kb_grade"] == "good":
        return "generate_from_kb"
    else:
        return "search_web"


## NODE 4 - Tavily Web Search Fallback
def search_web(state: AgentState):
    query = state["current_query"]

    print(f"Tavily Search Query: {query}")

    result = web_search.invoke({"query": query})

    # Tavily can return dict/list structures depending on package version.
    # Convert it into readable text for grading and generation.

    if isinstance(result, dict):
        answer = result.get("answer", "")
        results = result.get("results", "")
        lines = []
        if answer:
            lines.append(f"Tavily answer: {answer}")

        for item in results:
            title = item.get("title", "")
            url = item.get("url", "")
            content = item.get("content", "")
            lines.append(f"Title: {title}\nURL: {url}\nContent: {content}")

        web_text = "\n\n".join(lines) if lines else str(result)
    else:
        web_text = str(result)

    print("[Tavily Search] Results characters:", len(web_text))

    return {"web_results": web_text, "source_used": "web"}


## NODE 5 - Grade the Web Evidence

web_grader_llm = llm.with_structured_output(EvidenceGrade, method="json_schema")


def grade_web_evidence(state: AgentState):
    question = state["question"]
    web_results = state["web_results"]

    grade = web_grader_llm.invoke(f"""
You are an evidence grader.

Question:
{question}

Web search evidence:
{web_results}

Can this web evidence answer the question?
Return "good" if it can answer.
Return "weak" if it cannot answer or is incomplete.

Return your response as valid JSON.
Example:
{{"grade": "good"}}
""")

    print("[Web Grader]", grade.grade)

    return {"web_grade": grade.grade}


MAX_RETRIES = 1


def decide_after_web_grade(
    state: AgentState,
) -> Literal["generate_from_web", "rewrite_query", "answer_insufficient"]:
    if state["web_grade"] == "good":
        return "generate_from_web"

    if state["retry_count"] < MAX_RETRIES:
        return "rewrite_query"

    return "answer_insufficient"


## NODE 6 - Rewrite the Query


def rewrite_query(state: AgentState):
    question = state["question"]
    retry_count = state["retry_count"] + 1

    rewritten = llm.invoke(f"""
Rewrite the question for better retrieval and web search.

Rules:
- Preserve original intent.
- Make it specific and search-friendly.
- Do not answer.
- Return only the rewritten query.

Original question:
{question}
""").content.strip()

    print("[Rewriter]", rewritten)

    return {"current_query": rewritten, "retry_count": retry_count}


## NODE 7 - Generate from Private KB


def generate_from_kb(state: AgentState):
    question = state["question"]

    context = "\n\n".join(
        f"[KB Source: {doc.metadata.get('source')}]\n{doc.page_content}"
        for doc in state["kb_docs"]
    )

    answer = llm.invoke(f"""
You are a technical instructor.

Answer using ONLY the private KB context.

Rules:
- Beginner-friendly explanation.
- Do not invent unsupported details.
- Mention that the answer is based on the private KB.
- Include source type: Private KB.

Question:
{question}

Private KB context:
{context}
""").content

    return {"answer": answer, "source_used": "private_kb"}


## NODE 8 - Generate from Web


def generate_from_web(state: AgentState):
    question = state["question"]
    web_context = state["web_results"]

    answer = llm.invoke(f"""
You are a technical instructor.

The private KB was insufficient, so web search was used.

Answer using ONLY the web search context.

Rules:
- Beginner-friendly explanation.
- Do not invent unsupported details.
- Mention that the answer is based on Tavily web search.
- Include source type: Web Search.
- If URLs are present in context, include the most useful URLs.

Question:
{question}

Web search context:
{web_context}
""").content

    return {"answer": answer, "source_used": "web_search"}


## NODE 9 - Direct Answer


def direct_answer(state: AgentState):
    question = state["question"]

    answer = llm.invoke(f"""
    Respond briefly and naturally

    Message:
    {question}
    """).content

    return {"answer": answer, "source_used": "direct"}


## NODE 10 - Insufficient Evidence Answer

def answer_insufficient(state: AgentState):
    answer = (
        "I could not find enough reliable evidence in the private knowledge base "
        "or the web search results to answer this confidently. "
        "Please provide more specific documents or rephrase the question."
    )

    return{
        "answer": answer,
        "source_used": "insufficient_evidence"
    }

## BUILDING LANGGRAPH WORKDLOW

workflow = StateGraph(AgentState)

workflow.add_node("route_question", route_question)
workflow.add_node("retrieve_kb", retrieve_kb)
workflow.add_node("grade_kb_evidence", grade_kb_evidence)
workflow.add_node("search_web", search_web)
workflow.add_node("grade_web_evidence", grade_web_evidence)
workflow.add_node("rewrite_query", rewrite_query)
workflow.add_node("generate_from_kb",generate_from_kb)
workflow.add_node("generate_from_web",generate_from_web)
workflow.add_node("direct_answer",direct_answer)
workflow.add_node("answer_insufficient",answer_insufficient)

workflow.add_edge(START,"route_question")

workflow.add_conditional_edges(
    "route_question",
    route_after_router
)

workflow.add_edge("retrieve_kb", "grade_kb_evidence")

workflow.add_conditional_edges(
    "grade_kb_evidence",
    decide_after_kb_grade
)

workflow.add_edge("search_web", "grade_web_evidence")

workflow.add_conditional_edges(
    "grade_web_evidence",
    decide_after_web_grade,
    {
        "generate_from_web": "generate_from_web",
        "rewrite_query": "rewrite_query",
        "answer_insufficient": "answer_insufficient",
    }
)

workflow.add_edge("rewrite_query", "retrieve_kb")

workflow.add_edge("direct_answer", END)
workflow.add_edge("generate_from_kb", END)
workflow.add_edge("generate_from_web", END)
workflow.add_edge("answer_insufficient", END)

app = workflow.compile()

# print("Industry-style Agentic RAG graph compiled")


## VISUALIZE THE GRAPH

# try:
#     png_bytes = app.get_graph().draw_mermaid_png()
#     graph_path = "graph.png"
#     with open(graph_path, "wb") as f:
#         f.write(png_bytes)
#     print(f"Graph saved to {graph_path}")
#     try:
#         display(Image(png_bytes))  # renders inline when run in Jupyter
#     except Exception:
#         pass
#     if sys.platform == "darwin":
#         subprocess.run(["open", graph_path], check=False)  # opens in Preview
# except Exception as e:
#     print("Graph visualization is optional. The graph can still run.")
#     print("Reason", e)


def ask_agent(question: str):
    initial_state: AgentState = {
        "question": question,
        "current_query": question,
        "kb_docs": [],
        "web_results": "",
        "kb_grade": "",
        "web_grade": "",
        "answer": "",
        "source_used": "",
        "retry_count": 0,
    }

    result = app.invoke(initial_state)

    print("\n" + "=" * 90)
    print("QUESTION:")
    print(question)
    print("\nSOURCE USED:")
    print(result["source_used"])
    print("\nFINAL ANSWER:")
    print(result["answer"])
    print("=" * 90)

    return result


# result = ask_agent(
#     "In Agentic RAG, what happens when retrieved documents are not relevant?"
# )

# result = ask_agent(
#     "What is Tavily Search and why is it useful for AI agents and RAG workflows?"
# )

# result = ask_agent("Hello, how are you?")

result = ask_agent(
    "What is the current LangChain Tavily package used for Python web search integration?"
)
