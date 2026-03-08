import json
import os
import re
from typing import Any

from aidial_client import AsyncDial
from aidial_sdk.chat_completion import Message, Role
from langchain_text_splitters import RecursiveCharacterTextSplitter

from task.tools.base import BaseTool
from task.tools.models import ToolCallParams
from task.tools.rag.document_cache import DocumentCache
from task.utils.dial_file_conent_extractor import DialFileContentExtractor

# TODO: provide system prompt for Generation step
_SYSTEM_PROMPT = """
You are a helpful assistant that answers questions based on the provided document content.
Use only the information from the document chunks provided to answer the user's question.
If the information is not available in the provided chunks, say so clearly.
Be concise but comprehensive in your answers.
"""


class RagTool(BaseTool):
    """
    Performs semantic search on documents to find and answer questions based on relevant content.
    Supports: PDF, TXT, CSV, HTML.
    """

    def __init__(self, endpoint: str, deployment_name: str, document_cache: DocumentCache):
        #TODO:
        # 1. Set endpoint
        # 2. Set deployment_name
        # 3. Set document_cache. DocumentCache is implemented, relate to it as to centralized Dict with file_url (as key),
        #    and indexed embeddings (as value), that have some autoclean. This cache will allow us to speed up RAG search.
        # 5. Create RecursiveCharacterTextSplitter as `text_splitter` with:
        #   - chunk_size=500
        #   - chunk_overlap=50
        #   - length_function=len
        #   - separators=["\n\n", "\n", ". ", " ", ""]
        self.endpoint = endpoint
        self.deployment_name = deployment_name
        self.document_cache = document_cache
        # Native embedding stacks may crash on some Python 3.13 environments.
        # Keep semantic path opt-in until runtime is stable.
        self.semantic_enabled = os.getenv("RAG_SEMANTIC_SEARCH", "0") == "1"
        self.model = None
        self.index_cls = None
        if self.semantic_enabled:
            import faiss
            from sentence_transformers import SentenceTransformer

            self.index_cls = faiss.IndexFlatL2
            self.model = SentenceTransformer('all-MiniLM-L6-v2', device='cpu')
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""]
        )

    @property
    def show_in_stage(self) -> bool:
        # TODO: set as False since we will have custom variant of representation in Stage
        return False

    @property
    def name(self) -> str:
        # TODO: provide self-descriptive name
        return "rag_search"

    @property
    def description(self) -> str:
        # TODO: provide tool description that will help LLM to understand when to use this tools and cover 'tricky'
        #  moments (not more 1024 chars)
        return "Search and answer questions based on document content using retrieval-augmented generation. Supports PDF, TXT, CSV, and HTML files. Provides relevant information from documents to answer user queries."

    @property
    def parameters(self) -> dict[str, Any]:
        # TODO: provide tool parameters JSON Schema:
        #  - request is string, description: "The search query or question to search for in the document", required
        #  - file_url is string, required
        return {
            "type": "object",
            "properties": {
                "request": {
                    "type": "string",
                    "description": "The search query or question to search for in the document"
                },
                "file_url": {
                    "type": "string",
                    "description": "URL of the document file to search in"
                }
            },
            "required": ["request", "file_url"]
        }


    async def _execute(self, tool_call_params: ToolCallParams) -> str | Message:
        #TODO:
        # 1. Load arguments with `json`
        # 2. Get `request` from arguments
        # 3. Get `file_url` from arguments
        # 4. Get stage from `tool_call_params`
        # 5. Append content to stage: "## Request arguments: \n"
        # 6. Append content to stage: `f"**Request**: {request}\n\r"`
        # 7. Append content to stage: `f"**File URL**: {file_url}\n\r"`
        # 8. Create `cache_document_key`, it is string from `conversation_id` and `file_url`, with such key we guarantee
        #    access to cached indexes for one particular conversation,
        # 9. Get from `document_cache` by `cache_document_key` a cache
        # 10. If cache is present then set it as `index, chunks = cached_data` (cached_data is retrieved cache from 9 step),
        #     otherwise:
        #       - Create DialFileContentExtractor and extract text by `file_url` as `text_content`
        #       - If no `text_content` then appen to stage info about it ans return the string with the error that file content is not found
        #       - Create `chunks` with `text_splitter`
        #       - Create `embeddings` with `model`
        #       - Create IndexFlatL2 with `384` dimensions as `index` (more about IndexFlatL2 https://shayan-fazeli.medium.com/faiss-a-quick-tutorial-to-efficient-similarity-search-595850e08473)
        #       - Add to `index` np.array with created embeddings as type 'float32'
        #       - Add to `document_cache`
        # 11. Prepare `query_embedding` with model. You need to encode request as type 'float32'
        # 12. Through created index make search with `query_embedding`, `k` set as 3. As response we expect tuple of
        #     `distances` and `indices`
        # 13. Now you need to iterate through `indices[0]` and and by each idx get element from `chunks`, result save as `retrieved_chunks`
        # 14. Make augmentation
        # 15. Append content to stage: "## RAG Request: \n"
        # 16. Append content to stage: `ff"```text\n\r{augmented_prompt}\n\r```\n\r"` (will be shown as markdown text)
        # 17. Append content to stage: "## Response: \n"
        # 18. Now make Generation with AsyncDial (don't forget about api_version '025-01-01-preview, provide LLM with system prompt and augmented prompt and:
        #   - stream response to stage (user in real time will be able to see what the LLM responding while Generation step)
        #   - collect all content (we need to return it as tool execution result)
        # 19. return collected content
        arguments = json.loads(tool_call_params.tool_call.function.arguments)
        request = arguments["request"]
        file_url = arguments["file_url"]
        
        stage = tool_call_params.stage
        stage.append_content("## Request arguments: \n")
        stage.append_content(f"**Request**: {request}\n")
        stage.append_content(f"**File URL**: {file_url}\n")
        
        cache_document_key = f"{tool_call_params.conversation_id}_{file_url}"
        cached_data = self.document_cache.get(cache_document_key)
        
        if cached_data:
            index, chunks = cached_data
        else:
            extractor = DialFileContentExtractor(self.endpoint, tool_call_params.api_key)
            text_content = extractor.extract_text(file_url)
            
            if not text_content:
                stage.append_content("Error: File content not found\n")
                return "Error: File content not found"
            
            chunks = self.text_splitter.split_text(text_content)
            index = None
            if self.semantic_enabled and self.model and self.index_cls:
                embeddings = self.model.encode(chunks, convert_to_numpy=True).astype('float32')
                index = self.index_cls(384)
                index.add(embeddings)
            self.document_cache.set(cache_document_key, index, chunks)

        if self.semantic_enabled and self.model and index is not None:
            query_embedding = self.model.encode([request], convert_to_numpy=True).astype('float32')
            k = min(3, len(chunks))
            _distances, indices = index.search(query_embedding, k=k)
            retrieved_chunks = [chunks[idx] for idx in indices[0]]
        else:
            retrieved_chunks = self.__retrieve_lexical(request, chunks, 3)

        augmented_prompt = self.__augmentation(request, retrieved_chunks)
        
        stage.append_content("## RAG Request: \n")
        stage.append_content(f"```text\n{augmented_prompt}\n```\n")
        stage.append_content("## Response: \n")
        
        dial_client = AsyncDial(
            base_url=self.endpoint,
            api_key=tool_call_params.api_key,
            api_version="2025-01-01-preview"
        )
        
        chunks_response = await dial_client.chat.completions.create(
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": augmented_prompt}
            ],
            deployment_name=self.deployment_name,
            stream=True
        )
        
        content = ""
        async for chunk in chunks_response:
            if chunk.choices:
                delta = chunk.choices[0].delta
                if delta.content:
                    content += delta.content
                    stage.append_content(delta.content)
        
        return content

    def __augmentation(self, request: str, chunks: list[str]) -> str:
        #TODO: make prompt augmentation
        context = "\n\n".join(chunks)
        return f"Based on the following document content, please answer the question: {request}\n\nDocument content:\n{context}"

    def __retrieve_lexical(self, request: str, chunks: list[str], top_k: int) -> list[str]:
        query_terms = set(re.findall(r"\w+", request.lower()))
        if not query_terms:
            return chunks[:top_k]

        scored_chunks: list[tuple[int, int]] = []
        for idx, chunk in enumerate(chunks):
            terms = re.findall(r"\w+", chunk.lower())
            score = sum(1 for term in terms if term in query_terms)
            scored_chunks.append((score, idx))

        scored_chunks.sort(key=lambda item: item[0], reverse=True)
        best = [chunks[idx] for score, idx in scored_chunks[:top_k] if score > 0]
        if best:
            return best
        return chunks[:top_k]
