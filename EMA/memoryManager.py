from typing import List, Dict, Optional, Literal, Any, Union
import json
from datetime import datetime
import uuid
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import os
from abc import ABC, abstractmethod
from nltk.tokenize import word_tokenize
import pickle
import collections
from MemDecider import decide_content
import traceback
import sys
from litellm import completion
from utils import load_prompts
from path_loader import load_path_config

import nltk
nltk.data.path = load_path_config('memoryManager.py', 'NLTK_DATA_PATH', default=['path/need/be/set/in/hardcoded_paths.yaml'])

try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('wordnet')
    print("Find nltk success")
except LookupError:
    print("Not Find , please check NLTK ,or now downloading")
    nltk.download('punkt')
    nltk.download('wordnet')

PROMPT_FILE = load_path_config('memoryManager.py', 'PROMPT_FILE', default='path/need/be/set/in/hardcoded_paths.yaml')
prompts = load_prompts(PROMPT_FILE)
API_token = "sk-8d4f1dfc30a544aca80dce7e8cb0e907"

def simple_tokenize(text):
    return word_tokenize(text)

class BaseLLMBackend(ABC):
    def __init__(self):
        self.token_usage = 0
        self.api_call_count = 0

    @abstractmethod
    def get_completion(self, prompt: str) -> str:
        """Get completion from LLM"""
        pass

class OpenAIBackend(BaseLLMBackend):
    def __init__(self, model: str = "gpt-4", api_key: Optional[str] = None):
        super().__init__()
        try:
            from openai import OpenAI
            self.model = model
            if api_key is None:
                api_key = os.getenv('OPENAI_API_KEY') or API_token
            self.client = OpenAI(api_key=api_key)
        except ImportError:
            raise ImportError("OpenAI package not found. Install it with: pip install openai")
    
    def get_completion(self, prompt: str, response_format: dict, temperature: float = 0.7, max_tokens: int = 1000) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": prompts.get("system_json_prompt", "You must respond with a JSON object.")},
                {"role": "user", "content": prompt}
            ],
            response_format=response_format,
            temperature=temperature,
            max_tokens=max_tokens
        )
        if response.usage:
            self.token_usage += response.usage.total_tokens
        self.api_call_count += 1
        return response.choices[0].message.content

class DeepSeekBackend(BaseLLMBackend):
    def __init__(self, model: str = "deepseek-chat", api_key: Optional[str] = None):
        super().__init__()
        try:
            from openai import OpenAI
            self.model = model
            if api_key is None:
                api_key = os.getenv('DEEPSEEK_API_KEY') or API_token
            self.client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")
        except ImportError:
            raise ImportError("OpenAI package not found. Install it with: pip install openai")

    def get_completion(self, prompt: str, response_format: dict, temperature: float = 0.7, max_tokens: int = 1000) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": prompts.get("system_default_prompt", "You are a helpful assistant.")},
                {"role": "user", "content": prompt}
            ],
            temperature=temperature,
            max_tokens=max_tokens,
            stream=False
        )
        if response.usage:
            self.token_usage += response.usage.total_tokens
        return response.choices[0].message.content


class VLLMBackend(BaseLLMBackend):
    def __init__(self, model: str = "qwen2.5-7b", api_base: Optional[str] = None, api_key: Optional[str] = None):
        super().__init__()
        self.model = model

        self.api_base = api_base or os.getenv("VLLM_BASE_URL", "http://localhost:8000/v1")
        self.api_key = api_key if api_key is not None else (os.getenv("VLLM_API_KEY") or API_token)

    def _generate_empty_value(self, schema_type: str, schema_items: dict = None) -> Any:
        if schema_type == "array":
            return []
        elif schema_type == "string":
            return ""
        elif schema_type == "object":
            return {}
        elif schema_type == "number":
            return 0
        elif schema_type == "boolean":
            return False
        return None

    def _generate_empty_response(self, response_format: dict) -> dict:
        if not response_format or "json_schema" not in response_format:
            return {}
        schema = response_format["json_schema"].get("schema", {})
        result = {}
        if "properties" in schema:
            for prop_name, prop_schema in schema["properties"].items():
                result[prop_name] = self._generate_empty_value(prop_schema.get("type"), prop_schema.get("items"))
        return result

    def get_completion(self, prompt: str, debug_dir: str = load_path_config('test.py', 'DEBUG_DIR'), isDebug: bool = False, response_format: dict = None, temperature: float = 0.7, max_tokens: int = 1000) -> str:
        try:
            response = completion(
                model=f"hosted_vllm/{self.model}",
                messages=[
                    {"role": "system", "content": prompts.get("system_json_prompt", "You must respond with a JSON object.")},
                    {"role": "user", "content": prompt}
                ],
                temperature=temperature,
                max_tokens=max_tokens,
                api_base=self.api_base,
                api_key=self.api_key,
                response_format=response_format,
            )
            if hasattr(response, 'usage') and response.usage:
                self.token_usage += response.usage.total_tokens
            self.api_call_count += 1
            return response.choices[0].message.content
        except Exception as e:
            if isDebug:
                os.makedirs(debug_dir, exist_ok=True)
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                error_file = os.path.join(debug_dir, f"error_vllm_{timestamp}.log")
                error_info = {
                    "timestamp": timestamp,
                    "error_type": type(e).__name__,
                    "error_message": str(e),
                    "traceback": traceback.format_exc(),
                    "prompt": prompt,
                    "model": self.model,
                    "api_base": self.api_base,
                    "response_format": response_format,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                }
                with open(error_file, 'w') as f:
                    json.dump(error_info, f, indent=4)
                print(f"Error occurred in VLLMBackend. Debug information saved to {error_file}")
                sys.exit(1)
            else:
                empty_response = self._generate_empty_response(response_format)
                return json.dumps(empty_response)

class LLMBackend:
    """LLM-based controller for memory metadata generation"""
    def __init__(self, 
                 backend: Literal["openai", "vllm", "deepseek"] = "openai",
                 model: str = "gpt-4", 
                 api_key: Optional[str] = None):
        if backend == "openai":
            self.llm = OpenAIBackend(model, api_key)
        elif backend == "vllm":
            self.llm = VLLMBackend(model, api_key=api_key)
        elif backend == "deepseek":
            self.llm = DeepSeekBackend(model, api_key)
        else:   
            raise ValueError("Backend must be one of 'openai', 'vllm', or 'deepseek'")

class EMUNote:
    """Basic memory unit with metadata"""
    _recent_inputs = collections.deque(maxlen=3)
    _debug_log_dir = load_path_config('memoryManager.py', 'MEMORY_NOTE_DEBUG_DIR', default='path/need/be/set/in/hardcoded_paths.yaml')
    
    def __init__(self, 
                 content: str,
                 id: Optional[str] = None,
                 keywords: Optional[List[str]] = None,
                 links: Optional[Dict] = None,
                 importance_score: Optional[float] = None,
                 retrieval_count: Optional[int] = None,
                 timestamp: Optional[str] = None,
                 last_accessed: Optional[str] = None,
                 context: Optional[str] = None, 
                 evolution_history: Optional[List] = None,
                 category: Optional[str] = None,
                 tags: Optional[List[str]] = None,
                 trigger_event: Optional[str] = None,
                 context_tags: Optional[List[str]] = None,
                 salience: Optional[float] = None,
                 confidence: Optional[float] = None,
                 participants: Optional[List[str]] = None,
                 linked_episodes: Optional[List[str]] = None,
                 llm_controller: Optional[LLMBackend] = None):
        
        input_record = {
            "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
            "content": content,
            "id": id,
            "keywords": keywords,
            "links": links,
            "importance_score": importance_score,
            "retrieval_count": retrieval_count,
            "timestamp_param": timestamp,
            "last_accessed": last_accessed,
            "context": context,
            "evolution_history": evolution_history,
            "category": category,
            "tags": tags,

            "trigger_event": trigger_event,
            "context_tags": context_tags,
            "salience": salience,
            "confidence": confidence,
            "participants": participants,
            "linked_episodes": linked_episodes,
            "llm_controller_type": type(llm_controller).__name__ if llm_controller else None
        }
        
        EMUNote._recent_inputs.append(input_record)
        
        # Save log to file
        self._save_debug_log()
        
        self.content = content
        
        if llm_controller and any(param is None for param in [keywords, context, category, tags, trigger_event, context_tags, salience, confidence]):
            analysis = self.analyze_content(content, llm_controller)
            keywords = keywords or analysis.get("context_tags", []) 
            context = context or analysis.get("trigger_event", "") 
            tags = tags or analysis.get("context_tags", [])
            
            trigger_event = trigger_event or analysis.get("trigger_event")
            context_tags = context_tags or analysis.get("context_tags")
            salience = salience or analysis.get("salience")
            confidence = confidence or analysis.get("confidence")
        
        self.id = id or str(uuid.uuid4())
        self.keywords = keywords or []
        self.links = links or []
        self.importance_score = importance_score or 1.0
        self.retrieval_count = retrieval_count or 0
        current_time = datetime.now().strftime("%Y%m%d%H%M")
        self.timestamp = timestamp or current_time
        self.last_accessed = last_accessed or current_time
        
        self.context = context or "General"
        if isinstance(self.context, list):
            self.context = " ".join(self.context) 
            
        self.evolution_history = evolution_history or []
        self.category = category or "Uncategorized"
        self.tags = tags or []
        
        self.trigger_event = trigger_event
        self.context_tags = context_tags or []
        self.salience = salience if salience is not None else 0.5
        self.confidence = confidence if confidence is not None else 0.5
        self.participants = participants or []
        self.linked_episodes = linked_episodes or []
    
    @classmethod
    def _save_debug_log(cls, isDebug: bool = False):
        """Save the log of the last three inputs to a file, only executed when isDebug=True"""
        if not isDebug:
            return  # Exit directly if not debugging
        
        try:
            os.makedirs(cls._debug_log_dir, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            log_file = os.path.join(cls._debug_log_dir, f"memory_note_debug_{timestamp}.json")

            with open(log_file, 'w', encoding='utf-8') as f:
                json.dump(list(cls._recent_inputs), f, indent=4, default=str)

            print(f"Debug log saved to {log_file}")
        except Exception as e:
            print(f"Error saving debug log: {str(e)}")
            traceback.print_exc()

    @staticmethod
    def analyze_content(content: str, llm_controller: LLMBackend) -> Dict:            
        """Analyze content to extract keywords, context, and other metadata"""
        prompt = prompts.get("memory_analysis_prompt_v2", """Analyze the following memory content and extract structured metadata.
    
    Content:
    {content}

    Please extract the following information and format it as a JSON object:

    1. "trigger_event": A one-sentence abstract description of what happened in the event.
    2. "context_tags": A list of keywords/tags for retrieval (e.g., topic, theme, activity).
    3. "salience": A score from 0.0 to 1.0 indicating the importance of this memory (0=trivial, 1=critical).
    4. "confidence": A score from 0.0 to 1.0 indicating the reliability of this information (e.g., 0.2 for rumor/guess, 1.0 for fact).

    JSON Format:
    {{
        "trigger_event": "Attended an LGBTQ support group and listened to transgender stories.",
        "context_tags": [
            "support_group",
            "identity",
            "self_acceptance"
        ],
        "salience": 0.87,
        "confidence": 0.95
    }}""").format(content=content)
    
        try:
            response = llm_controller.llm.get_completion(prompt,response_format={"type": "json_schema", "json_schema": {
                        "name": "response",
                        "schema": {
                            "type": "object",
                            "properties": {
                                "trigger_event": {
                                    "type": "string"
                                },
                                "context_tags": {
                                    "type": "array",
                                    "items": {
                                        "type": "string"
                                    }
                                },
                                "salience": {
                                    "type": "number"
                                },
                                "confidence": {
                                    "type": "number"
                                }
                            },
                            "required": ["trigger_event", "context_tags", "salience", "confidence"],
                            "additionalProperties": False
                        },
                        "strict": True
                }
            })
            def _extract_json_object_local(text: str) -> Optional[Dict[str, Any]]:
                if not isinstance(text, str):
                    return None
                try:
                    obj = json.loads(text)
                    if isinstance(obj, dict):
                        return obj
                except Exception:
                    pass
                try:
                    start = text.find("```json")
                    if start != -1:
                        start = start + len("```json")
                        end = text.find("```", start)
                        if end != -1:
                            block = text[start:end].strip()
                            obj = json.loads(block)
                            if isinstance(obj, dict):
                                return obj
                except Exception:
                    pass
                try:
                    lb = text.find("{")
                    rb = text.rfind("}")
                    if lb != -1 and rb != -1 and rb > lb:
                        snippet = text[lb:rb+1]
                        obj = json.loads(snippet)
                        if isinstance(obj, dict):
                            return obj
                except Exception:
                    pass
                return None

            parsed: Optional[Dict[str, Any]] = None
            if isinstance(response, str):
                try:
                    candidate = json.loads(response)
                    if isinstance(candidate, dict):
                        parsed = candidate
                    else:
                        parsed = None
                except Exception:
                    parsed = _extract_json_object_local(response)
            elif isinstance(response, dict):
                parsed = response
            else:
                parsed = None

            if not isinstance(parsed, dict):
                parsed = {}

            trigger_event_val = parsed.get("trigger_event", "General Event")
            context_tags_val = parsed.get("context_tags", [])
            if not isinstance(context_tags_val, list):
                context_tags_val = [str(context_tags_val)]
            context_tags_val = [str(x) for x in context_tags_val if x is not None]
            
            salience_val = parsed.get("salience", 0.5)
            try:
                salience_val = float(salience_val)
            except:
                salience_val = 0.5
                
            confidence_val = parsed.get("confidence", 0.5)
            try:
                confidence_val = float(confidence_val)
            except:
                confidence_val = 0.5

            return {
                "trigger_event": trigger_event_val,
                "context_tags": context_tags_val,
                "salience": salience_val,
                "confidence": confidence_val,
                "keywords": context_tags_val,
                "context": trigger_event_val,
                "tags": context_tags_val
            }
            
        except Exception as e:
            print(f"Error analyzing content: {str(e)}")
            if 'response' in locals():
                print(f"Raw response: {response}")
            else:
                print("Raw response: <not available>")
            return {
                "trigger_event": "Error parsing event",
                "context_tags": [],
                "salience": 0.5,
                "confidence": 0.5,
                "keywords": [],
                "context": "General",
                "tags": []
            }

class HybridRetriever:
    """Hybrid retrieval system combining BM25 and semantic search."""
    
    def __init__(self, model_name: str = 'all-MiniLM-L6-v2', alpha: float = 0.5):
        """Initialize the hybrid retriever.
        
        Args:
            model_name: Name of the SentenceTransformer model to use
            alpha: Weight for combining BM25 and semantic scores (0 = only BM25, 1 = only semantic)
        """
        self.model = SentenceTransformer(model_name)
        self.alpha = alpha
        self.bm25 = None
        self.corpus = []
        self.embeddings = None
        self.document_ids = {}  
        
    
    def save(self, retriever_cache_file: str, retriever_cache_embeddings_file: str):
        """Save retriever state to disk"""
        if self.embeddings is not None:
            np.save(retriever_cache_embeddings_file, self.embeddings)
        state = {
            'alpha': self.alpha,
            'bm25': self.bm25,
            'corpus': self.corpus,
            'document_ids': self.document_ids,
            'model_name': 'all-MiniLM-L6-v2'  
        }
        
        try:
            state['model_name'] = self.model.get_config_dict()['model_name']
        except (AttributeError, KeyError):
            pass
            
        with open(retriever_cache_file, 'wb') as f:
            pickle.dump(state, f)
            
    @classmethod
    def load(cls, retriever_cache_file: str, retriever_cache_embeddings_file: str):
        """Load retriever state from disk"""
        with open(retriever_cache_file, 'rb') as f:
            state = pickle.load(f)
            
        retriever = cls(model_name=state['model_name'], alpha=state['alpha'])
        retriever.bm25 = state['bm25']
        retriever.corpus = state['corpus']
        retriever.document_ids = state.get('document_ids', {})
        
        if retriever_cache_embeddings_file.exists():
            retriever.embeddings = np.load(retriever_cache_embeddings_file)
            
        return retriever
    
    @classmethod
    def load_from_local_memory(cls, memories: Dict, model_name: str, alpha: float) -> bool:
        """Load retriever state from memory"""
        all_docs = [", ".join(m.keywords) for m in memories.values()] 
        retriever = cls(model_name, alpha)
        retriever.add_documents(all_docs)
        return retriever
    
    def add_documents(self, documents: List[str]) -> bool:
        """One-time Add documents to both BM25 and semantic index"""
        if not documents:
            return
            
        tokenized_docs = [doc.lower().split() for doc in documents]
        self.bm25 = BM25Okapi(tokenized_docs)
        
        self.embeddings = self.model.encode(documents)
        self.corpus = documents
        doc_idx = 0
        for document in documents:
            self.document_ids[document] = doc_idx
            doc_idx += 1

        return True

    def add_document(self, document: str) -> bool:
        """Add a single document to the retriever.
        
        Args:
            document: Text content to add
            
        Returns:
            bool: True if document was added, False if it was already present
        """
        if document in self.document_ids:
            return False
            
        doc_idx = len(self.corpus)
        self.corpus.append(document)
        self.document_ids[document] = doc_idx
        
        if self.bm25 is None:
            tokenized_corpus = [simple_tokenize(document)]
            self.bm25 = BM25Okapi(tokenized_corpus)
        else:
            tokenized_doc = simple_tokenize(document)
            self.bm25.add_document(tokenized_doc)
        
        doc_embedding = self.model.encode([document], convert_to_tensor=True)
        if self.embeddings is None:
            self.embeddings = doc_embedding
        else:
            self.embeddings = torch.cat([self.embeddings, doc_embedding])
            
        return True
        
    def retrieve(self, query: str, k: int = 5) -> List[int]:
        """Retrieve documents using hybrid scoring"""
        if not self.corpus:
            return []
            
        tokenized_query = query.lower().split()
        bm25_scores = np.array(self.bm25.get_scores(tokenized_query))
        
        if len(bm25_scores) > 0:
            bm25_scores = (bm25_scores - bm25_scores.min()) / (bm25_scores.max() - bm25_scores.min() + 1e-6)
        
        query_embedding = self.model.encode([query])[0]
        semantic_scores = cosine_similarity([query_embedding], self.embeddings)[0]
        
        hybrid_scores = self.alpha * bm25_scores + (1 - self.alpha) * semantic_scores
        
        k = min(k, len(self.corpus))
        top_k_indices = np.argsort(hybrid_scores)[-k:][::-1]
        return top_k_indices.tolist()

class SimpleEmbeddingRetriever:
    """Simple retrieval system using only text embeddings."""
    
    def __init__(self, model_name: str = 'all-MiniLM-L6-v2'):
        """Initialize the simple embedding retriever.
        
        Args:
            model_name: Name of the SentenceTransformer model to use
        """
        self.model = SentenceTransformer(model_name)
        self.corpus = []
        self.embeddings = None
        self.document_ids = {}   
    def add_documents(self, documents: List[str]):
        """Add documents to the retriever."""
        if not self.corpus:
            self.corpus = documents
            self.embeddings = self.model.encode(documents)
            self.document_ids = {doc: idx for idx, doc in enumerate(documents)}
        else:
            start_idx = len(self.corpus)
            self.corpus.extend(documents)
            new_embeddings = self.model.encode(documents)
            if self.embeddings is None:
                self.embeddings = new_embeddings
            else:
                self.embeddings = np.vstack([self.embeddings, new_embeddings])
            for idx, doc in enumerate(documents):
                self.document_ids[doc] = start_idx + idx
    
    def retrieve(self, query: str, k: int = 5) -> List[Dict[str, float]]:
        """Search for similar documents using cosine similarity.
        
        Args:
            query: Query text
            k: Number of results to return
            
        Returns:
            List of indices
        """
        if not self.corpus:
            return []

        query_embedding = self.model.encode([query])[0]
        similarities = cosine_similarity([query_embedding], self.embeddings)[0]
        top_k_indices = np.argsort(similarities)[-k:][::-1]
        
            
        return top_k_indices
        
    def save(self, retriever_cache_file: str, retriever_cache_embeddings_file: str):
        """Save retriever state to disk"""
        if self.embeddings is not None:
            np.save(retriever_cache_embeddings_file, self.embeddings)
        
        state = {
            'corpus': self.corpus,
            'document_ids': self.document_ids
        }
        with open(retriever_cache_file, 'wb') as f:
            pickle.dump(state, f)
    
    def load(self, retriever_cache_file: str, retriever_cache_embeddings_file: str):
        """Load retriever state from disk"""
        print(f"Loading retriever from {retriever_cache_file} and {retriever_cache_embeddings_file}")
        
        if os.path.exists(retriever_cache_embeddings_file):
            print(f"Loading embeddings from {retriever_cache_embeddings_file}")
            self.embeddings = np.load(retriever_cache_embeddings_file)
            print(f"Embeddings shape: {self.embeddings.shape}")
        else:
            print(f"Embeddings file not found: {retriever_cache_embeddings_file}")
        
        if os.path.exists(retriever_cache_file):
            print(f"Loading corpus from {retriever_cache_file}")
            with open(retriever_cache_file, 'rb') as f:
                state = pickle.load(f)
                self.corpus = state['corpus']
                self.document_ids = state['document_ids']
                print(f"Loaded corpus with {len(self.corpus)} documents")
        else:
            print(f"Corpus file not found: {retriever_cache_file}")
            
        return self
    
    @classmethod
    def load_from_local_memory(cls, memories: Dict, model_name: str) -> 'SimpleEmbeddingRetriever':
        """Load retriever state from memory"""
        all_docs = []
        for m in memories.values():
            metadata_text = f"{m.context} {' '.join(m.keywords)} {' '.join(m.tags)}"
            doc = f"{m.content} , {metadata_text}"
            all_docs.append(doc)
            
        retriever = cls(model_name)
        retriever.add_documents(all_docs)
        return retriever

class MemoryManager:
    """Memory management system with embedding-based retrieval"""
    def __init__(self, 
                 model_name: str = 'all-MiniLM-L6-v2',
                 llm_backend: Literal["openai", "vllm", "deepseek"] = "openai",
                 llm_model: str = "gpt-4o-mini",
                 evo_threshold: int = 100,
                 api_key: Optional[str] = None):
        self.memories = {}  # id -> EMUNote
        self.retriever = SimpleEmbeddingRetriever(model_name)
        self.llm_controller = LLMBackend(llm_backend, llm_model, api_key)
        self.evolution_system_prompt = prompts.get("memory_evolution_prompt_v2", '''
                                You are an AI memory evolution agent responsible for managing and evolving a knowledge base.
                                Analyze the new memory note (including its trigger event, context tags, salience, and confidence) alongside its nearest neighbor memories.
                                Make decisions about its evolution.

                                The new memory:
                                Trigger Event: {trigger_event}
                                Content: {content}
                                Context Tags: {context_tags}
                                Salience: {salience}
                                Confidence: {confidence}

                                The nearest neighbors memories:
                                {nearest_neighbors_memories}

                                Based on this information, determine:
                                1. Should this memory be evolved? Consider its relationships with other memories (e.g., similar topics, temporal sequence, causal links).
                                2. What specific actions should be taken (strengthen, update_neighbor)?
                                   2.1 If choose to strengthen the connection: Which memory ID should it be connected to? Can you suggest updated context tags for this memory?
                                   2.2 If choose to update_neighbor: You can update the 'trigger_event' (context) and 'context_tags' of these neighbor memories based on the new information. 
                                       - If the trigger_event or tags are not updated, the new ones should be the same as the original.
                                       - Generate the new trigger_event and context_tags in the sequential order of the input neighbors.
                                       - Important: The length of 'new_tags_neighborhood' AND 'new_context_neighborhood' must exactly equal the number of input neighbors ({neighbor_number}).

                                Return your decision in JSON format with the following structure:
                                {{
                                    "should_evolve": true,
                                    "actions": ["strengthen", "update_neighbor"],
                                    "suggested_connections": ["neighbor_memory_id_1", "neighbor_memory_id_2"],
                                    "tags_to_update": ["tag_1", "tag_2", "tag_3"], 
                                    "new_context_neighborhood": ["updated trigger event for neighbor 1", "updated trigger event for neighbor 2"],
                                    "new_tags_neighborhood": [["tag_1", "tag_2"], ["tag_3", "tag_4"]]
                                }}
                                ''')
        self.evo_cnt = 0 
        self.evo_threshold = evo_threshold

    def _extract_json_object(self, text: str) -> Optional[Dict[str, Any]]:
        """Try to robustly extract a JSON object from model output.
        Attempts in order:
        - Direct json.loads
        - Extract fenced ```json ... ``` block
        - Extract substring between first '{' and last '}'
        Returns dict on success, None otherwise.
        """
        if not text:
            return None
        try:
            obj = json.loads(text)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
        try:
            start = text.find("```json")
            if start != -1:
                start = start + len("```json")
                end = text.find("```", start)
                if end != -1:
                    block = text[start:end].strip()
                    obj = json.loads(block)
                    if isinstance(obj, dict):
                        return obj
        except Exception:
            pass
        try:
            lb = text.find("{")
            rb = text.rfind("}")
            if lb != -1 and rb != -1 and rb > lb:
                snippet = text[lb:rb+1]
                obj = json.loads(snippet)
                if isinstance(obj, dict):
                    return obj
        except Exception:
            pass
        return None

    def _generate_action_for_selfUpdate(self, neighbor_number: int) -> Dict[str, Any]:
        """Generate a schema-compatible empty response."""
        return {
            "should_evolve": False,
            "actions": [],
            "suggested_connections": [],
            "tags_to_update": [],
            "new_context_neighborhood": [""] * max(neighbor_number, 0),
            "new_tags_neighborhood": [[] for _ in range(max(neighbor_number, 0))],
        }

    def _normalize_action_for_selfUpdate(self, obj: Dict[str, Any], neighbor_number: int) -> Dict[str, Any]:
        """Normalize fields and types to expected schema, pad/truncate by neighbor_number."""
        result = {}
        should = obj.get("should_evolve", False)
        result["should_evolve"] = bool(should)
        actions = obj.get("actions", [])
        if not isinstance(actions, list):
            actions = [actions] if actions else []
        actions = [a for a in actions if isinstance(a, str) and a in ("strengthen", "update_neighbor")]
        result["actions"] = actions
        sugg = obj.get("suggested_connections", [])
        if not isinstance(sugg, list):
            sugg = [sugg] if sugg is not None else []
        normalized_sugg = []
        for s in sugg:
            if isinstance(s, int):
                normalized_sugg.append(s)
            elif isinstance(s, str) and s.isdigit():
                normalized_sugg.append(int(s))
        result["suggested_connections"] = normalized_sugg
        # tags_to_update
        tags_to_update = obj.get("tags_to_update", [])
        if not isinstance(tags_to_update, list):
            tags_to_update = [tags_to_update] if tags_to_update else []
        tags_to_update = [t for t in tags_to_update if isinstance(t, str)]
        result["tags_to_update"] = tags_to_update

        ctxs = obj.get("new_context_neighborhood", [])
        if not isinstance(ctxs, list):
            ctxs = [ctxs] if ctxs else []
        ctxs = [c if isinstance(c, str) else "" for c in ctxs]

        if len(ctxs) < neighbor_number:
            ctxs += [""] * (neighbor_number - len(ctxs))
        else:
            ctxs = ctxs[:neighbor_number]
        result["new_context_neighborhood"] = ctxs

        tags_nb = obj.get("new_tags_neighborhood", [])
        if not isinstance(tags_nb, list):
            tags_nb = [tags_nb] if tags_nb else []
        normalized_tags_nb = []
        for t in tags_nb:
            if isinstance(t, list):
                normalized_tags_nb.append([x for x in t if isinstance(x, str)])
            elif isinstance(t, str):
                normalized_tags_nb.append([t])
            else:
                normalized_tags_nb.append([])
        if len(normalized_tags_nb) < neighbor_number:
            normalized_tags_nb += [[] for _ in range(neighbor_number - len(normalized_tags_nb))]
        else:
            normalized_tags_nb = normalized_tags_nb[:neighbor_number]
        result["new_tags_neighborhood"] = normalized_tags_nb
        return result

    def add_note(self, content: str, time: str = None, **kwargs) -> str:
        """Add a new memory note"""
        if not decide_content(content):
            return None
        
        timestamp_str = datetime.now().strftime("%Y%m%d")
        if time and time.strip():
            try:
                from dateutil import parser
                dt = parser.parse(time)
                timestamp_str = dt.strftime("%Y%m%d")
            except:
                pass 

        max_count = 0
        prefix = f"{timestamp_str}_"
        for mem_id in self.memories.keys():
            if mem_id.startswith(prefix):
                try:
                    count = int(mem_id.split("_")[1])
                    if count > max_count:
                        max_count = count
                except:
                    pass
        new_id = f"{prefix}{max_count + 1:02d}"

        note = EMUNote(content=content, id=new_id, llm_controller=self.llm_controller, timestamp=time, **kwargs)
        
        # Update linked_episodes 
        if self.memories:
            sorted_ids = sorted(self.memories.keys())
            if sorted_ids:
                prev_id = sorted_ids[-1]
                note.linked_episodes.append(prev_id)
                if prev_id in self.memories:
                    self.memories[prev_id].linked_episodes.append(new_id)
        evo_label, note = self.process_memory(note)
        self.memories[note.id] = note
        self.retriever.add_documents(["content:" + note.content + " context:" + note.context + " keywords: " + ", ".join(note.keywords) + " tags: " + ", ".join(note.tags)])
        if evo_label == True:
            self.evo_cnt += 1
            if self.evo_cnt % self.evo_threshold == 0:
                self.consolidate_memories()
        return note.id
    
    def consolidate_memories(self):
        """Consolidate memories: update retriever with new documents
        
        This function re-initializes the retriever and updates it with all memory documents,
        including their context, keywords, and tags to ensure the retrieval system has the
        latest state of all memories.
        """
        try:
            model_name = self.retriever.model.get_config_dict()['model_name']
        except (AttributeError, KeyError):
            model_name = 'all-MiniLM-L6-v2'
        
        self.retriever = SimpleEmbeddingRetriever(model_name)
        
        for memory in self.memories.values():
            metadata_text = f"{memory.context} {' '.join(memory.keywords)} {' '.join(memory.tags)}"
            self.retriever.add_documents([memory.content + " , " + metadata_text])
    
    def process_memory(self, note: EMUNote) -> bool:
        """Process a memory note and return an evolution label"""
        neighbor_memory, indices = self.find_links_EMU(note.content, k=5)
        prompt_memory = self.evolution_system_prompt.format(
            trigger_event=note.trigger_event, 
            content=note.content,
            context_tags=note.context_tags,
            salience=note.salience,
            confidence=note.confidence,
            nearest_neighbors_memories=json.dumps(neighbor_memory, indent=4),
            neighbor_number=len(neighbor_memory)
        )
        
        # Get decision
        response_text = self.llm_controller.llm.get_completion(prompt_memory, response_format={"type": "json_schema", "json_schema": {
                        "name": "response",
                        "schema": {
                            "type": "object",
                            "properties": {
                                "should_evolve": {
                                    "type": "boolean"
                                },
                                "actions": {
                                    "type": "array",
                                    "items": {
                                        "type": "string"
                                    }
                                },
                                "suggested_connections": {
                                    "type": "array",
                                    "items": {
                                        "type": "string"
                                    }
                                },
                                "tags_to_update": {
                                    "type": "array",
                                    "items": {
                                        "type": "string"
                                    }
                                },
                                "new_context_neighborhood": {
                                    "type": "array",
                                    "items": {
                                        "type": "string"
                                    }
                                },
                                "new_tags_neighborhood": {
                                    "type": "array",
                                    "items": {
                                        "type": "array",
                                        "items": {
                                            "type": "string"
                                        }
                                    }
                                }
                            },
                            "required": ["should_evolve", "actions", "suggested_connections", "tags_to_update", "new_context_neighborhood", "new_tags_neighborhood"],
                            "additionalProperties": False
                        },
                        "strict": True
                    }})
        
        # Parse and normalize response
        parsed_response = self._extract_json_object(response_text)
        
        if not parsed_response:
            decision = self._generate_action_for_selfUpdate(len(neighbor_memory))
        else:
            decision = self._normalize_action_for_selfUpdate(parsed_response, len(neighbor_memory))
            
        # Execute decision
        if decision["should_evolve"]:
            if "strengthen" in decision["actions"]:
                pass
            if "update_neighbor" in decision["actions"]:
                # Process updates for neighbors
                for idx, memory_dict in enumerate(neighbor_memory):
                    if idx >= len(decision["new_context_neighborhood"]) or idx >= len(decision["new_tags_neighborhood"]):
                        break
                        
                    memory_id = memory_dict.get("id")
                    if not memory_id or memory_id not in self.memories:
                        continue
                        
                    new_context = decision["new_context_neighborhood"][idx]
                    if new_context and new_context.strip():
                        self.memories[memory_id].trigger_event = new_context
                        self.memories[memory_id].context = new_context
                        
                    new_tags = decision["new_tags_neighborhood"][idx]
                    if new_tags:
                        self.memories[memory_id].context_tags = new_tags
                        self.memories[memory_id].tags = new_tags
                        self.memories[memory_id].keywords = new_tags
                        
            return True, note
        return False, note

    def find_links_EMU(self, content: str, k: int = 5) -> tuple[List[Dict], List[int]]:
        """Find related memories using hybrid retrieval"""
        indices = self.retriever.retrieve(content, k=k)
        
        related_memories = []
    
        
        corpus_to_id = {}
        for mem_id, mem in self.memories.items():
            # Reconstruct the document string used in add_documents
            metadata_text = f"{mem.context} {' '.join(mem.keywords)} {' '.join(mem.tags)}"
            doc = f"{mem.content} , {metadata_text}"
            corpus_to_id[doc] = mem_id
            
        
        for idx in indices:
            if idx < len(self.retriever.corpus):
                doc_text = self.retriever.corpus[idx]
                found = False
                for mem_id, mem in self.memories.items():
                    if mem.content in doc_text:
                        # Convert EMUNote to dict for return
                        mem_dict = {
                            "id": mem.id,
                            "content": mem.content,
                            "trigger_event": mem.trigger_event,
                            "context_tags": mem.context_tags,
                            "salience": mem.salience,
                            "confidence": mem.confidence,
                            "timestamp": mem.timestamp
                        }
                        related_memories.append(mem_dict)
                        found = True
                        break
                if not found:
                    pass
                    
        return related_memories, indices

    def find_links_EMUS_RAWcontent(self, content: str, k: int = 5) -> str:
        """Find related memories and return as formatted string"""
        memories, _ = self.find_links_EMU(content, k)
        return json.dumps(memories, indent=2)
