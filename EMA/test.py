API_token = "sk-8d4f1dfc30a544aca80dce7e8cb0e907"

import sys
from memoryManager import LLMBackend, MemoryManager
import os
import json
import logging
from typing import List, Dict, Optional, Union
from dataclasses import dataclass
from pathlib import Path
import random
from datetime import datetime
import pickle
import time
from tqdm import tqdm
import warnings
from path_loader import load_path_config

# Ignore FutureWarnings, especially encoder_attention_mask warnings from transformers/torch
warnings.filterwarnings("ignore", category=FutureWarning)

from load_dateset import load_locomo_dataset, QA, Turn, Session, Conversation

from utils import calculate_metrics, load_prompts

import nltk
# Download required NLTK data
nltk.data.path = load_path_config('test.py', 'NLTK_DATA_PATH', default=['path/need/be/set/in/hardcoded_paths.yaml'])

print("Checking NLTK data in test.py... (Skipping redundant check)")
# try:
#     print("Checking NLTK data in test.py...")
#     nltk.data.find('tokenizers/punkt')
#     nltk.data.find('wordnet')
#     print("Find nltk success")
# except LookupError:
#     print("Not Find , please check NLTK ,or now downloading")
#     nltk.download('punkt')
#     nltk.download('wordnet')

print("Loading prompts...")
PROMPT_FILE = load_path_config('test.py', 'PROMPT_FILE', default='path/need/be/set/in/hardcoded_paths.yaml')
prompts = load_prompts(PROMPT_FILE)
print("Prompts loaded.")


# Set whether to always rebuild memory cache
# !!! Important setting, this setting involves caching
always_rebuild = True
# If set to False, the cache directory will be checked to see if there is a corresponding EMU.
# If set to True, EMUs (and their related content) will be built from scratch for each experiment


def setup_logger(log_file: Optional[str] = None) -> logging.Logger:
    """Set up logging configuration."""
    logger = logging.getLogger('locomo_eval')
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger

class theMemoryAgent:
    def __init__(self, model, backend, retrieve_k, temperature_c5):
        
        self.memory_system = MemoryManager(
            model_name=load_path_config('test.py', 'MODEL_NAME', default='path/need/be/set/in/hardcoded_paths.yaml'),
            llm_backend=backend, 
            llm_model=model,
            api_key=os.environ.get('VLLM_API_KEY') if backend == 'vllm' else None
        )
        self.retriever_llm = LLMBackend(
            backend=backend, 
            model=model, 
            api_key=os.environ.get('VLLM_API_KEY') if backend == 'vllm' else None
        )
        self.retrieve_k = retrieve_k
        self.temperature_c5 = temperature_c5

    def add_EMU_note(self, content, time=None):
        self.memory_system.add_note(content, time=time)

    def retrieve_EMU(self, content, k=10):
        return self.memory_system.find_links_EMUS_RAWcontent(content, k=k)
    
    def advance_query_withLLM(self, question):
        prompt = prompts.get("query_generation_prompt_v2", f"""Given the following question, generate several relevant context tags for retrieval.
    Focus on key entities, topics, and themes. Use 'cosmos' as the separator.

    Question: {{question}}

    Format your response as a JSON object with a "context_tags" field containing the selected text. 

    Example response format:
    {{"context_tags": "tag1, tag2, tag3"}}""").format(question=question)
            
        response = self.retriever_llm.llm.get_completion(prompt, response_format={"type": "json_schema", "json_schema": {
                            "name": "response",
                            "schema": {
                                "type": "object",
                                "properties": {
                                    "context_tags": {
                                        "type": "string",
                                    }
                                },
                                "required": ["context_tags"],
                                "additionalProperties": False
                            },
                            "strict": True
                        }})
        try:
            response = json.loads(response)["context_tags"]
        except:
            response = response.strip()
        return response

    def answer_question(self, question: str, category: int, answer: str) -> tuple:
        """Generate answer for a question given the conversation context."""
        keywords = self.advance_query_withLLM(question)
        raw_context = self.retrieve_EMU(keywords, k=self.retrieve_k)
        context = raw_context
        
        assert category in [1, 2, 3, 4, 5]

        temperature = 0.7
        user_prompt = ""
        
        if category == 5: 
            answer_tmp = list()
            if random.random() < 0.5:
                answer_tmp.append('Not mentioned in the conversation')
                answer_tmp.append(answer)
            else:
                answer_tmp.append(answer)
                answer_tmp.append('Not mentioned in the conversation')
            user_prompt = prompts.get("qa_adversarial_prompt", f"""
                            Based on the context: {{context}}, answer the following question. {{question}} 
                            
                            Select the correct answer: {{option_1}} or {{option_2}}  Short answer:
                            """).format(context=context, question=question, option_1=answer_tmp[0], option_2=answer_tmp[1])
            temperature = self.temperature_c5
        elif category == 2:
            user_prompt = prompts.get("qa_date_prompt", f"""
                            Based on the context: {{context}}, answer the following question. Use DATE of CONVERSATION to answer with an approximate date.
                            Please generate the shortest possible answer, using words from the conversation where possible, and avoid using any subjects.   

                            Question: {{question}} Short answer:
                            """).format(context=context, question=question)
        elif category == 3:
            user_prompt = prompts.get("qa_short_phrase_prompt", f"""
                            Based on the context: {{context}}, write an answer in the form of a short phrase for the following question. Answer with exact words from the context whenever possible.

                            Question: {{question}} Short answer:
                            """).format(context=context, question=question)
        else:
            user_prompt = prompts.get("qa_default_prompt", f"""Based on the context: {{context}}, write an answer in the form of a short phrase for the following question. Answer with exact words from the context whenever possible.

                            Question: {{question}} Short answer:
                            """).format(context=context, question=question)
        
        response = self.memory_system.llm_controller.llm.get_completion(
            user_prompt, response_format={"type": "json_schema", "json_schema": {
                        "name": "response",
                        "schema": {
                            "type": "object",
                            "properties": {
                                "answer": {
                                    "type": "string",
                                }
                            },
                            "required": ["answer"],
                            "additionalProperties": False
                        },
                        "strict": True
                    }}, temperature=temperature
        )
        return response, user_prompt, raw_context

def evaluate_dataset(dataset_path: str, model: str, output_path: Optional[str] = None, ratio: float = 1.0, backend: str = "openai", temperature_c5: float = 0.5, retrieve_k: int = 10, vllm_base_url: Optional[str] = None, vllm_api_key: Optional[str] = None):
    start_time = time.time()
    
    timestamp = datetime.now().strftime("%Y-%m-%d-%H-%M")
    log_filename = f"eval_ours_{model}_{backend}_ratio{ratio}_{timestamp}.log"
    
    if output_path:
        log_dir = os.path.dirname(output_path)
    else:
        log_dir = os.path.join(os.path.dirname(__file__), "logs")
        
    log_path = os.path.join(log_dir, log_filename)
    
    os.makedirs(log_dir, exist_ok=True)
    
    logger = setup_logger(log_path)
    logger.info(f"Loading dataset from {dataset_path}")

    if backend == 'vllm':
        if vllm_base_url:
            os.environ['VLLM_BASE_URL'] = vllm_base_url
        os.environ['VLLM_API_KEY'] = vllm_api_key or API_token
        logger.info(f"Using vLLM backend with base_url={os.getenv('VLLM_BASE_URL')} and api_key set")
    
    samples = load_locomo_dataset(dataset_path)
    logger.info(f"Loaded {len(samples)} samples")
    
    if ratio < 1.0:
        num_samples = max(1, int(len(samples) * ratio))
        samples = samples[:num_samples]
        logger.info(f"Using {num_samples} samples ({ratio*100:.1f}% of dataset)")
    
    total_questions = 0
    
    output_answers = []
    
    memories_dir = os.path.join(
        os.path.dirname(__file__),
        "EMU_ex_{}_{}".format(model, datetime.now().strftime('%Y%m%d%H%M%S')) if always_rebuild else "EMU_ex_{}".format(model)
    )
    if not always_rebuild:
        import glob
        base_dir = os.path.dirname(__file__)
        pattern = os.path.join(base_dir, f"EMU_ex_{model}_*")
        matching_dirs = glob.glob(pattern)
        
        if matching_dirs:
            matching_dirs.sort(key=os.path.getmtime, reverse=True)
            memories_dir = matching_dirs[0]
        else:
            memories_dir = os.path.join(
                base_dir,
                "EMU_ex_{}_{}".format(model, datetime.now().strftime('%Y%m%d%H%M%S'))
            )

    os.makedirs(memories_dir, exist_ok=True)
    allow_categories = [1, 2, 3, 4, 5]
    
    total_tokens = 0 
    total_api_calls = 0
    
    raw_res_dir = os.path.dirname(output_path) if output_path else os.path.dirname(log_path)
    os.makedirs(raw_res_dir, exist_ok=True)
    raw_res_path = os.path.join(raw_res_dir, "RawRes") 
    raw_res_file = open(raw_res_path, 'w', encoding='utf-8')
    
    deferred_evals = []
    
    cache_timestamp = datetime.now().strftime('%Y%m%d%H%M%S')

    for sample_idx, sample in enumerate(tqdm(samples, desc="Processing Samples", file=sys.stdout)):
        agent = theMemoryAgent(model, backend, retrieve_k, temperature_c5)
        
        memory_cache_file = os.path.join(
            memories_dir,
            f"EMU_CACHE_sample{sample_idx}_{cache_timestamp}.pkl"
        )
        retriever_cache_file = os.path.join(
            memories_dir,
            f"retrieve_index_sample{sample_idx}_{cache_timestamp}.pkl"
        )
        retriever_cache_embeddings_file = os.path.join(
            memories_dir,
            f"retrieve_embedding_sample{sample_idx}_{cache_timestamp}.npy"
        )

        if (os.path.exists(memory_cache_file)) and (not always_rebuild):
            logger.info(f"Loading cached memories for sample {sample_idx}")
            with open(memory_cache_file, 'rb') as f:
                cached_memories = pickle.load(f)

            agent.memory_system.memories = cached_memories
            if os.path.exists(retriever_cache_file):
                agent.memory_system.retriever = agent.memory_system.retriever.load(retriever_cache_file, retriever_cache_embeddings_file)
            else:
                agent.memory_system.retriever = agent.memory_system.retriever.load_from_local_memory(cached_memories, 'all-MiniLM-L6-v2')
            logger.info(f"Successfully loaded {len(cached_memories)} memories")
        else:
            logger.info(f"No cached memories found for sample {sample_idx}. Creating new memories.")
            
            all_turns = []
            for _, session in sample.conversation.sessions.items():
                for turn in session.turns:
                    all_turns.append((turn, session.date_time))
            
            for turn, turn_datatime in tqdm(all_turns, desc=f"Building Memory (Sample {sample_idx})", leave=False):
                conversation_tmp = "Speaker " + turn.speaker + " says : " + turn.text
                agent.add_EMU_note(conversation_tmp, time=turn_datatime)
            
            memories_to_cache = agent.memory_system.memories
            with open(memory_cache_file, 'wb') as f:
                pickle.dump(memories_to_cache, f)
            agent.memory_system.retriever.save(retriever_cache_file, retriever_cache_embeddings_file)
            logger.info(f"\nSuccessfully cached {len(memories_to_cache)} memories")
            
        logger.info(f"\nProcessing sample {sample_idx + 1}/{len(samples)}")
        
        for qa in tqdm(sample.qa, desc=f"Sample {sample_idx + 1} Questions", leave=False):
            cat = int(qa.category) if qa.category is not None else 0
            if cat in allow_categories:
                total_questions += 1
                
                # Generate prediction
                prediction_raw, user_prompt, raw_context = agent.answer_question(qa.question, cat, qa.final_answer)
                
                prediction = ""
                try:
                    prediction = json.loads(prediction_raw)["answer"]
                except:
                    prediction = prediction_raw
                    logger.info(f"Failed to parse prediction as JSON: {prediction}")
                
                current_token_usage = 0
                current_api_calls = 0
                if hasattr(agent.memory_system.llm_controller.llm, 'token_usage'):
                    current_token_usage += agent.memory_system.llm_controller.llm.token_usage
                if hasattr(agent.memory_system.llm_controller.llm, 'api_call_count'):
                    current_api_calls += agent.memory_system.llm_controller.llm.api_call_count
                if hasattr(agent.retriever_llm.llm, 'token_usage'):
                    current_token_usage += agent.retriever_llm.llm.token_usage
                if hasattr(agent.retriever_llm.llm, 'api_call_count'):
                    current_api_calls += agent.retriever_llm.llm.api_call_count
                
                raw_res_file.write(f"ID：{total_questions}\n")
                raw_res_file.write(f"Q：{qa.question}\n")
                raw_res_file.write(f"A：{prediction}\n")
                raw_res_file.write(f"totalTokenNow：{current_token_usage}\n") 
                raw_res_file.write(f"API_Call：{current_api_calls}\n") 
                
                raw_res_file.flush()

                deferred_evals.append({
                    "qa": qa,
                    "prediction": prediction,
                    "cat": cat,
                    "total_questions": total_questions,
                    "qa_id": qa.qa_id
                })

                ans_entry = {
                    "question_ID": qa.qa_id,
                    "category": cat,
                    "question": qa.question,
                    "prediction": prediction,
                    "pred_evidence": [] 
                }
                output_answers.append(ans_entry)

                current_time_ms = int((time.time() - start_time) * 1000)
                current_total_tokens = total_tokens + current_token_usage
                
                res_json_content = {
                    "Method": "Ours",
                    "LLM_Name": model,
                    "Dataset": os.path.splitext(os.path.basename(dataset_path))[0] if dataset_path else "Locomo10",
                    "WindowSize": 8192,
                    "Time": current_time_ms,
                    "Token": current_total_tokens,
                    "answers": output_answers
                }
                
                res_json_path = os.path.join(os.path.dirname(output_path), "res.json")
                with open(res_json_path, 'w', encoding='utf-8') as f:
                    json.dump(res_json_content, f, indent=2, ensure_ascii=False)

        
        if hasattr(agent.memory_system.llm_controller.llm, 'token_usage'):
            total_tokens += agent.memory_system.llm_controller.llm.token_usage
        if hasattr(agent.memory_system.llm_controller.llm, 'api_call_count'):
            total_api_calls += agent.memory_system.llm_controller.llm.api_call_count
        if hasattr(agent.retriever_llm.llm, 'token_usage'):
            total_tokens += agent.retriever_llm.llm.token_usage
        if hasattr(agent.retriever_llm.llm, 'api_call_count'):
            total_api_calls += agent.retriever_llm.llm.api_call_count

    raw_res_file.close()
    logger.info(f"Raw results saved to {raw_res_path}")

    logger.info("Starting evaluation of collected results...")
    
    from collections import defaultdict
    import statistics
    
    metrics_storage = defaultdict(lambda: defaultdict(list))
    
    for eval_item in tqdm(deferred_evals, desc="Calculating Metrics"):
        qa = eval_item["qa"]
        prediction = eval_item["prediction"]
        cat = eval_item["cat"]
        q_id = eval_item["total_questions"]
        
        logger.info(f"\nQuestion {q_id}: {qa.question}")
        logger.info(f"Prediction: {prediction}")
        logger.info(f"Reference: {qa.final_answer}")
        logger.info(f"Category: {cat}")
        
        if cat == 5:
            # Common negative keywords
            negative_keywords = ["not mentioned", "none", "not specified", "no information", "doesn't mention", "does not mention"]
            pred_lower = prediction.lower()
            ref_lower = qa.final_answer.lower() if qa.final_answer else ""
            
            is_ref_negative = any(nk in ref_lower for nk in negative_keywords) or ref_lower == "" or ref_lower == "none"
            
            is_pred_negative = any(nk in pred_lower for nk in negative_keywords)
            
            if is_ref_negative and is_pred_negative:
                logger.info(f"[Category 5 Match] Detected valid negative answer. Standardizing prediction to reference: '{qa.final_answer}'")
                prediction = qa.final_answer

        metrics = calculate_metrics(prediction, qa.final_answer) if qa.final_answer else {}
        logger.info(f"Metrics: {metrics}")
        
        if metrics:
            cat_key = f"category_{cat}"
            for key in ["f1", "bleu1", "rougeL_f", "exact_match"]:
                val = metrics.get(key, 0.0)
                try:
                    val = float(val)
                except:
                    val = 0.0
                metrics_storage[cat_key][key].append(val)

    aggregate_metrics = {}
    for cat_key, metrics_dict in metrics_storage.items():
        aggregate_metrics[cat_key] = {}
        for metric_name, values in metrics_dict.items():
            mean_val = statistics.mean(values) if values else 0.0
            aggregate_metrics[cat_key][metric_name] = {"mean": mean_val}

    end_time = time.time()
    elapsed_ms = int((end_time - start_time) * 1000)

    final_output = {
        "importInfo": {
        "Time": elapsed_ms,
        "Token": total_tokens, 
        "API_Calls": total_api_calls,
        "aggregate_metrics": aggregate_metrics, 
        "answers": output_answers
        }
    }

    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(final_output, f, indent=2, ensure_ascii=False)
        logger.info(f"Answers saved to {output_path}")
    else:
        default_output_path = os.path.join(os.path.dirname(__file__), "results", f"answers_{timestamp}.json")
        os.makedirs(os.path.dirname(default_output_path), exist_ok=True)
        with open(default_output_path, 'w', encoding='utf-8') as f:
            json.dump(final_output, f, indent=2, ensure_ascii=False)
        logger.info(f"Answers saved to {default_output_path}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Evaluate the Advanced Memory Agent.")
    parser.add_argument("--dataset_path", type=str, required=True, help="Path to the dataset file.")
    parser.add_argument("--model", type=str, default="gpt-4o-mini", help="Name of the LLM model to use.")
    parser.add_argument("--backend", type=str, default="openai", choices=["openai", "vllm", "deepseek"], help="LLM backend to use.")
    parser.add_argument("--output_dir", type=str, default="results", help="Directory to save the output files.")
    parser.add_argument("--ratio", type=float, default=1.0, help="Ratio of the dataset to use for evaluation.")
    parser.add_argument("--temperature_c5", type=float, default=0.5, help="Temperature for category 5 questions.")
    parser.add_argument("--retrieve_k", type=int, default=10, help="Number of memories to retrieve.")
    parser.add_argument("--vllm_base_url", type=str, help="Base URL for vLLM backend.")
    parser.add_argument("--vllm_api_key", type=str, help="API key for vLLM backend.")
    args = parser.parse_args()
    if args.backend == 'vllm' and not args.vllm_api_key:
        args.vllm_api_key = API_token

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_filename = f"answers_{args.model}_{args.backend}_{timestamp}.json"
    output_path = output_dir / output_filename

    try:
        evaluate_dataset(
            dataset_path=args.dataset_path, 
            model=args.model, 
            backend=args.backend,
            output_path=str(output_path),
            ratio=args.ratio,
            temperature_c5=args.temperature_c5,
            retrieve_k=args.retrieve_k,
            vllm_base_url=args.vllm_base_url,
            vllm_api_key=args.vllm_api_key
        )
    except Exception as e:
        print(f"Error during evaluation: {e}")
