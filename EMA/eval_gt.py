
import argparse
import json
import os
import numpy as np
from collections import defaultdict
import evaluate
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from nltk.translate.meteor_score import meteor_score
from sentence_transformers import SentenceTransformer, util
import nltk
from path_loader import load_path_config

# Download required NLTK data if not present
try:
    nltk.data.find('wordnet')
except LookupError:
    nltk.download('wordnet')
    nltk.download('omw-1.4')

def load_data(gt_path, ans_path):
    with open(gt_path, 'r', encoding='utf-8') as f:
        gt_data = json.load(f)
    with open(ans_path, 'r', encoding='utf-8') as f:
        ans_data = json.load(f)
    return gt_data, ans_data

def calculate_metrics_for_subset(predictions, references):
    if not predictions:
        return {}

    results = {}

    exact_matches = [1 if p == r else 0 for p, r in zip(predictions, references)]
    results['exact_match'] = {
        "mean": float(np.mean(exact_matches)),
        "std": float(np.std(exact_matches)),
        "median": float(np.median(exact_matches)),
        "min": int(np.min(exact_matches)),
        "max": int(np.max(exact_matches)),
        "count": len(exact_matches)
    }

    # F1 
    f1_scores = []
    for p, r in zip(predictions, references):
        pred_toks = p.split()
        ref_toks = r.split()
        common = set(pred_toks) & set(ref_toks)
        num_same = len(common)
        if len(pred_toks) == 0 or len(ref_toks) == 0:
            f1 = int(pred_toks == ref_toks)
        else:
            precision = num_same / len(pred_toks)
            recall = num_same / len(ref_toks)
            if precision + recall == 0:
                f1 = 0
            else:
                f1 = 2 * precision * recall / (precision + recall)
        f1_scores.append(f1)
    
    results['f1'] = {
        "mean": float(np.mean(f1_scores)),
        "std": float(np.std(f1_scores)),
        "median": float(np.median(f1_scores)),
        "min": float(np.min(f1_scores)),
        "max": float(np.max(f1_scores)),
        "count": len(f1_scores)
    }

    # ROUGE
    rouge = evaluate.load('rouge')
    rouge_scores = rouge.compute(predictions=predictions, references=references, use_aggregator=False)
    
    for key in ['rouge1', 'rouge2', 'rougeL']:
        scores = rouge_scores[key]
        results[f'{key}_f'] = {
            "mean": float(np.mean(scores)),
            "std": float(np.std(scores)),
            "median": float(np.median(scores)),
            "min": float(np.min(scores)),
            "max": float(np.max(scores)),
            "count": len(scores)
        }

    # BLEU
    smoother = SmoothingFunction().method1
    bleu_scores = {1: [], 2: [], 3: [], 4: []}
    
    for p, r in zip(predictions, references):
        pred_toks = p.split()
        ref_toks = [r.split()]
        for i in range(1, 5):
            weights = tuple([1.0/i] * i + [0.0] * (4-i))
            try:
                score = sentence_bleu(ref_toks, pred_toks, weights=weights, smoothing_function=smoother)
            except:
                score = 0.0
            bleu_scores[i].append(score)

    for i in range(1, 5):
        scores = bleu_scores[i]
        results[f'bleu{i}'] = {
            "mean": float(np.mean(scores)),
            "std": float(np.std(scores)),
            "median": float(np.median(scores)),
            "min": float(np.min(scores)),
            "max": float(np.max(scores)),
            "count": len(scores)
        }

    # METEOR
    meteor_scores_list = []
    for p, r in zip(predictions, references):
        score = meteor_score([r.split()], p.split())
        meteor_scores_list.append(score)
    
    results['meteor'] = {
        "mean": float(np.mean(meteor_scores_list)),
        "std": float(np.std(meteor_scores_list)),
        "median": float(np.median(meteor_scores_list)),
        "min": float(np.min(meteor_scores_list)),
        "max": float(np.max(meteor_scores_list)),
        "count": len(meteor_scores_list)
    }

    # BERTScore
    bert = evaluate.load('bertscore')
    bert_res = bert.compute(predictions=predictions, references=references, lang="en")
    
    for key in ['precision', 'recall', 'f1']:
        scores = bert_res[key]
        metric_name = f'bert_{key}'
        results[metric_name] = {
            "mean": float(np.mean(scores)),
            "std": float(np.std(scores)),
            "median": float(np.median(scores)),
            "min": float(np.min(scores)),
            "max": float(np.max(scores)),
            "count": len(scores)
        }

    # SBERT Similarity
    model = SentenceTransformer(load_path_config('eval_gt.py', 'SENTENCE_MODEL_PATH', default='path/need/be/set/in/hardcoded_paths.yaml'))
    embeddings1 = model.encode(predictions, convert_to_tensor=True)
    embeddings2 = model.encode(references, convert_to_tensor=True)
    cosine_scores = util.cos_sim(embeddings1, embeddings2)
    embeddings1 = embeddings1 / embeddings1.norm(dim=1)[:, None]
    embeddings2 = embeddings2 / embeddings2.norm(dim=1)[:, None]
    sim_scores = (embeddings1 * embeddings2).sum(dim=1).cpu().tolist()

    results['sbert_similarity'] = {
        "mean": float(np.mean(sim_scores)),
        "std": float(np.std(sim_scores)),
        "median": float(np.median(sim_scores)),
        "min": float(np.min(sim_scores)),
        "max": float(np.max(sim_scores)),
        "count": len(sim_scores)
    }

    return results

def simplify_results(full_results):
    """
    Create a simplified version of the results based on the 'sim_result' format.
    """
    sim_results = {}
    
    for key in ["Method", "LLM_Name", "Dataset", "WindowSize", "Time", "Token", "model", "dataset", "total_questions"]:
        if key in full_results:
            sim_results[key] = full_results[key]
            
    if "category_distribution" in full_results:
        cat_dist = full_results["category_distribution"].copy()
        
        import_info = {}
        aggregate = full_results.get("aggregate_metrics", {})
        
        for cat_key in aggregate:
            if cat_key.startswith("category_"):
                cat_metrics = aggregate[cat_key]
                cat_info = {}
                if "f1" in cat_metrics:
                    cat_info["f1_mean"] = cat_metrics["f1"]["mean"]
                if "bleu1" in cat_metrics:
                    cat_info["bleu1_mean"] = cat_metrics["bleu1"]["mean"]
                
                if cat_info:
                    import_info[cat_key] = cat_info
        
        if import_info:
            cat_dist["importInfo"] = import_info
            
        sim_results["category_distribution"] = cat_dist

    if "aggregate_metrics" in full_results:
        sim_aggregate = {}
        full_aggregate = full_results["aggregate_metrics"]
        
        for section_key, section_data in full_aggregate.items():
            sim_section = {}
            for metric_key, metric_data in section_data.items():
                sim_metric = {}
                if "mean" in metric_data:
                    sim_metric["mean"] = metric_data["mean"]
                if "count" in metric_data and metric_key == "exact_match" and section_key == "overall":
                     sim_metric["count"] = metric_data["count"]
                
                if sim_metric:
                    sim_section[metric_key] = sim_metric
            
            if sim_section:
                sim_aggregate[section_key] = sim_section
        
        sim_results["aggregate_metrics"] = sim_aggregate
        
    return sim_results

def main():
    parser = argparse.ArgumentParser(description="Calculate extensive metrics for LoCoMo")
    parser.add_argument("--gt", type=str, required=True, help="Path to Ground Truth JSON")
    parser.add_argument("--ans", type=str, required=True, help="Path to Answer JSON")
    parser.add_argument("--outputDir", type=str, default=None, help="Directory to save output files")
    
    args = parser.parse_args()
    
    if args.outputDir is None:
        args.outputDir = os.path.dirname(os.path.abspath(args.ans))
    
    gt_data, ans_data = load_data(args.gt, args.ans)
    
    output_json = {}
    if isinstance(ans_data, dict):
        if "importInfo" in ans_data and "answers" in ans_data["importInfo"]:
             ans_items = ans_data["importInfo"]["answers"]
             import_info = ans_data["importInfo"]
             for key in ["Method", "LLM_Name", "Dataset", "WindowSize", "Time", "Token"]:
                if key in import_info:
                    output_json[key] = import_info[key]
        elif 'answers' in ans_data:
             ans_items = ans_data['answers']
        else:
             ans_items = []
        for key in ["Method", "LLM_Name", "Dataset", "WindowSize", "Time", "Token"]:
            if key in ans_data:
                output_json[key] = ans_data[key]
    else:
        ans_items = ans_data
    gt_dict = {} # map question_ID to question object
    gt_category_map = {} # map question_ID to category
    
    # Flatten GT data
    for conv in gt_data:
        qa_list = conv.get('qa') or conv.get('questions', [])
        for q in qa_list:
            q_id = q.get('question_ID') or q.get('quesion_ID')
            if q_id:
                gt_val = q.get('answer') 
                if gt_val is None:
                    gt_val = q.get('quesion_GT', '')
                gt_dict[q_id] = str(gt_val)
                gt_category_map[q_id] = str(q.get('category', 'unknown'))
    
    overall_preds = []
    overall_refs = []
    
    category_preds = defaultdict(list)
    category_refs = defaultdict(list)
    
    category_counts = defaultdict(int)
    ans_dict = {}
    for item in ans_items:
        q_id = item.get('question_ID') or item.get('quesion_ID')
        if q_id:
            ans_dict[q_id] = str(item.get('prediction', ''))

    common_ids = set(gt_dict.keys()) & set(ans_dict.keys())
    
    for q_id in common_ids:
        pred = ans_dict[q_id]
        ref = gt_dict[q_id]
        cat = gt_category_map[q_id]
        
        overall_preds.append(pred)
        overall_refs.append(ref)
        
        category_preds[cat].append(pred)
        category_refs[cat].append(ref)
        category_counts[cat] += 1

    output_json["model"] = ans_data.get("LLM_Name", "Unknown") 
    output_json["dataset"] = args.gt 
    output_json["total_questions"] = len(common_ids)
    output_json["category_distribution"] = dict(category_counts)
    
    aggregate_metrics = {}
    
    # Overall
    print("Calculating Overall Metrics...")
    aggregate_metrics["overall"] = calculate_metrics_for_subset(overall_preds, overall_refs)

    sorted_cats = sorted(category_preds.keys(), key=lambda x: int(x) if x.isdigit() else float('inf'))
    
    for cat in sorted_cats:
        preds = category_preds[cat]
        print(f"Calculating Metrics for Category {cat}...")
        refs = category_refs[cat]
        aggregate_metrics[f"category_{cat}"] = calculate_metrics_for_subset(preds, refs)
        
    output_json["aggregate_metrics"] = aggregate_metrics
    
    # Create simplified version
    sim_output_json = simplify_results(output_json)


    os.makedirs(args.outputDir, exist_ok=True)
    
    import datetime
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    full_res_path = os.path.join(args.outputDir, f"result_{timestamp}.json")
    sim_res_path = os.path.join(args.outputDir, f"sim_result_{timestamp}.json")

    # Save Full Result
    with open(full_res_path, "w", encoding="utf-8") as f:
        json.dump(output_json, f, indent=2)
    print(f"Full result saved to {full_res_path}")

    # Save Simplified Result
    with open(sim_res_path, "w", encoding="utf-8") as f:
        json.dump(sim_output_json, f, indent=2)
    print(f"Simplified result saved to {sim_res_path}")


if __name__ == "__main__":
    main()
