import os
import json
import math
import random
import argparse
import sys
import subprocess
from datetime import datetime
import torch
import torch.nn as nn
import torch.optim as optim
import nltk
from transformers import AutoTokenizer, AutoModel
import statistics
from path_loader import load_path_config

nltk.data.path = load_path_config('MemDecider.py', 'NLTK_DATA_PATH', default=['path/need/be/set/in/hardcoded_paths.yaml'])

try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('wordnet')
    print("Find nltk success")
except LookupError:
    print("Not Find , please check NLTK ,or now downloading")
    nltk.download('punkt')
    nltk.download('wordnet')

LOG_DIR_DEFAULT = load_path_config('MemDecider.py', 'LOG_DIR_DEFAULT', default='path/need/be/set/in/hardcoded_paths.yaml')
_accepted_count = 0
_rejected_count = 0
_log_file_path = None

_mode = "eval"
_lr = 0.01
_threshold = 0.5
_baseline = 0.0

w_f1 = 0.5
w_rou = 0.3
w_bleu = 0.2
w_em = 0.1

EMBEDDING_MODEL_PATH = load_path_config('MemDecider.py', 'EMBEDDING_MODEL_PATH', default='path/need/be/set/in/hardcoded_paths.yaml')
DECIDE_CONTENT_WEIGHT_PATH = load_path_config('MemDecider.py', 'DECIDE_CONTENT_WEIGHT_PATH', default='path/need/be/set/in/hardcoded_paths.yaml')
_embedding_tokenizer = None
_embedding_model = None
_device = "cuda" if torch.cuda.is_available() else "cpu"

def load_embedding_model():
    global _embedding_tokenizer, _embedding_model
    if _embedding_model is None:
        print(f"Loading embedding model from {EMBEDDING_MODEL_PATH} on {_device}...")
        try:
            _embedding_tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_MODEL_PATH, trust_remote_code=True)
            _embedding_model = AutoModel.from_pretrained(EMBEDDING_MODEL_PATH, trust_remote_code=True).to(_device)
            _embedding_model.eval()
        except Exception as e:
            print(f"Error loading embedding model: {e}")
            sys.exit(1)

def get_embedding(text: str):
    load_embedding_model()

    if not text or not text.strip():
        return torch.zeros(1024).to(_device)

    inputs = _embedding_tokenizer(text, return_tensors='pt', padding=True, truncation=True, max_length=512).to(_device)
    with torch.no_grad():
        outputs = _embedding_model(**inputs)
        embeddings = outputs.last_hidden_state.mean(dim=1)
        return embeddings.squeeze(0)

class DecisionMLP(nn.Module):
    def __init__(self, input_dim, feature_dim=12, hidden_dim=64):
        super(DecisionMLP, self).__init__()
        self.feature_dim = feature_dim
        self.embedding_dim = input_dim - feature_dim
        self.legacy_mode = False

        self.feature_net = nn.Sequential(
            nn.Linear(self.feature_dim, 32),
            nn.ReLU()
        )

        self.semantic_net = nn.Sequential(
            nn.Linear(self.embedding_dim, 128),
            nn.ReLU()
        )

        self.fusion_net = nn.Sequential(
            nn.Linear(32 + 128, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )

        self.fc1 = None
        self.fc2 = None

    def load_state_dict_compatible(self, state_dict):
        """Custom state dict loader to handle legacy weight format"""

        if "fc1.weight" in state_dict:
            print("Detected legacy weight format. Adapting model structure...")
            self.legacy_mode = True

            fc1_in = state_dict["fc1.weight"].shape[1]
            fc1_out = state_dict["fc1.weight"].shape[0]

            device = next(self.parameters()).device if list(self.parameters()) else ('cuda' if torch.cuda.is_available() else 'cpu')

            self.fc1 = nn.Linear(fc1_in, fc1_out).to(device)
            self.fc2 = nn.Sequential(
                nn.ReLU(),
                nn.Linear(fc1_out, 1),
                nn.Sigmoid()
            ).to(device)

            with torch.no_grad():
                self.fc1.weight.copy_(state_dict["fc1.weight"])
                self.fc1.bias.copy_(state_dict["fc1.bias"])
                if "fc2.weight" in state_dict:

                    self.fc2[1].weight.copy_(state_dict["fc2.weight"])
                    self.fc2[1].bias.copy_(state_dict["fc2.bias"])

            print("Legacy weights loaded successfully into adaptation layers.")
        else:
            super().load_state_dict(state_dict)

    def forward(self, x):
        if self.legacy_mode and self.fc1 is not None:
            out = self.fc1(x)
            return self.fc2(out)

        if x.dim() == 1:
            feat = x[:self.feature_dim]
            emb = x[self.feature_dim:]
        else:
            feat = x[:, :self.feature_dim]
            emb = x[:, self.feature_dim:]

        feat_out = self.feature_net(feat)
        emb_out = self.semantic_net(emb)

        combined = torch.cat([feat_out, emb_out], dim=-1)
        return self.fusion_net(combined)

_model = None
_trajectory = []
_last_weights_path = None

_reward_buffer = []
_reward_buffer_size = 100

def _normalize_reward(reward):
    global _reward_buffer
    _reward_buffer.append(reward)
    if len(_reward_buffer) > _reward_buffer_size:
        _reward_buffer.pop(0)

    if len(_reward_buffer) < 2:
        return reward

    mean = statistics.mean(_reward_buffer)
    stdev = statistics.stdev(_reward_buffer)
    if stdev < 1e-5:
        return reward - mean
    return (reward - mean) / stdev

def _ensure_log_file():
    global _log_file_path
    if _log_file_path is None:
        try:
            os.makedirs(LOG_DIR_DEFAULT, exist_ok=True)
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            _log_file_path = os.path.join(LOG_DIR_DEFAULT, f"memory_decision_{ts}.log")
        except Exception:
            pass

_episode_metrics = {
    "reward": 0.0,
    "memory_lengths": [],
    "action_entropies": [],
    "policy_loss": 0.0,
    "advantage": 0.0,
    "grad_norm": 0.0,
    "selection_reward": 0.0,
    "qa_reward": 0.0
}

_current_step_is_positive = False

def set_current_step_label(is_positive: bool):
    global _current_step_is_positive
    _current_step_is_positive = is_positive

def _write_detailed_log(epoch, lr):
    _ensure_log_file()
    if _log_file_path:
        log_name = os.path.basename(_log_file_path)

        detailed_log_path = os.path.join(os.path.dirname(_log_file_path), "trainLogs", log_name.replace("memory_decision_", "detailed_train_"))
        os.makedirs(os.path.dirname(detailed_log_path), exist_ok=True)

        try:

            avg_mem_len = statistics.mean(_episode_metrics["memory_lengths"]) if _episode_metrics["memory_lengths"] else 0
            avg_entropy = statistics.mean(_episode_metrics["action_entropies"]) if _episode_metrics["action_entropies"] else 0

            log_entry = {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "epoch": epoch,
                "lr": lr,
                "baseline_reward": _baseline,
                "episode_reward": _episode_metrics["reward"],
                "qa_reward": _episode_metrics.get("qa_reward", 0.0),
                "selection_reward": _episode_metrics.get("selection_reward", 0.0),
                "accepted_count": _accepted_count,
                "rejected_count": _rejected_count,
                "policy_loss": _episode_metrics["policy_loss"],
                "advantage": _episode_metrics["advantage"],
                "grad_norm": _episode_metrics["grad_norm"],
                "avg_memory_length": avg_mem_len,
                "avg_action_entropy": avg_entropy
            }

            with open(detailed_log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(log_entry) + "\n")
        except Exception:
            pass

def _write_summary():
    _ensure_log_file()
    if _log_file_path:
        try:
            with open(_log_file_path, "w", encoding="utf-8") as f:
                f.write(f"accepted: {_accepted_count}\n")
                f.write(f"rejected: {_rejected_count}\n")
                f.write(f"mode: {_mode}\n")
                f.write(f"lr: {_lr}\n")
                f.write(f"threshold: {_threshold}\n")
                f.write(f"baseline: {_baseline}\n")
        except Exception:
            pass

def _extract_features(content: str) -> list:
    """
    Extracts features including basic stats, NER, POS, AND Embeddings.
    Returns a Tensor containing all features concatenated.
    """
    text = content or ""
    chars = len(text)
    tokens = text.split()
    tok_len = len(tokens)
    uniq = len(set(tokens)) if tok_len > 0 else 0

    digit_cnt = sum(ch.isdigit() for ch in text)
    punct_cnt = sum(ch in ".,!?:;" for ch in text)
    upper_cnt = sum(ch.isupper() for ch in text)

    has_image = 1.0 if ("[Image" in text or "blip_caption" in text) else 0.0
    has_question = 1.0 if "?" in text else 0.0

    f_len = min(tok_len / 50.0, 1.0)
    f_uniq = (uniq / tok_len) if tok_len > 0 else 0.0
    f_digit = (digit_cnt / chars) if chars > 0 else 0.0
    f_punct = (punct_cnt / chars) if chars > 0 else 0.0
    f_upper = (upper_cnt / chars) if chars > 0 else 0.0

    try:
        nltk_tokens = nltk.word_tokenize(text)
        pos_tags = nltk.pos_tag(nltk_tokens)
        chunks = nltk.ne_chunk(pos_tags)

        has_person = 0.0
        has_gpe = 0.0
        has_time = 0.0

        for chunk in chunks:
            if hasattr(chunk, 'label'):
                label = chunk.label()
                if label == 'PERSON': has_person = 1.0
                elif label in ['GPE', 'LOCATION']: has_gpe = 1.0

        noun_count = sum(1 for word, tag in pos_tags if tag.startswith('NN'))
        verb_count = sum(1 for word, tag in pos_tags if tag.startswith('VB'))

        f_noun = noun_count / len(nltk_tokens) if nltk_tokens else 0.0
        f_verb = verb_count / len(nltk_tokens) if nltk_tokens else 0.0

    except Exception:
        has_person = 0.0; has_gpe = 0.0; has_time = 0.0; f_noun = 0.0; f_verb = 0.0

    handcrafted = torch.tensor([
        f_len, f_uniq, f_digit, f_punct, f_upper, has_image, has_question,
        has_person, has_gpe, has_time, f_noun, f_verb
    ], dtype=torch.float32).to(_device)

    emb = get_embedding(text)

    return torch.cat([handcrafted, emb])

def init_decision_model(weights_path: str = None, lr: float = 0.01, threshold: float = 0.5):
    global _model, _lr, _threshold, _last_weights_path, _optimizer
    _lr = float(lr)
    _threshold = float(threshold)
    _last_weights_path = weights_path

    sample_feat = _extract_features("seed")
    input_dim = sample_feat.shape[0]

    if _model is None:
        _model = DecisionMLP(input_dim).to(_device)

    _optimizer = optim.Adam(_model.parameters(), lr=_lr)

    if weights_path and os.path.exists(weights_path):
        try:
            checkpoint = torch.load(weights_path, map_location=_device)
            if hasattr(_model, 'load_state_dict_compatible'):
                 _model.load_state_dict_compatible(checkpoint['model_state'])
            else:
                 _model.load_state_dict(checkpoint['model_state'])

            if "threshold" in checkpoint:
                _threshold = float(checkpoint["threshold"])
            print(f"[Info] Successfully loaded weights from {weights_path}")
        except Exception as e:
            print(f"[Warning] Failed to load weights from {weights_path}. Model will be randomly initialized. Error: {e}")

def load_weights(weights_path: str):
    init_decision_model(weights_path, lr=_lr, threshold=_threshold)

def save_weights(weights_path: str):
    global _last_weights_path
    _last_weights_path = weights_path
    try:
        os.makedirs(os.path.dirname(weights_path), exist_ok=True)
        torch.save({
            'model_state': _model.state_dict(),
            'threshold': _threshold
        }, weights_path)
    except Exception:
        pass

def set_mode(mode: str):
    global _mode
    _mode = "train" if str(mode).lower().startswith("train") else "eval"

def set_threshold(th: float):
    global _threshold
    _threshold = float(th)

def begin_episode():
    global _trajectory, _episode_metrics
    _trajectory = []
    _episode_metrics["memory_lengths"] = []
    _episode_metrics["action_entropies"] = []

def end_episode(reward: float, epoch: int = 0):
    global _model, _baseline, _episode_metrics, _optimizer

    total_step_reward = sum(step.get("step_reward", 0.0) for step in _trajectory)

    final_reward = float(reward) * 10.0 + total_step_reward * 0.1

    _episode_metrics["reward"] = final_reward
    _episode_metrics["qa_reward"] = float(reward)
    _episode_metrics["selection_reward"] = total_step_reward

    normalized_reward = _normalize_reward(final_reward)
    adv = normalized_reward

    _episode_metrics["advantage"] = adv

    if _optimizer is None:
        _optimizer = optim.Adam(_model.parameters(), lr=_lr)

    loss = []

    entropy_coef = max(0.01, 0.05 - (epoch * 0.001))

    for step in _trajectory:
        a = 1.0 if step.get("action", 0) else 0.0

        feats = step.get("features")

        pred = _model(feats)
        log_prob = a * torch.log(pred + 1e-9) + (1 - a) * torch.log(1 - pred + 1e-9)
        step_loss = -adv * log_prob

        p_safe = torch.clamp(pred, 0.000001, 0.999999)
        dist_entropy = -p_safe * torch.log(p_safe) - (1 - p_safe) * torch.log(1 - p_safe)

        step_loss = step_loss - entropy_coef * dist_entropy

        loss.append(step_loss)

    if loss:
        _optimizer.zero_grad()
        total_loss = torch.stack(loss).sum()
        total_loss.backward()

        torch.nn.utils.clip_grad_norm_(_model.parameters(), max_norm=1.0)

        total_norm = 0.0
        for p in _model.parameters():
            if p.grad is not None:
                param_norm = p.grad.data.norm(2)
                total_norm += param_norm.item() ** 2
        total_norm = total_norm ** 0.5
        _episode_metrics["grad_norm"] = total_norm
        _episode_metrics["policy_loss"] = total_loss.item()

        _optimizer.step()
    else:
        _episode_metrics["grad_norm"] = 0.0
        _episode_metrics["policy_loss"] = 0.0

    try:
        _baseline = 0.9 * _baseline + 0.1 * final_reward
    except Exception:
        _baseline = final_reward
    _write_summary()
    _write_detailed_log(epoch, _lr)

def decide_memory(content: str, use_ratio: float = 0, load_weights_path: str = None) -> bool:
    global _accepted_count, _rejected_count, _model, _last_weights_path
    _ensure_log_file()

    if load_weights_path:

        if _model is None:
            load_weights(load_weights_path)
    if _model is None:
        init_decision_model()

    feats = _extract_features(content)

    with torch.no_grad():
        p = _model(feats).item()

    if _mode == "train":
        decision = (random.random() < p)
    else:
        decision = (p >= _threshold)

    try:
        if _mode == "train":

            p_safe = max(min(p, 0.999999), 0.000001)
            entropy = -p_safe * math.log(p_safe) - (1 - p_safe) * math.log(1 - p_safe)
            _episode_metrics["action_entropies"].append(entropy)

            if decision:
                _episode_metrics["memory_lengths"].append(len(content))
    except Exception:
        pass

    if decision:
        _accepted_count += 1
    else:
        _rejected_count += 1

    step_reward = 0.0
    if decision:
        if _current_step_is_positive:
            step_reward = 2.0
        else:
            step_reward = -0.5

    try:

        _trajectory.append({"features": feats, "action": 1 if decision else 0, "prob": p, "step_reward": step_reward})
    except Exception:
        pass
    _write_summary()
    return decision

def decide_content(content: str, load_weights_path: str = None, threshold: float = None, always: bool = None) -> bool:
    global _model, _last_weights_path, _threshold

    if load_weights_path is None:
        load_weights_path = DECIDE_CONTENT_WEIGHT_PATH

    if always is True: return True
    elif always is False: return False
    elif always is not None: print(f"Warning: Invalid value for 'always': {always}. Proceeding as if None.")

    if _model is None:
        if load_weights_path is None:

            return True
        else:
            load_weights(load_weights_path)
    elif load_weights_path is not None and load_weights_path != _last_weights_path:
         load_weights(load_weights_path)

    feats = _extract_features(content)
    with torch.no_grad():
        p = _model(feats).item()

    current_threshold = threshold if threshold is not None else _threshold
    decision = (p >= current_threshold)
    return decision

def parse_dialogue_turns(sample):
    conversation = sample.get("conversation", {})
    all_turns = []
    for key, value in conversation.items():
        if key.startswith("session_") and isinstance(value, list):
            for turn in value:
                dia_id = turn.get("dia_id")
                text = turn.get("text", "")
                if dia_id:
                    all_turns.append((dia_id, text))
    return all_turns

def get_labels_for_sample(sample):
    positive_ids = set()
    questions = sample.get("questions", [])
    for q in questions:
        evidences = q.get("question_evidence", [])
        for ev in evidences:
            positive_ids.add(ev)
    return positive_ids

def prepare_dataset(file_path):
    if not os.path.exists(file_path):
        return []
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    dataset = []
    for sample in data:
        positive_ids = get_labels_for_sample(sample)
        turns = parse_dialogue_turns(sample)
        for dia_id, text in turns:

            features = _extract_features(text).cpu()
            label = 1 if dia_id in positive_ids else 0
            dataset.append((features, label))
    return dataset

def evaluate_dataset(dataset, threshold=0.5):
    tp = 0; fp = 0; tn = 0; fn = 0
    _model.eval()
    with torch.no_grad():
        for features, label in dataset:
            feats_tensor = features.to(_device)
            p = _model(feats_tensor).item()
            pred = (p >= threshold)

            if pred and label: tp += 1
            elif pred and not label: fp += 1
            elif not pred and label: fn += 1
            else: tn += 1

    acc = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1, "tp": tp, "fp": fp, "tn": tn, "fn": fn}

def train_epoch_supervised(dataset, lr):
    global _model
    _model.train()
    optimizer = optim.Adam(_model.parameters(), lr=lr)
    criterion = nn.BCELoss()
    total_loss = 0

    random.shuffle(dataset)

    for features, label in dataset:
        feats_tensor = features.to(_device)
        label_tensor = torch.tensor([label], dtype=torch.float32).to(_device)

        optimizer.zero_grad()
        output = _model(feats_tensor)
        loss = criterion(output.view(-1), label_tensor)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(dataset)

def run_stage1(args):
    global _threshold
    print("=== [Stage 1] Supervised Training (MLP + Embeddings) ===")

    init_decision_model()

    print("Preparing datasets (extracting embeddings, this may take a while)...")
    train_data = prepare_dataset(args.train_path)
    val_data = prepare_dataset(args.val_path)
    test_data = prepare_dataset(args.test_path)

    if not train_data:
        print("Error: No training data found.")
        return

    print(f"Loaded {len(train_data)} training samples.")
    print(f"Starting Training (Epochs: {args.epochs}, LR: {args.lr})")

    best_val_f1 = 0.0
    best_state = None
    best_threshold = 0.5

    for epoch in range(1, args.epochs + 1):
        avg_loss = train_epoch_supervised(train_data, args.lr)

        best_f1_epoch = 0.0
        best_th_epoch = 0.5
        for th in [i * 0.05 for i in range(1, 20)]:
            metrics = evaluate_dataset(val_data, threshold=th)
            if metrics["f1"] > best_f1_epoch:
                best_f1_epoch = metrics["f1"]
                best_th_epoch = th

        if best_f1_epoch > best_val_f1:
            best_val_f1 = best_f1_epoch
            best_state = {
                "model_state": _model.state_dict(),
                "threshold": best_th_epoch
            }
            best_threshold = best_th_epoch
            print(f"Epoch {epoch:02d}: Loss={avg_loss:.4f} | New Best Val F1={best_f1_epoch:.4f} (Th={best_th_epoch:.2f})")
        else:
            if epoch % 5 == 0:
                print(f"Epoch {epoch:02d}: Loss={avg_loss:.4f} | Val F1={best_f1_epoch:.4f} (Best so far: {best_val_f1:.4f})")

    print("\n=== Stage 1 Completed ===")
    if best_state:
        _model.load_state_dict(best_state["model_state"])
        _threshold = best_state["threshold"]

        base, ext = os.path.splitext(args.weights_out)
        ext = ".pth"
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        final_weights_path = f"{base}_{ts}{ext}"

        save_weights(final_weights_path)
        print(f"Saved best weights to {final_weights_path}")

    print("\n=== Final Evaluation on Test Set ===")
    test_metrics = evaluate_dataset(test_data, threshold=_threshold)
    print(f"Test Metrics (Threshold={_threshold:.2f}):")
    print(f"  Accuracy:  {test_metrics['accuracy']:.4f}")
    print(f"  Precision: {test_metrics['precision']:.4f}")
    print(f"  Recall:    {test_metrics['recall']:.4f}")
    print(f"  F1 Score:  {test_metrics['f1']:.4f}")

def _compute_sample_reward(sample_metrics_list: list) -> float:
    if not sample_metrics_list:
        return 0.0
    f1_vals = [m.get("f1", 0.0) for m in sample_metrics_list]
    rougeL_vals = [m.get("rougeL_f", 0.0) for m in sample_metrics_list]
    bleu1_vals = [m.get("bleu1", 0.0) for m in sample_metrics_list]
    em_vals = [float(m.get("exact_match", 0.0)) for m in sample_metrics_list]
    f1_mean = statistics.mean(f1_vals) if f1_vals else 0.0
    rougeL_mean = statistics.mean(rougeL_vals) if rougeL_vals else 0.0
    bleu1_mean = statistics.mean(bleu1_vals) if bleu1_vals else 0.0
    em_mean = statistics.mean(em_vals) if em_vals else 0.0
    reward = w_f1 * f1_mean + w_rou * rougeL_mean + w_bleu * bleu1_mean + w_em * em_mean
    return float(reward)

def run_stage2(args):
    print("=== [Stage 2] Reinforcement Learning (Pipeline) ===")
    if True:
        from load_dateset import load_locomo_dataset
        from test import theMemoryAgent, evaluate_dataset as evaluate_dataset_llm
        from utils import calculate_metrics
        import memoryManager as _ours_mem_mod
        try:
            _ours_mem_mod.decide_memory = decide_memory
            _ours_mem_mod.decide_content = decide_memory
        except Exception:
            pass
        ts = datetime.now().strftime('%Y-%m-%d-%H-%M-%S')
        base_dir = os.path.dirname(args.weights_out)
        ex_dir = os.path.join(base_dir, ts)
        wt_dir = os.path.join(base_dir, ts)
        res_info_dir = os.path.join(wt_dir, "resInfo")
        try:
            os.makedirs(ex_dir, exist_ok=True)
            os.makedirs(wt_dir, exist_ok=True)
            os.makedirs(res_info_dir, exist_ok=True)
        except Exception:
            pass
        _ensure_log_file()

        if _log_file_path:
            detail_info_dir = os.path.join(os.path.dirname(_log_file_path), "detailInfo")
            os.makedirs(detail_info_dir, exist_ok=True)
            ts_detail = datetime.now().strftime("%Y%m%d_%H%M%S")
            detail_log_path = os.path.join(detail_info_dir, f"error_analysis_{ts_detail}.log")
        else:
            detail_log_path = None

        def log_detail_info(info_type: str, content: dict):
            if not detail_log_path: return
            try:
                log_entry = {
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "type": info_type,
                    "content": content
                }
                with open(detail_log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")
            except Exception:
                pass

        if args.init_weights:
            init_decision_model(weights_path=args.init_weights, lr=args.lr, threshold=args.threshold)
        else:
            init_decision_model(weights_path=None, lr=args.lr, threshold=args.threshold)

        if args.backend == 'vllm':
            if args.vllm_base_url:
                os.environ['VLLM_BASE_URL'] = args.vllm_base_url
            if args.vllm_api_key:
                os.environ['VLLM_API_KEY'] = args.vllm_api_key
            print(f"Set vLLM env vars: URL={os.environ.get('VLLM_BASE_URL')}")

        best_f1 = -1.0
        best_bleu1 = -1.0
        best_reward = -float('inf')
        best_rougel = -1.0

        set_mode("train")

        reward_schedule = {}
        if args.reward_config and os.path.exists(args.reward_config):
            try:
                with open(args.reward_config, "r", encoding="utf-8") as f:
                    reward_schedule = json.load(f)
                print(f"Loaded reward schedule from {args.reward_config}")
            except Exception as e:
                print(f"Failed to load reward config: {e}")

        for epoch in range(args.epochs):

            epoch_str = str(epoch)
            if epoch_str in reward_schedule:
                schedule = reward_schedule[epoch_str]
                global w_f1, w_rou, w_bleu, w_em
                if "w_f1" in schedule: w_f1 = float(schedule["w_f1"])
                if "w_rou" in schedule: w_rou = float(schedule["w_rou"])
                if "w_bleu" in schedule: w_bleu = float(schedule["w_bleu"])
                if "w_em" in schedule: w_em = float(schedule["w_em"])
                print(f"[Epoch {epoch}] Updated reward weights: F1={w_f1}, ROU={w_rou}, BLEU={w_bleu}, EM={w_em}")

            samples = load_locomo_dataset(args.train_path)
            if args.ratio < 1.0:
                num_samples = max(1, int(len(samples) * args.ratio))
                samples = samples[:num_samples]
            allow_categories = [1, 2, 3, 4, 5]

            def get_positive_ids(sample):
                ids = set()
                for q in sample.qa:
                    if hasattr(q, 'evidence') and q.evidence:
                        ids.update(q.evidence)
                return ids

            epoch_f1_sum = 0.0
            epoch_bleu1_sum = 0.0
            epoch_rougel_sum = 0.0
            epoch_reward_sum = 0.0
            epoch_qa_count = 0
            epoch_sample_count = 0

            for sample_idx, sample in enumerate(samples):
                begin_episode()

                positive_ids = get_positive_ids(sample)

                agent = theMemoryAgent(args.model_name, args.backend, args.retrieve_k, args.temperature)
                for _, turns in sample.conversation.sessions.items():
                    for turn in turns.turns:
                        dt = turns.date_time
                        content = "Speaker " + turn.speaker + "says : " + turn.text

                        is_positive = turn.dia_id in positive_ids
                        set_current_step_label(is_positive)

                        agent.add_EMU_note(content, time=dt)
                sample_metrics_list = []
                for qa in sample.qa:
                    try:
                        cat = int(qa.category) if qa.category is not None else 0
                    except Exception:
                        cat = 0
                    if cat in allow_categories:
                        prediction, user_prompt, raw_context = agent.answer_question(qa.question, cat, qa.final_answer)

                        debug_info = {
                            "question": qa.question,
                            "raw_prediction": prediction,
                            "final_answer": qa.final_answer,
                            "category": cat,
                            "retrieved_context": str(raw_context)[:1000],
                            "sample_stats": {
                                "accepted_memories": _accepted_count,
                                "rejected_memories": _rejected_count
                            }
                        }

                        if not prediction or len(str(prediction).strip()) == 0:
                            print(f"[DEBUG_QA_FAIL] Empty prediction received. Debug info: {json.dumps(debug_info, ensure_ascii=False)}")
                            log_detail_info("EMPTY_PREDICTION", debug_info)

                        try:
                            prediction = json.loads(prediction)["answer"]
                        except Exception as e_parse:

                            if prediction and len(str(prediction).strip()) > 0:
                                debug_info["parse_error"] = str(e_parse)
                                print(f"[DEBUG_QA_FAIL] JSON Parse Error. Debug info: {json.dumps(debug_info, ensure_ascii=False)}")
                                log_detail_info("JSON_PARSE_ERROR", debug_info)
                            pass

                        if qa.final_answer:
                            metrics = calculate_metrics(prediction, qa.final_answer)

                            debug_info["parsed_prediction"] = prediction
                            debug_info["metrics"] = metrics

                            if metrics.get("f1", 0) == 0 and metrics.get("rougeL_f", 0) == 0:
                                print(f"[DEBUG_REWARD] Zero metrics detected: {json.dumps(debug_info, ensure_ascii=False)}")
                                log_detail_info("ZERO_METRICS", debug_info)

                        else:
                            metrics = {"exact_match": 0, "f1": 0.0, "rouge1_f": 0.0, "rouge2_f": 0.0, "rougeL_f": 0.0, "bleu1": 0.0, "bleu2": 0.0, "bleu3": 0.0, "bleu4": 0.0, "bert_f1": 0.0, "meteor": 0.0, "sbert_similarity": 0.0}
                        sample_metrics_list.append(metrics)

                        epoch_f1_sum += metrics.get("f1", 0.0)
                        epoch_bleu1_sum += metrics.get("bleu1", 0.0)
                        epoch_rougel_sum += metrics.get("rougeL_f", 0.0)
                        epoch_qa_count += 1

                try:
                    del metrics
                except UnboundLocalError:
                    pass

                f1_vals = [m.get("f1", 0.0) for m in sample_metrics_list]
                rougeL_vals = [m.get("rougeL_f", 0.0) for m in sample_metrics_list]
                bleu1_vals = [m.get("bleu1", 0.0) for m in sample_metrics_list]
                em_vals = [float(m.get("exact_match", 0.0)) for m in sample_metrics_list]
                f1_mean = statistics.mean(f1_vals) if f1_vals else 0.0
                rougeL_mean = statistics.mean(rougeL_vals) if rougeL_vals else 0.0
                bleu1_mean = statistics.mean(bleu1_vals) if bleu1_vals else 0.0
                em_mean = statistics.mean(em_vals) if em_vals else 0.0
                reward = float(w_f1 * f1_mean + w_rou * rougeL_mean + w_bleu * bleu1_mean + w_em * em_mean)

                end_episode(reward, epoch=epoch)

                epoch_reward_sum += _episode_metrics["reward"]
                epoch_sample_count += 1

            epoch_weight_file = os.path.join(wt_dir, f"rl_decider_epoch_{epoch}.json")
            save_weights(epoch_weight_file)
            print(f"[Epoch {epoch}] Weights saved to: {epoch_weight_file}")

            print(f"\n[Epoch {epoch}] Running Evaluation on Test Set...")
            epoch_res_dir = os.path.join(res_info_dir, f"epoch_{epoch}")
            os.makedirs(epoch_res_dir, exist_ok=True)
            epoch_test_out_file = os.path.join(epoch_res_dir, f"result_epoch_{epoch}.json")

            set_mode("eval")

            try:

                test_results = evaluate_dataset_llm(
                    dataset_path=args.test_path,
                    model=args.model_name,
                    output_path=epoch_test_out_file,
                    ratio=args.ratio,
                    backend=args.backend,
                    temperature_c5=args.temperature,
                    retrieve_k=args.retrieve_k,
                    vllm_base_url=args.vllm_base_url,
                    vllm_api_key=args.vllm_api_key
                )

                current_test_f1 = 0.0
                current_test_bleu1 = 0.0
                current_test_rougel = 0.0
                current_test_reward = 0.0

                if test_results and "aggregate_metrics" in test_results:
                    agg = test_results["aggregate_metrics"]

                    f1_sum = 0.0
                    bleu1_sum = 0.0
                    rougel_sum = 0.0
                    cat_count = 0

                    for cat, metrics in agg.items():
                        cat_count += 1
                        if "f1" in metrics: f1_sum += metrics["f1"].get("mean", 0.0)
                        if "bleu1" in metrics: bleu1_sum += metrics["bleu1"].get("mean", 0.0)
                        if "rougeL_f" in metrics: rougel_sum += metrics["rougeL_f"].get("mean", 0.0)

                    if cat_count > 0:
                        current_test_f1 = f1_sum / cat_count
                        current_test_bleu1 = bleu1_sum / cat_count
                        current_test_rougel = rougel_sum / cat_count

                        current_test_reward = 0.5 * current_test_f1 + 0.3 * current_test_rougel + 0.2 * current_test_bleu1

                    print(f"[Epoch {epoch} Test Stats] F1: {current_test_f1:.4f}, BLEU1: {current_test_bleu1:.4f}, RougeL: {current_test_rougel:.4f}")

                    if current_test_f1 > best_f1:
                        best_f1 = current_test_f1
                        best_f1_path = os.path.join(wt_dir, "best_F1.json")
                        save_weights(best_f1_path)
                        print(f"[Epoch {epoch}] New Best Test F1 ({best_f1:.4f})! Saved to {best_f1_path}")

                    if current_test_bleu1 > best_bleu1:
                        best_bleu1 = current_test_bleu1
                        best_bleu_path = os.path.join(wt_dir, "best_BLEU.json")
                        save_weights(best_bleu_path)
                        print(f"[Epoch {epoch}] New Best Test BLEU1 ({best_bleu1:.4f})! Saved to {best_bleu_path}")

                    if current_test_rougel > best_rougel:
                        best_rougel = current_test_rougel
                        best_rougel_path = os.path.join(wt_dir, "best_RougeL.json")
                        save_weights(best_rougel_path)
                        print(f"[Epoch {epoch}] New Best Test RougeL ({best_rougel:.4f})! Saved to {best_rougel_path}")

                    if current_test_reward > best_reward:
                        best_reward = current_test_reward
                        best_reward_path = os.path.join(wt_dir, "best_Reward.json")
                        save_weights(best_reward_path)
                        print(f"[Epoch {epoch}] New Best Test Reward ({best_reward:.4f})! Saved to {best_reward_path}")

                epoch_weight_path = os.path.join(wt_dir, f"epoch_{epoch}.json")
                save_weights(epoch_weight_path)
                print(f"[Epoch {epoch}] Weights saved to: {epoch_weight_path}")

                eval_script_path = os.path.join(os.path.dirname(__file__), "eval_gt.py")
                if not os.path.exists(eval_script_path):
                     eval_script_path = "EMA/eval_gt.py"

                if os.path.exists(eval_script_path):
                    cmd = [
                        sys.executable,
                        eval_script_path,
                        "--ans", epoch_test_out_file,
                        "--gt", args.test_path
                    ]

                    subprocess.run(cmd, check=False)
                else:
                    print("Evaluation script not found, skipping sim result generation.")

            except Exception as e:
                print(f"[Epoch {epoch}] Evaluation failed: {e}")

            print(f"[Epoch {epoch}] Evaluation completed.")

            set_mode("train")

        weight_file = os.path.join(wt_dir, "rl_decider.json")
        save_weights(weight_file)
        print(f"\n=== Stage 2 Completed ===")
        print(f"Weights saved to: {weight_file}")
        print(f"\n=== Final Evaluation on Test Set (Stage 2) ===")
        set_mode("eval")
        set_threshold(args.threshold)
        load_weights(weight_file)

        ts2 = datetime.now().strftime("%Y%m%d_%H%M%S")
        test_out_file = os.path.join(res_info_dir, f"result_{ts2}.json")
        try:
            test_results = evaluate_dataset_llm(
                dataset_path=args.test_path,
                model=args.model_name,
                output_path=test_out_file,
                ratio=args.ratio,
                backend=args.backend,
                temperature_c5=args.temperature,
                retrieve_k=args.retrieve_k,
                vllm_base_url=args.vllm_base_url,
                vllm_api_key=args.vllm_api_key
            )

            print(f"Full test results saved to: {test_out_file}")

            print("Freeing memory before running evaluation script...")
            global _embedding_model, _embedding_tokenizer, _model
            _embedding_model = None
            _embedding_tokenizer = None
            _model = None
            import gc
            gc.collect()
            torch.cuda.empty_cache()

            print("\n=== Running Evaluation Script (eval_gt.py) ===")
            eval_script_path = os.path.join(os.path.dirname(__file__), "eval_gt.py")
            if not os.path.exists(eval_script_path):
                 eval_script_path = load_path_config('MemDecider.py', 'EVAL_SCRIPT_PATH', default='path/need/be/set/in/hardcoded_paths.yaml')

            if eval_script_path and os.path.exists(eval_script_path):
                cmd = [
                    sys.executable,
                    eval_script_path,
                    "--ans", test_out_file,
                    "--gt", args.test_path
                ]
                print(f"Executing: {' '.join(cmd)}")
                try:
                    subprocess.run(cmd, check=True)
                except Exception as e:
                    print(f"Failed to run evaluation script: {e}")
            else:
                print("Evaluation script not found.")

        except Exception as e:
            print(f"Error during test set evaluation: {e}")
        return

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Memory Decision Training (Stage 1 & Stage 2)")
    parser.add_argument("--mode", type=str, required=True, choices=["stage1", "stage2"],
                        help="Training mode: 'stage1' (Supervised) or 'stage2' (RL Pipeline)")
    parser.add_argument("--train_path", type=str, default=load_path_config('MemDecider.py', 'TRAIN_PATH', default='path/need/be/set/in/hardcoded_paths.yaml'))
    parser.add_argument("--val_path", type=str, default=load_path_config('MemDecider.py', 'VAL_PATH', default='path/need/be/set/in/hardcoded_paths.yaml'))
    parser.add_argument("--test_path", type=str, default=load_path_config('MemDecider.py', 'TEST_PATH', default='path/need/be/set/in/hardcoded_paths.yaml'))
    parser.add_argument("--outputDir", type=str, default=load_path_config('MemDecider.py', 'OUTPUT_DIR', default='path/need/be/set/in/hardcoded_paths.yaml'), help="Output directory")
    parser.add_argument("--init_weights", type=str, default=None, help="Path to initial weights (optional)")
    parser.add_argument("--lr", type=float, default=0.0001, help="Learning rate (Lower for embedding fine-tuning if enabled)")
    parser.add_argument("--epochs", type=int, default=50, help="Number of epochs")
    parser.add_argument("--threshold", type=float, default=0.5, help="Decision threshold")
    parser.add_argument("--model_name", type=str, default="qwen2.5-7b", help="LLM Model Name")
    parser.add_argument("--backend", type=str, default="vllm", help="LLM Backend (vllm, openai, etc.)")
    parser.add_argument("--temperature", type=float, default=0.5, help="LLM Temperature")
    parser.add_argument("--retrieve_k", type=int, default=10, help="Number of memories to retrieve")
    parser.add_argument("--vllm_base_url", type=str, default="http://localhost:8000/v1", help="vLLM Base URL")
    parser.add_argument("--vllm_api_key", type=str, default=None, help="vLLM API Key")
    parser.add_argument("--ratio", type=float, default=0.1, help="Ratio of training data to use in Stage 2 (for speed)")
    parser.add_argument("--weight", type=str, default=None, help="Path to a weight file to load as initialization (overrides init_weights)")

    parser.add_argument("--w_f1", type=float, default=0.5, help="Weight for F1 score")
    parser.add_argument("--w_rou", type=float, default=0.3, help="Weight for Rouge-L score")
    parser.add_argument("--w_bleu", type=float, default=0.2, help="Weight for BLEU-1 score")
    parser.add_argument("--w_em", type=float, default=0.1, help="Weight for Exact Match score")
    parser.add_argument("--reward_config", type=str, default=None, help="Path to reward config json file")

    args = parser.parse_args()
    if not args.vllm_api_key:
        args.vllm_api_key = API_token

    w_f1 = args.w_f1
    w_rou = args.w_rou
    w_bleu = args.w_bleu
    w_em = args.w_em

    if args.weight:
        if os.path.exists(args.weight):
            args.init_weights = args.weight
            print(f"Using provided weight file for initialization: {args.weight}")
        else:
            print(f"Warning: Provided weight file not found: {args.weight}")

    ts_folder = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_out = os.path.join(args.outputDir, ts_folder)
    log_dir = os.path.join(base_out, "logs")
    weight_dir = os.path.join(base_out, "weights")
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(weight_dir, exist_ok=True)

    LOG_DIR_DEFAULT = log_dir

    args.weights_out = os.path.join(weight_dir, "memory_decision_weights.json")

    if args.mode == "stage1":
        run_stage1(args)
    elif args.mode == "stage2":
        run_stage2(args)
