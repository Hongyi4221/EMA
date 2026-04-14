#!/usr/bin/env python3
"""
Train Pipeline Script
Based on pipeline_test.py but adapted for training MemDecider.py
"""

import os
import sys
import subprocess
import argparse
import json
import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional
import time
from path_loader import load_path_config

# Target training script path
TARGET_SCRIPT_PATH = load_path_config('pipeline_train.py', 'TARGET_SCRIPT_PATH', default='path/need/be/set/in/hardcoded_paths.yaml')

class TrainLogger:
    """Training Logger"""
    
    def __init__(self, log_file: str, enable_logging: bool = True):
        self.log_file = log_file
        self.enable_logging = enable_logging
        
        if self.enable_logging:
            os.makedirs(os.path.dirname(log_file), exist_ok=True)
            
            logger_name = f"pipeline_train.{Path(log_file).stem}"
            logger = logging.getLogger(logger_name)
            logger.setLevel(logging.INFO)
            logger.propagate = False

            for h in list(logger.handlers):
                try:
                    logger.removeHandler(h)
                except Exception:
                    pass

            formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')

            file_handler = logging.FileHandler(log_file, encoding='utf-8')
            file_handler.setLevel(logging.INFO)
            file_handler.setFormatter(formatter)

            stream_handler = logging.StreamHandler()
            stream_handler.setLevel(logging.INFO)
            stream_handler.setFormatter(formatter)

            logger.addHandler(file_handler)
            logger.addHandler(stream_handler)

            self.logger = logger
        else:
            self.logger = None
    
    def log_info(self, message: str):
        """Log information"""
        if self.enable_logging and self.logger:
            self.logger.info(message)
        else:
            print(message)


class TrainPipeline:
    """Training Pipeline"""
    
    def __init__(self, 
                 script_path: str = TARGET_SCRIPT_PATH):
        self.script_path = Path(script_path)
        
    def run_training(self, args_ns: argparse.Namespace):
        """
        Run a single training session
        """
        ts_folder = datetime.now().strftime("%Y%m%d_%H%M%S")

        output_dir = Path(args_ns.outputDir)
        pipeline_log_dir = output_dir / "pipe_logs" / ts_folder
        pipeline_log_dir.mkdir(parents=True, exist_ok=True)
        
        log_file = pipeline_log_dir / "pipeline.log"
        logger = TrainLogger(str(log_file), True)
        
        logger.log_info(f"Starting training pipeline, script path: {self.script_path}")
        
        if not self.script_path.exists():
            logger.log_info(f"Error: Target script does not exist {self.script_path}")
            return

        cmd = [sys.executable, "-u", str(self.script_path)]
        
        args_dict = vars(args_ns)
        
        for key, value in args_dict.items():
            if value is None:
                continue
            cmd.append(f"--{key}")
            cmd.append(str(value))

        logger.log_info(f"Executing command: {' '.join(cmd)}")
        
        env = os.environ.copy()
        
        start_time = datetime.now()
        
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                env=env,
                bufsize=1
            )
            

            epoch_pattern_stage1 = re.compile(r"Epoch\s+(\d+):\s+Loss=")
            epoch_pattern_weights = re.compile(r"\[Epoch\s+(\d+)\] Weights saved to:\s+(.+)")
            epoch_pattern_eval_done = re.compile(r"\[Epoch\s+(\d+)\] Evaluation completed\.")
            
            current_epoch = -1
            current_epoch_weights_path = None
            
            for line in proc.stdout:
                line = line.rstrip()
                logger.log_info(line)
                
                m1 = epoch_pattern_stage1.search(line)
                if m1:
                    ep = int(m1.group(1))
                    if ep != current_epoch:
                        current_epoch = ep
                
                m_w = epoch_pattern_weights.search(line)
                if m_w:
                    ep = int(m_w.group(1))
                    path = m_w.group(2).strip()
                    current_epoch_weights_path = path
                
                m_done = epoch_pattern_eval_done.search(line)
                if m_done:
                    ep = int(m_done.group(1))
                    current_epoch = ep
                    logger.log_info(f"\n[Epoch {ep}] Evaluation completed")

            rc = proc.wait()
            end_time = datetime.now()
            duration = end_time - start_time
            
            if rc == 0:
                logger.log_info("Training execution successful")
            else:
                logger.log_info(f"Training failed, return code: {rc}")

        except Exception as e:
            logger.log_info(f"Exception occurred during execution: {e}")
        
        finally:
            logger.log_info(f"Experiment completed, results saved in: {output_dir}")

def main():
    parser = argparse.ArgumentParser(description="Train Pipeline for Memory Decision")
    
    parser.add_argument("--mode", type=str, required=True, choices=["stage1", "stage2"],
                        help="Training mode: 'stage1' (Supervised) or 'stage2' (RL Pipeline)")
    parser.add_argument("--train_path", type=str, default=load_path_config('pipeline_train.py', 'TRAIN_PATH', default='path/need/be/set/in/hardcoded_paths.yaml'))
    parser.add_argument("--val_path", type=str, default=load_path_config('pipeline_train.py', 'VAL_PATH', default='path/need/be/set/in/hardcoded_paths.yaml'))
    parser.add_argument("--test_path", type=str, default=load_path_config('pipeline_train.py', 'TEST_PATH', default='path/need/be/set/in/hardcoded_paths.yaml'))
    parser.add_argument("--outputDir", type=str, default=load_path_config('pipeline_train.py', 'OUTPUT_DIR', default='path/need/be/set/in/hardcoded_paths.yaml'), help="Output directory")
    parser.add_argument("--init_weights", type=str, default=None, help="Path to initial weights (optional)")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--epochs", type=int, default=50, help="Number of epochs")
    parser.add_argument("--threshold", type=float, default=0.5, help="Decision threshold")
    parser.add_argument("--model_name", type=str, default="qwen2.5-7b", help="LLM Model Name")
    parser.add_argument("--backend", type=str, default="vllm", help="LLM Backend")
    parser.add_argument("--temperature", type=float, default=0.5, help="LLM Temperature")
    parser.add_argument("--retrieve_k", type=int, default=10, help="Number of memories to retrieve")
    parser.add_argument("--vllm_base_url", type=str, default="http://localhost:8000/v1", help="vLLM Base URL")
    parser.add_argument("--vllm_api_key", type=str, default=None, help="vLLM API Key")
    parser.add_argument("--ratio", type=float, default=0.1, help="Ratio of training data")
    parser.add_argument("--weight", type=str, default=None, help="Path to a weight file to load as initialization (overrides init_weights)")
    
    parser.add_argument("--w_f1", type=float, default=0.5, help="Weight for F1 score")
    parser.add_argument("--w_rou", type=float, default=0.3, help="Weight for Rouge-L score")
    parser.add_argument("--w_bleu", type=float, default=0.2, help="Weight for BLEU-1 score")
    parser.add_argument("--w_em", type=float, default=0.1, help="Weight for Exact Match score")
    parser.add_argument("--reward_config", type=str, default=None, help="Path to reward config json file")
    
    args = parser.parse_args()
    
    pipeline = TrainPipeline()
    
    pipeline.run_training(args)

if __name__ == "__main__":
    main()
