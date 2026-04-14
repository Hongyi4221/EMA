#!/usr/bin/env python3
"""
AgenticMemory Pipeline Script
"""

import os
import sys
import subprocess
import argparse
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional
import time
import shutil
import codecs
from path_loader import load_path_config
import nltk

# Download required NLTK data
nltk.data.path = load_path_config('pipeline_test.py', 'NLTK_DATA_PATH', default=['path/need/be/set/in/hardcoded_paths.yaml'])

try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('wordnet')
    print("Find nltk success")
except LookupError:
    print("Not Find , please check NLTK ,or now downloading")
    nltk.download('punkt')
    nltk.download('wordnet')
DEFAULT_SCRIPT_PATH = load_path_config('pipeline_test.py', 'DEFAULT_SCRIPT_PATH', default='path/need/be/set/in/hardcoded_paths.yaml')

class ExperimentLogger:
    """Experiment Logger"""
    
    def __init__(self, log_file: str, enable_logging: bool = True):
        self.log_file = log_file
        self.enable_logging = enable_logging
        self.timestamps = {}
        
        if self.enable_logging:
            # Create log directory
            os.makedirs(os.path.dirname(log_file), exist_ok=True)
            
            # Create a separate logger for each experiment to avoid writing to the previous log file during batch experiments
            logger_name = f"amem_pipeline.{Path(log_file).stem}"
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
    
    def log_timestamp(self, event: str):
        """Log timestamp"""
        timestamp = datetime.now()
        self.timestamps[event] = timestamp
        
        if self.enable_logging and self.logger:
            self.logger.info(f"{event}: {timestamp.strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]}")
    
    def log_info(self, message: str):
        """Log information"""
        if self.enable_logging and self.logger:
            self.logger.info(message)
        else:
            print(message)
            
    def write_raw(self, content: str):
        """Write raw content directly to log file without formatting (for progress bars, etc.)"""
        if self.enable_logging and self.logger:
            for handler in self.logger.handlers:
                if isinstance(handler, logging.FileHandler):
                    handler.stream.write(content)
                    handler.stream.flush()
    
    def log_parameters(self, params: Dict[str, Any]):
        """Log experiment parameters"""
        if self.enable_logging and self.logger:
            self.logger.info("=" * 50)
            self.logger.info("Experiment Configuration:")
            self.logger.info("=" * 50)
            
            for key, value in params.items():
                self.logger.info(f"{key:20}: {value}")
            
            self.logger.info("=" * 50)
    
    def calculate_and_log_durations(self):
        """Calculate and log durations"""
        if not self.enable_logging or not self.logger:
            return
        
        if 'experiment_start' in self.timestamps and 'experiment_end' in self.timestamps:
            total_duration = self.timestamps['experiment_end'] - self.timestamps['experiment_start']
            self.logger.info(f"Total Duration: {self._format_duration(total_duration)}")
        
        if 'data_loaded' in self.timestamps and 'evaluation_completed' in self.timestamps:
            eval_duration = self.timestamps['evaluation_completed'] - self.timestamps['data_loaded']
            self.logger.info(f"Experiment Duration: {self._format_duration(eval_duration)}")
    
    def _format_duration(self, duration):
        """Format duration as 'a hours b minutes c seconds d milliseconds'"""
        total_seconds = int(duration.total_seconds())
        milliseconds = int(duration.microseconds / 1000)
        
        hours = total_seconds // 3600
        minutes = (total_seconds % 3600) // 60
        seconds = total_seconds % 60
        
        return f"{hours}h {minutes}m {seconds}s {milliseconds}ms"


class thePipeLine:
    """AgenticMemory Experiment Pipeline"""
    
    def __init__(self, 
                 pipe_out_dir: str = None, 
                 script_path: Optional[str] = DEFAULT_SCRIPT_PATH,
                 sim_json: bool = True):
        
        # Load default pipe_out_dir from path_loader if not provided
        if pipe_out_dir is None:
            pipe_out_dir = load_path_config('pipeline_test.py', 'PIPE_OUT_DIR', default='path/need/be/set/in/hardcoded_paths.yaml')
            
        self.pipe_out_dir = Path(pipe_out_dir)
        self.script_path = Path(script_path) if script_path else (Path(__file__).parent / "test.py")
        
        self.sim_json = sim_json
        
        self.pipe_out_dir.mkdir(parents=True, exist_ok=True)
    
    def create_experiment_dir(self) -> Path:
        """Create directory for the current experiment (ensure uniqueness)"""
        base_ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        experiment_dir = self.pipe_out_dir / base_ts

        if experiment_dir.exists():
            suffix = 1
            while True:
                candidate = self.pipe_out_dir / f"{base_ts}_{suffix}"
                if not candidate.exists():
                    experiment_dir = candidate
                    break
                suffix += 1

        experiment_dir.mkdir(parents=True, exist_ok=True)
        return experiment_dir
    
    def _kill_gpu_processes(self, logger: ExperimentLogger):
        """
        Force release GPU memory by killing python processes with high memory usage under the current user.
        This uses a rather aggressive strategy: clean up all python processes (excluding self).
        """
        try:
            import psutil
            current_pid = os.getpid()
            logger.log_info("Attempting to release GPU/memory resources...")
            parent = psutil.Process(current_pid)
            children = parent.children(recursive=True)
            for child in children:
                try:
                    logger.log_info(f"Terminating child process: {child.pid} ({child.name()})")
                    child.kill()
                except psutil.NoSuchProcess:
                    pass
            
            _, alive = psutil.wait_procs(children, timeout=3)
            if alive:
                logger.log_info(f"Still {len(alive)} child processes remaining, attempting forced cleanup")
                for p in alive:
                    try:
                        p.kill()
                    except:
                        pass
            
            
            logger.log_info("Resource release operation completed")
            
        except Exception as e:
            logger.log_info(f"Exception occurred while releasing resources: {e}")

    def run_experiment(self, 
                     dataset: str = None,
                     model: str = "qwen2.5-7b", 
                     ratio: float = 0.1,
                     backend: str = "vllm",
                     temperature_c5: float = 0.5,
                     retrieve_k: int = 10,
                     vllm_base_url: str = "http://localhost:8000/v1",
                     vllm_api_key: str = "not-needed",
                     log: bool = True,
                     cuda_visible_devices: Optional[str] = None) -> Dict[str, Any]:
        """
        Run a single experiment
        
        Args:
            dataset: Dataset path
            model: Model name
            ratio: Dataset evaluation ratio
            backend: Backend type
            temperature_c5: Temperature parameter
            retrieve_k: Retrieval parameter k
            vllm_base_url: vLLM Base URL
            vllm_api_key: vLLM API Key
            log: Whether to enable logging
            
        Returns:
            Experiment result dictionary
        """
        if dataset is None:
            dataset = load_path_config('pipeline_test.py', 'DATASET_PATH', default='path/need/be/set/in/hardcoded_paths.yaml')

        # Create experiment directory
        experiment_dir = self.create_experiment_dir()
        
        timestamp = experiment_dir.name
        output_file = experiment_dir / f"result_{timestamp}.json"
        log_file = experiment_dir / f"{timestamp}.log"
        summary_path = experiment_dir / f"sum_{timestamp}.txt"
        
        # Initialize logger
        logger = ExperimentLogger(str(log_file), log)
        
        logger.log_timestamp("experiment_start")
        logger.log_info(f"Experiment started, directory: {experiment_dir}")
        
        # Log experiment parameters
        params = {
            "dataset": dataset,
            "model": model,
            "ratio": ratio,
            "backend": backend,
            "temperature_c5": temperature_c5,
            "retrieve_k": retrieve_k,
            "vllm_base_url": vllm_base_url,
            "vllm_api_key": vllm_api_key,
            "output_file": str(output_file),
            "experiment_dir": str(experiment_dir),
            "CUDA_VISIBLE_DEVICES": cuda_visible_devices if cuda_visible_devices is not None else "(Not Set)"
        }
        logger.log_parameters(params)
        

        if not self.script_path.exists():
            logger.log_info(f"Specified experiment script does not exist: {self.script_path}")
            return {
                "success": False,
                "experiment_dir": str(experiment_dir),
                "error": f"Script not found: {self.script_path}"
            }

        cmd = [
            sys.executable, "-u", str(self.script_path),
            "--dataset_path", dataset,
            "--model", model,
            "--output_dir", str(experiment_dir),
            "--ratio", str(ratio),
            "--backend", backend,
            "--temperature_c5", str(temperature_c5),
            "--retrieve_k", str(retrieve_k),
            "--vllm_base_url", vllm_base_url,
            "--vllm_api_key", vllm_api_key
        ]
        
        logger.log_info(f"Executing command: {' '.join(cmd)}")

        env = os.environ.copy()
        if cuda_visible_devices is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(cuda_visible_devices)
            logger.log_info(f"Set environment variable CUDA_VISIBLE_DEVICES={env['CUDA_VISIBLE_DEVICES']}")
        
        result_success: Optional[bool] = None
        experiment_result: Optional[Dict[str, Any]] = None
        error_msg_text: Optional[str] = None
        sim_path_default = output_file.parent / f"sim_{output_file.name}"

        try:
            logger.log_timestamp("data_loaded")

            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=False, 
                env=env,
                cwd=str(Path(__file__).parent),
                bufsize=0 
            )

            captured_output_str = ""
            decoder = codecs.getincrementaldecoder("utf-8")(errors='replace')

            while True:
                chunk = proc.stdout.read(1)
                if not chunk:
                    break
                
                sys.stdout.buffer.write(chunk)
                sys.stdout.buffer.flush()
                
                text_chunk = decoder.decode(chunk, final=False)
                if text_chunk:
                    logger.write_raw(text_chunk)
                    captured_output_str += text_chunk

            rc = proc.wait()

            logger.log_timestamp("evaluation_completed")

            if rc == 0:
                logger.log_info("Experiment execution successful")
                
                if output_file.exists():
                    try:
                        with open(output_file, 'r', encoding='utf-8') as f:
                            experiment_result = json.load(f)
                        logger.log_info(f"Result saved to: {output_file}")
                    except Exception as e:
                        logger.log_info(f"Failed to read result file: {e}")
                
                # If simplified JSON is enabled, execute eval_gt.py to generate metrics file
                if self.sim_json and output_file.exists():
                    sim_path = sim_path_default
                    EVAL_SCRIPT_PATH = load_path_config('MemDecider.py', 'EVAL_SCRIPT_PATH', default=os.path.join(os.path.dirname(__file__), "eval_gt.py"))
                    if os.path.isfile(EVAL_SCRIPT_PATH):
                        try:
                            logger.log_info(f"Starting metrics calculation: {EVAL_SCRIPT_PATH}")
                            logger.log_info(f"Answer: {output_file}")
                            logger.log_info(f"GT: {dataset}")
                            
                            sim_proc = subprocess.Popen(
                                [sys.executable, "-u", EVAL_SCRIPT_PATH, 
                                 "--ans", str(output_file), 
                                 "--gt", dataset,
                                 "--outputDir", str(experiment_dir)],
                                stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT,
                                text=True,
                                bufsize=1
                            )
                            
                            new_sim_path = None
                            new_full_res_path = None
                            
                            assert sim_proc.stdout is not None
                            for line in sim_proc.stdout:
                                line = line.rstrip()
                                if logger.enable_logging and logger.logger:
                                    logger.logger.info(line)
                                else:
                                    print(line)
                                
                                if "Simplified result saved to" in line:
                                    parts = line.split("Simplified result saved to")
                                    if len(parts) > 1:
                                        new_sim_path = Path(parts[1].strip())
                                if "Full result saved to" in line:
                                    parts = line.split("Full result saved to")
                                    if len(parts) > 1:
                                        new_full_res_path = Path(parts[1].strip())

                            sim_rc = sim_proc.wait()
                            
                            if sim_rc == 0:
                                if new_sim_path and new_sim_path.exists():
                                    sim_path = new_sim_path
                                    logger.log_info(f"Simplified JSON saved to: {sim_path}")
                                else:
                                    logger.log_info("Simplified JSON path not captured from output or file does not exist")

                                if new_full_res_path and new_full_res_path.exists():
                                    try:
                                        with open(new_full_res_path, 'r', encoding='utf-8') as f:
                                            experiment_result = json.load(f)
                                        logger.log_info(f"Loaded full result with metrics: {new_full_res_path}")
                                    except Exception as e:
                                        logger.log_info(f"Failed to read full metrics file: {e}")
                            else:
                                logger.log_info(f"Metrics calculation failed, return code: {sim_rc}")
                        except Exception as e:
                            logger.log_info(f"Exception occurred during metrics calculation: {e}")
                    else:
                        logger.log_info(f"Metrics calculation script not found: {EVAL_SCRIPT_PATH}")
                        
                result_success = True
                result_dict = {
                    "success": True,
                    "experiment_dir": str(experiment_dir),
                    "output_file": str(output_file),
                    "log_file": str(log_file),
                    "summary_file": str(summary_path),
                    "result": experiment_result,
                    "stdout": captured_output_str,
                    "stderr": ""
                }
            else:
                logger.log_info(f"Experiment execution failed, return code: {rc}")
                logger.log_info("Error output has been printed to terminal/log in real-time")
                result_success = False
                error_msg_text = "Execution failed, see real-time output for details"
                result_dict = {
                    "success": False,
                    "experiment_dir": str(experiment_dir),
                    "error": error_msg_text,
                    "stdout": captured_output_str,
                    "returncode": rc,
                    "log_file": str(log_file),
                    "summary_file": str(summary_path)
                }

        except Exception as e:
            logger.log_info(f"Exception occurred during experiment execution: {e}")
            result_success = False
            error_msg_text = str(e)
            result_dict = {
                "success": False,
                "experiment_dir": str(experiment_dir),
                "error": error_msg_text,
                "log_file": str(log_file),
                "stdout": "",
                "summary_file": str(summary_path)
            }
        
        finally:
            logger.log_timestamp("experiment_end")
            logger.calculate_and_log_durations()
            
            try:
                self._generate_summary_file(
                    experiment_dir=experiment_dir,
                    timestamp=timestamp,
                    logger=logger,
                    params=params,
                    experiment_result=experiment_result,
                    sim_json_path=sim_path_default
                )
                logger.log_info(f"Summary file saved to: {summary_path}")
            except Exception as e:
                logger.log_info(f"Exception occurred while generating summary file: {e}")

            logger.log_info(f"Experiment completed, results saved in: {experiment_dir}")
            
            self._kill_gpu_processes(logger)

        return result_dict

    def _generate_summary_file(self,
                               experiment_dir: Path,
                               timestamp: str,
                               logger: ExperimentLogger,
                               params: Dict[str, Any],
                               experiment_result: Optional[Dict[str, Any]],
                               sim_json_path: Optional[Path]):
        """Generate concise summary file sum_<timestamp>.txt."""

        def fmt_ts(dt: Optional[datetime]) -> str:
            if not dt:
                return "(Not recorded)"
            return dt.strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]

        def fmt_duration(start_dt: Optional[datetime], end_dt: Optional[datetime]) -> str:
            if not start_dt or not end_dt:
                return "(Not available)"
            duration = end_dt - start_dt
            total_seconds = int(duration.total_seconds())
            milliseconds = int(duration.microseconds / 1000)
            hours = total_seconds // 3600
            minutes = (total_seconds % 3600) // 60
            seconds = total_seconds % 60
            return f"{hours}h {minutes}m {seconds}s {milliseconds}ms"

        lines = []
        lines.append("=" * 64)
        lines.append("Experiment Summary (sum)")
        lines.append("=" * 64)

        ts = logger.timestamps
        lines.append("[Timestamps]")
        lines.append(f"A. Experiment Start Time       : {fmt_ts(ts.get('experiment_start'))}")
        lines.append(f"B. Data Loading Completed      : {fmt_ts(ts.get('data_loaded'))}")
        lines.append(f"C. Evaluation Completed        : {fmt_ts(ts.get('evaluation_completed'))}")
        lines.append(f"D. Experiment End Time         : {fmt_ts(ts.get('experiment_end'))}")

        lines.append("")
        lines.append("[Durations]")
        lines.append(f"Total Time (A->D)              : {fmt_duration(ts.get('experiment_start'), ts.get('experiment_end'))}")
        lines.append(f"Experiment Time (B->C)         : {fmt_duration(ts.get('data_loaded'), ts.get('evaluation_completed'))}")

        lines.append("")
        lines.append("[Hyperparameters]")

        max_key_len = max((len(k) for k in params.keys()), default=0)
        for k in params.keys():
            v = params[k]
            lines.append(f"{k.ljust(max_key_len)} : {v}")

        lines.append("")
        lines.append("[Partial Experiment Results]")
        try:
            def find_import_info(obj: Any):
                if isinstance(obj, dict):
                    if 'importInfo' in obj:
                        return obj['importInfo']
                    for v in obj.values():
                        found = find_import_info(v)
                        if found is not None:
                            return found
                elif isinstance(obj, list):
                    for v in obj:
                        found = find_import_info(v)
                        if found is not None:
                            return found
                return None

            if sim_json_path and sim_json_path.exists():
                with open(sim_json_path, 'r', encoding='utf-8') as f:
                    sim_obj = json.load(f)
                import_info = find_import_info(sim_obj)
                if import_info is not None:
                    lines.append(json.dumps(import_info, ensure_ascii=False, indent=2))
                else:
                    lines.append("(importInfo not found in simplified JSON)")
            else:
                lines.append("(Simplified JSON file does not exist, may not have been generated or failed)")
        except Exception as e:
            lines.append(f"(Failed to read simplified JSON: {e})")

        summary_path = experiment_dir / f"sum_{timestamp}.txt"
        with open(summary_path, 'w', encoding='utf-8') as f:
            f.write("\n".join(lines) + "\n")
    
    def run_batch_experiments(self, experiment_configs: list) -> list:
        """
        Run batch experiments
        
        Args:
            experiment_configs: List of experiment configurations, each is a dictionary
            
        Returns:
            List of experiment results
        """
        results = []
        
        for i, config in enumerate(experiment_configs):
            print(f"\n{'='*60}")
            print(f"Starting experiment {i+1}/{len(experiment_configs)}")
            print(f"{'='*60}")
            
            result = self.run_experiment(**config)
            results.append(result)
            
            if result["success"]:
                print(f"Experiment {i+1} completed successfully")
            else:
                print(f"Experiment {i+1} failed: {result.get('error', 'Unknown error')}")
        
        return results


def main():
    """Main function"""
    parser = argparse.ArgumentParser(description="AgenticMemory Experiment Pipeline")
    
    parser.add_argument("--pipe_out_dir", type=str, 
                       default=load_path_config('pipeline_test.py', 'PIPE_OUT_DIR', default='path/need/be/set/in/hardcoded_paths.yaml'),
                       help="Pipeline output directory")
    parser.add_argument("--script_path", type=str, default=DEFAULT_SCRIPT_PATH,
                       help="Absolute path to test_advanced_1021_test.py")
    parser.add_argument("--log", type=bool, default=True,
                       help="Whether to enable logging")
    parser.add_argument("--simJSON", type=bool, default=True,
                       help="Whether to generate simplified JSON after each successful experiment (default True)")
    
    parser.add_argument("--dataset", type=str, default="data/locomo10.json",
                       help="Dataset path")
    parser.add_argument("--model", type=str, default="qwen2.5-7b",
                       help="Model name")
    parser.add_argument("--ratio", type=float, default=1.0,
                       help="Dataset evaluation ratio (0.0 to 1.0)")
    parser.add_argument("--backend", type=str, default="vllm",
                       help="Backend type (openai, ollama, sglang, vllm)")
    parser.add_argument("--temperature_c5", type=float, default=0.5,
                       help="Model temperature parameter")
    parser.add_argument("--retrieve_k", type=int, default=5,
                       help="Retrieval parameter k")
    parser.add_argument("--vllm_base_url", type=str, default="http://localhost:8000/v1",
                       help="vLLM OpenAI compatible server base URL")
    parser.add_argument("--vllm_api_key", type=str, default="not-needed",
                       help="vLLM API Key")
    parser.add_argument("--cuda_visible_devices", type=str, default=None,
                       help="Specify CUDA_VISIBLE_DEVICES, e.g. '0' or '0,1'. Inherits current environment if not set")
    
    parser.add_argument("--batch_config", type=str, default=None,
                       help="Batch experiment configuration file path (JSON format)")
    
    args = parser.parse_args()
    
    pipeline = thePipeLine(args.pipe_out_dir, script_path=args.script_path,
                            sim_json=args.simJSON)
    
    if args.batch_config:
        # Batch experiment mode
        try:
            with open(args.batch_config, 'r', encoding='utf-8') as f:
                experiment_configs = json.load(f)
            
            print(f"Loaded {len(experiment_configs)} experiment configurations from config file")
            results = pipeline.run_batch_experiments(experiment_configs)
            
            successful = sum(1 for r in results if r["success"])
            print(f"\nBatch experiments completed: {successful}/{len(results)} experiments successful")

        except Exception as e:
            print(f"Batch experiment execution failed: {e}")
            sys.exit(1)
    
    else:
        # Single experiment mode
        experiment_params = {
            "dataset": args.dataset,
            "model": args.model,
            "ratio": args.ratio,
            "backend": args.backend,
            "temperature_c5": args.temperature_c5,
            "retrieve_k": args.retrieve_k,
            "vllm_base_url": args.vllm_base_url,
            "vllm_api_key": args.vllm_api_key,
            "log": args.log,
            "cuda_visible_devices": args.cuda_visible_devices
        }
        
        result = pipeline.run_experiment(**experiment_params)
        
        if result["success"]:
            print("Experiment execution successful!")
            print(f"Results saved in: {result['experiment_dir']}")
        else:
            print("Experiment execution failed!")
            print(f"Error message: {result.get('error', 'Unknown error')}")

if __name__ == "__main__":
    main()
