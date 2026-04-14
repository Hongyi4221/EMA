import os
import yaml
import sys

def load_path_config(script_name, variable_name, default=None):
    """
    Load a path configuration from the hardcoded_paths.yaml file.
    
    Args:
        script_name (str): The name of the script (key in yaml files section).
        variable_name (str): The variable name (key inside the script section).
        default: Default value if not found.
    
    Returns:
        str: The configured path.
    """
    yaml_path = os.path.join(os.path.dirname(__file__), "hardcoded_paths.yaml")
    project_root = os.path.dirname(os.path.abspath(__file__))
    
    try:
        with open(yaml_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
            
        files_config = config.get('files', {})
        script_config = files_config.get(script_name, {})
        
        value = script_config.get(variable_name)
        
        if value is None:
            common_config = config.get('common', {})
            value = common_config.get(variable_name)

        if value is None:
            if default is not None:
                return default
            print(f"Warning: Configuration for {script_name}:{variable_name} not found in {yaml_path}")
            return None
            
        if isinstance(value, str) and not os.path.isabs(value):
            if value.startswith('~'):
                value = os.path.expanduser(value)
            else:
                value = os.path.join(project_root, value)
        
        return value
        
    except FileNotFoundError:
        print(f"Error: {yaml_path} not found.")
        return default
    except Exception as e:
        print(f"Error loading config: {e}")
        return default
