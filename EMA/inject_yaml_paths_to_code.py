import os
import yaml
import re

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
YAML_PATH = os.path.join(BASE_DIR, "hardcoded_paths.yaml")

def load_yaml_config():
    """Load the YAML configuration file."""
    if not os.path.exists(YAML_PATH):
        print(f"Error: {YAML_PATH} not found.")
        return None
    with open(YAML_PATH, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

def update_file(file_path, script_name, variables):
    """
    Update the python file with values from variables.
    It replaces load_path_config calls with updated default values.
    It also attempts to convert hardcoded assignments if load_path_config is not found.
    """
    if not os.path.exists(file_path):
        print(f"Warning: File {file_path} does not exist. Skipping.")
        return

    print(f"Processing {os.path.basename(file_path)}...")
    
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()

    original_content = content
    
    for var_name, new_value in variables.items():
        if new_value is None:
            continue
            
        if isinstance(new_value, list):
             safe_value = str(new_value)
             new_call = f"load_path_config('{script_name}', '{var_name}', default={safe_value})"
        else:
             safe_value = new_value.replace("'", "\\'")
             new_call = f"load_path_config('{script_name}', '{var_name}', default='{safe_value}')"
        
        
        pattern_call = r'load_path_config\(\s*[\'"]{}[\'"]\s*,\s*[\'"]{}[\'"][^)]*\)'.format(
            re.escape(script_name), re.escape(var_name)
        )
        
        match_call = re.search(pattern_call, content)
        
        if match_call:
            content = re.sub(pattern_call, new_call, content)
            print(f"  Updated usage of {var_name}")
            continue

        pattern_assign = r'^(\s*){}\s*=\s*([\'"]).*?\2'.format(re.escape(var_name))
        
        match_assign = re.search(pattern_assign, content, re.MULTILINE)
        
        if match_assign:
            def repl_assign(m):
                return f"{m.group(1)}{var_name} = {new_call}"
            content = re.sub(pattern_assign, repl_assign, content, flags=re.MULTILINE)
            print(f"  Converted assignment for {var_name}")
        else:
            print(f"  Warning: Usage of {var_name} not found")

    if content != original_content:
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(content)
        print(f"  Saved changes to {os.path.basename(file_path)}")
    else:
        print(f"  No changes needed for {os.path.basename(file_path)}")

def main():
    print("Starting path injection...")
    config = load_yaml_config()
    if not config:
        return

    files_config = config.get('files', {})
    
    for script_name, variables in files_config.items():
        script_path = os.path.join(BASE_DIR, script_name)
        update_file(script_path, script_name, variables)
        
    print("Done.")

if __name__ == "__main__":
    main()
