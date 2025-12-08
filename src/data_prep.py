import os
import yaml

def extract_english_poems(source_dir, output_file):
    text = ""
    print(f"Scanning {source_dir}...")
    
    for root, dirs, files in os.walk(source_dir):
        for file in files:
            if file.endswith('.yaml'):
                filepath = os.path.join(root, file)
                try:
                    with open(filepath, 'r', encoding='utf-8') as f:
                        data = yaml.safe_load(f)
                        if 'sher' in data:
                            for sher in data['sher']:
                                if 'sherContent' in sher:
                                    for content in sher['sherContent']:
                                        if content.get('lang') == 'en':
                                            line = content['text']
                                            # Clean artifacts immediately
                                            if '# translation missing' not in line:
                                                # Fix pipes if they exist
                                                line = line.replace(' | ', '\n')
                                                text += line + '\n'
                except Exception as e:
                    print(f"Error processing {filepath}: {e}")
    
    # Save to file
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(text)
    print(f"Extraction complete. Saved to {output_file}")

if __name__ == "__main__":
    # Ensure data directory exists
    if not os.path.exists('data'):
        os.makedirs('data')
        
    # Assuming your poems folder is in data/poems
    extract_english_poems('data/poems', 'data/allama_iqbal.txt')