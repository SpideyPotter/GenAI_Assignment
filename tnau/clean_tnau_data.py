import json
import re
import os
import sys

def clean_text(text):
    # Split the text by ' | ' into a list of segments
    segments = text.split(' | ')
    
    # 1. Remove header segments that are short
    start_idx = 0
    while start_idx < len(segments):
        seg = segments[start_idx].strip()
        # If segment is short and doesn't look like a real paragraph (e.g., < 100 chars, no sentence ending)
        if len(seg) < 80 and not re.search(r'[.!?]$', seg):
            start_idx += 1
        else:
            break
            
    # 2. Remove footer segments that are short
    end_idx = len(segments) - 1
    while end_idx >= start_idx:
        seg = segments[end_idx].strip()
        # Common TNAU copyright segment or short segment
        if 'All Rights Reserved' in seg or 'TNAU' in seg and '20' in seg and 'Reserved' in seg:
            end_idx -= 1
        elif len(seg) < 80 and not re.search(r'[.!?]$', seg):
            end_idx -= 1
        else:
            break
            
    if start_idx > end_idx:
        return ""
        
    cleaned_text = ' | '.join(segments[start_idx:end_idx+1])
    
    # Also strip some common specific footers/headers explicitly if they got glued without a pipe
    cleaned_text = re.sub(r'(?i)\s*©?\s*TNAU.*?All\s+Rights\s+Reserved\.?\s*$', '', cleaned_text)
    cleaned_text = re.sub(r'Home\s*\|\s*About Us\s*\|\s*Success Stories.{0,300}?$', '', cleaned_text)
    cleaned_text = re.sub(r'^.{0,300}?Contact\s*TNAU Agritech Portal(\s*::\s*)?', '', cleaned_text)
    
    # Clean multiple spaces/newlines
    cleaned_text = re.sub(r'\s+', ' ', cleaned_text).strip()
    return cleaned_text

def process_file(input_file, output_file):
    print(f"Starting processing of {input_file} -> {output_file}")
    total_lines = 0
    
    with open(input_file, 'r', encoding='utf-8') as infile, open(output_file, 'w', encoding='utf-8') as outfile:
        for line in infile:
            total_lines += 1
            if total_lines % 10000 == 0:
                print(f"Processed {total_lines} lines...")
                
            try:
                doc = json.loads(line)
                
                # Clean text
                cleaned_text = clean_text(doc.get('text', ''))
                
                # Append images according to the user's requirement (Local Markdown links)
                images = doc.get('metadata', {}).get('images', [])
                if images:
                    img_links = "\n\nRelated Images for RAG:\n"
                    for img_path in images:
                        # Sometimes image paths have leading slashes, we make sure they are valid relative markdown links
                        img_path = img_path.lstrip('/')
                        # Extract a simple name from the path to act as alt text
                        alt_text = os.path.basename(img_path).split('.')[0]
                        img_links += f"![{alt_text}]({img_path})\n"
                    
                    cleaned_text += img_links
                
                doc['text'] = cleaned_text
                
                # Write back as jsonl
                outfile.write(json.dumps(doc) + '\n')
                
            except Exception as e:
                print(f"Error processing line {total_lines}: {e}")
                
    print(f"Finished processing. Total lines processed: {total_lines}")

if __name__ == "__main__":
    input_path = "/home/ravindrareddy.kota.23cse/projects/preprocess/tnau/documents.jsonl"
    output_path = "/home/ravindrareddy.kota.23cse/projects/preprocess/tnau/cleaned_documents.jsonl"
    
    if os.path.exists(input_path):
        process_file(input_path, output_path)
    else:
        print(f"Input file not found: {input_path}")
