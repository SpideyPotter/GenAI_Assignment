import json
import re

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
            
    # If the document is entirely navigation menus, return empty string or keep the last segment
    if start_idx > end_idx:
        return ""
        
    cleaned_text = ' | '.join(segments[start_idx:end_idx+1])
    
    # Also strip some common specific footers explicitly if they got glued without a pipe
    cleaned_text = re.sub(r'(?i)\s*©?\s*TNAU.*?All\s+Rights\s+Reserved\.?\s*$', '', cleaned_text)
    
    # Clean multiple spaces/newlines
    cleaned_text = re.sub(r'\s+', ' ', cleaned_text).strip()
    return cleaned_text

with open("tnau/sample.jsonl", "r") as f:
    for i, line in enumerate(f):
        doc = json.loads(line)
        text = doc['text']
        cleaned = clean_text(text)
        
        if len(text) > 2000:
            print(f"--- Doc {i} (Orig: {len(text)}, Clean: {len(cleaned)}) ---")
            print("ORIG HEAD:", repr(text[:200]))
            print("CLEAN HEAD:", repr(cleaned[:200]))
            print("ORIG TAIL:", repr(text[-200:]))
            print("CLEAN TAIL:", repr(cleaned[-200:]))
            print("="*50)
