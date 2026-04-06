import json
import re

header_regex = re.compile(r'^(\s*[^|]{1,40}\s*\|\s*){2,}')
footer_regex = re.compile(r'(\s*\|\s*[^|]{1,40}\s*){2,}(\|\s*.*All Rights Reserved\.?)?$')
footer_regex_2 = re.compile(r'(\s*\|\s*Home.*|©.*TNAU.*All Rights Reserved\.?.*|.*TNAU.*All Rights Reserved\.?.*)$', re.IGNORECASE)

with open("tnau/sample.jsonl", "r") as f:
    for i, line in enumerate(f):
        doc = json.loads(line)
        text = doc['text']
        
        # Strip header
        cleaned = header_regex.sub('', text)
        
        # Strip footer
        cleaned = footer_regex.sub('', cleaned)
        cleaned = footer_regex_2.sub('', cleaned)
        
        # Also clean multiple spaces
        cleaned = re.sub(r'\s+', ' ', cleaned).strip()
        
        if len(text) > 5000:
            print(f"--- Doc {i} (Length: {len(text)}) ---")
            print("ORIG HEAD:", repr(text[:200]))
            print("CLEAN HEAD:", repr(cleaned[:200]))
            print("ORIG TAIL:", repr(text[-200:]))
            print("CLEAN TAIL:", repr(cleaned[-200:]))
            print("="*50)
