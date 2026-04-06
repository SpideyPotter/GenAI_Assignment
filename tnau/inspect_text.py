import json

with open("tnau/sample.jsonl", "r") as f:
    for i, line in enumerate(f):
        doc = json.loads(line)
        if len(doc['text']) > 5000:
            print(f"--- Doc {i} (Length: {len(doc['text'])}) ---\nurl: {doc['url']}\ntext_head: {doc['text'][:800]}...\ntext_tail: {doc['text'][-500:]}")
            break
