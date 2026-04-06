import json

with open("tnau/sample.jsonl", "r") as f:
    for i in range(3):
        line = f.readline()
        doc = json.loads(line)
        print(f"--- Doc {i} ---\nurl: {doc['url']}\ntext: {repr(doc['text'][:500])}...\nnum_newlines: {doc['text'].count('\\n')}\nnum_pipes: {doc['text'].count('|')}")
