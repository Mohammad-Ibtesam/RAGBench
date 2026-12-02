import json

# Read the JSON file
with open("data/raw/hotpot_dev_distractor_v1.json", "r", encoding="utf-8") as file:
    data = json.load(file)

for i, item in enumerate(data):
    context = {
        title: sentences
        for title, sentences in item["context"]
    }

    for title, sentence_idx in item["supporting_facts"]:
        if title not in context:
            print(f"Missing article at object {i}: {title}")
        elif sentence_idx >= len(context[title]):
            print(
                f"Invalid index at object {i}: "
                f"Article='{title}', "
                f"Index={sentence_idx}, "
                f"Sentence count={len(context[title])}"
            )
