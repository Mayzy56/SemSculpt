import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer


STRUCTURED_COT_FIELDS = [
    "atlas_anchor",
    "reasoning_chain",
    "anatomical_location",
    "anatomical_system",
    "primary_functions",
    "functional_networks",
    "cognitive_behavioral_keywords",
    "likely_related_systems",
    "fmri_dynamic_relevance",
    "edge_interpretation",
    "semantic_prior_summary",
]


def flatten_text_value(value):
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (int, float, bool)):
        return str(value)
    if isinstance(value, list):
        return "; ".join(
            text for text in (flatten_text_value(item) for item in value) if text
        )
    if isinstance(value, dict):
        return "; ".join(
            "{}: {}".format(key, text)
            for key, item in value.items()
            for text in [flatten_text_value(item)]
            if text
        )
    return str(value).strip()


def serialize_cot_json(cot_json):
    if not isinstance(cot_json, dict):
        raise ValueError("text_field='cot_json' requires a structured cot_json object.")

    parts = []
    for field in STRUCTURED_COT_FIELDS:
        text = flatten_text_value(cot_json.get(field))
        if text:
            parts.append("{}: {}".format(field.replace("_", " "), text))

    if not parts:
        raise ValueError("cot_json did not contain any usable semantic fields.")
    return "\n".join(parts)


def load_cot_items(path):
    path = Path(path)
    if path.suffix == ".jsonl":
        items = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    items.append(json.loads(line))
        return items

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict):
        data = data.get("items", data.get("data", data))
    if not isinstance(data, list):
        raise ValueError("COT text file must contain a list, jsonl records, or a dict with items/data.")
    return data


def get_text_for_embedding(item, text_field):
    if text_field == "cot_json":
        return serialize_cot_json(item.get("cot_json"))

    if text_field not in item:
        raise KeyError("Missing text field '{}' in item for ROI {}".format(text_field, item.get("roi_name")))
    text = item[text_field]
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Empty text field '{}' for ROI {}".format(text_field, item.get("roi_name")))
    return text.strip()


def masked_mean_pool(last_hidden_state, attention_mask):
    mask = attention_mask.unsqueeze(-1).to(last_hidden_state.dtype)
    summed = (last_hidden_state * mask).sum(dim=1)
    denom = mask.sum(dim=1).clamp_min(1.0)
    return summed / denom


def encode_texts(texts, tokenizer, model, pooling, batch_size, max_length, device):
    embeddings = []
    for start in range(0, len(texts), batch_size):
        batch_texts = texts[start:start + batch_size]
        inputs = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt"
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)

        if pooling == "cls":
            batch_embeddings = outputs.last_hidden_state[:, 0, :]
        else:
            batch_embeddings = masked_mean_pool(outputs.last_hidden_state, inputs["attention_mask"])

        embeddings.append(batch_embeddings.cpu())
        print("Encoded {}/{}".format(min(start + batch_size, len(texts)), len(texts)))

    return torch.cat(embeddings, dim=0)


def encode_cot_with_bert(args):
    items = load_cot_items(args.cot_text_path)
    roi_names = []
    texts = []
    for item in items:
        if "roi_name" not in item:
            raise KeyError("Each COT item must contain roi_name.")
        roi_names.append(item["roi_name"])
        texts.append(get_text_for_embedding(item, args.text_field))

    tokenizer = AutoTokenizer.from_pretrained(
        args.bert_model_name,
        local_files_only=not args.allow_download
    )
    model = AutoModel.from_pretrained(
        args.bert_model_name,
        local_files_only=not args.allow_download
    )
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model = model.to(device)
    model.eval()

    embeddings = encode_texts(
        texts=texts,
        tokenizer=tokenizer,
        model=model,
        pooling=args.pooling,
        batch_size=args.batch_size,
        max_length=args.max_length,
        device=device
    )

    if torch.isnan(embeddings).any():
        raise ValueError("Encoded COT embeddings contain NaN.")

    output_embedding_path = Path(args.output_embedding_path)
    output_roi_names_path = Path(args.output_roi_names_path)
    output_embedding_path.parent.mkdir(parents=True, exist_ok=True)
    output_roi_names_path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(embeddings, output_embedding_path)
    with open(output_roi_names_path, "w", encoding="utf-8") as f:
        json.dump(roi_names, f, ensure_ascii=False, indent=2)

    print("Saved COT embeddings to {}".format(output_embedding_path))
    print("Saved ROI names to {}".format(output_roi_names_path))
    print("Embedding shape: {}".format(tuple(embeddings.shape)))


def main():
    parser = argparse.ArgumentParser(description="Encode offline ROI COT texts with BERT/BioBERT/PubMedBERT.")
    parser.add_argument("--cot_text_path", required=True,
                        help="Input COT json/jsonl path.")
    parser.add_argument("--bert_model_name", required=True,
                        help="Local model directory or Hugging Face model name.")
    parser.add_argument("--output_embedding_path", required=True,
                        help="Output .pt path for tensor with shape (N, D_text).")
    parser.add_argument("--output_roi_names_path", required=True,
                        help="Output json path for ROI names in embedding order.")
    parser.add_argument("--pooling", choices=["mean", "cls"], default="mean")
    parser.add_argument("--text_field", default="cot_json",
                        help="Which field in the COT json should be embedded. Use cot_json for structured COT.")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--cpu", action="store_true",
                        help="Force CPU encoding.")
    parser.add_argument("--allow_download", action="store_true",
                        help="Allow Hugging Face to download missing model files.")
    args = parser.parse_args()
    encode_cot_with_bert(args)


if __name__ == "__main__":
    main()
