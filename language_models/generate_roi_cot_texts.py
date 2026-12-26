import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


COT_PROMPT_TEMPLATE = """You are a neuroscience expert.

Given a brain ROI name and its original anatomical-functional description, generate a structured semantic rationale for this ROI.

The output will be used for fMRI model interpretability, ROI-level semantic embedding, and dynamic ROI-ROI edge interpretation. Avoid generic statements.

Important rules:
1. Do not mention any disease labels, diagnostic categories, patient groups, or classification targets.
2. Do not mention AD, ASD, MCI, HC, NC, depression, schizophrenia, or disease-specific abnormalities.
3. Do not use vague sentences such as:
   - "This region may contribute to functions reflected in its description."
   - "This ROI may participate in broader functional systems."
   - "Its BOLD activity may provide information about local processing."
   - "dynamic fluctuations in local processing and network-level coordination."
4. Be specific. Use concrete anatomical systems, functional networks, cognitive functions, and fMRI dynamic interpretations.
5. If exact knowledge is uncertain, make a conservative statement based on the ROI name and original description.
6. Return valid JSON only.
7. The generated JSON should help explain:
   - why a ROI is important for classification,
   - why a dynamic edge involving this ROI may be meaningful,
   - which functional system or brain network the ROI belongs to.
8. Do not use markdown code fences. Do not continue with another ROI after the JSON object.
9. Use canonical neuroanatomy and canonical functional networks. Do not assign an unrelated network just to fill the field. For example, precentral/postcentral ROIs should usually be sensorimotor or motor-network regions rather than default-mode regions.
10. Do not invent anatomical subparts that are not supported by the ROI name, original ROI description, or Atlas anchor.
11. Include an explicit reasoning_chain with exactly five ROI-specific steps:
    - Step 1: Anatomical localization.
    - Step 2: Functional interpretation.
    - Step 3: Network-level association.
    - Step 4: Relevance to fMRI dynamics.
    - Step 5: Edge-level interpretation.
12. Keep anatomical_system as anatomical categories only, such as frontal cortex, prefrontal cortex, primary motor cortex, somatosensory cortex, limbic system, basal ganglia, thalamus, cerebellum, or visual cortex.
13. Keep functional_networks as functional networks only, such as sensorimotor network, executive control network, default mode network, salience network, visual network, auditory network, limbic-affective network, memory network, or reward network.
14. Keep the generated content consistent with the AAL ROI label and the original ROI description. The ROI label should guide the anatomical_location, anatomical_system, reasoning_chain, and network interpretation. If a field is uncertain, make a conservative statement instead of inventing unsupported anatomy.
15. Quality-control rules will be applied after generation. If the output is inconsistent with the ROI label, use the warning feedback to revise the JSON; do not rely on deterministic rule text as content.
16. Atlas anchor rule:
    - The Atlas anchor is extracted from the ROI name and original description.
    - The anatomical_location field must begin from or directly preserve the Atlas anchor.
    - Step 1 in reasoning_chain must directly preserve the Atlas anchor.
    - Do not replace the Atlas anchor with another gyrus, sulcus, lobe, or cortical area.
    - If the original description says "gyrus", do not rewrite it as "sulcus".
    - If the ROI label or Atlas anchor says "superior", do not rewrite it as "middle" or "inferior".
    - If the ROI label or Atlas anchor says "precentral", do not rewrite it as "postcentral".
    - If the ROI label or Atlas anchor says "orbital", preserve the orbital/orbitofrontal meaning.

ROI name:
{roi_name}

Original ROI description:
{roi_description}

Atlas anchor:
{atlas_anchor}

Return the following valid JSON object only:

{{
  "roi_name": "{roi_name}",
  "original_description": "{roi_description}",
  "atlas_anchor": "{atlas_anchor}",
  "reasoning_chain": [
    "Step 1: Anatomical localization. Preserve the Atlas anchor: {atlas_anchor}. Then add conservative anatomical context.",
    "Step 2: Functional interpretation. ROI-specific functional interpretation.",
    "Step 3: Network-level association. ROI-specific network association.",
    "Step 4: Relevance to fMRI dynamics. ROI-specific interpretation of temporal BOLD fluctuations.",
    "Step 5: Edge-level interpretation. ROI-specific interpretation of dynamic ROI-ROI edges."
  ],
  "anatomical_location": "Specific anatomical location of this ROI.",
  "anatomical_system": ["specific anatomical system 1", "specific anatomical system 2"],
  "primary_functions": ["function 1", "function 2", "function 3"],
  "functional_networks": ["network 1", "network 2"],
  "cognitive_behavioral_keywords": ["keyword 1", "keyword 2", "keyword 3", "keyword 4"],
  "likely_related_systems": ["related system or ROI group 1", "related system or ROI group 2"],
  "fmri_dynamic_relevance": "A specific explanation of what temporal BOLD fluctuations in this ROI may reflect.",
  "edge_interpretation": "How dynamic connections between this ROI and other ROIs can be interpreted at the functional-network level.",
  "semantic_prior_summary": "One concise paragraph summarizing this ROI as a semantic prior."
}}
"""

REQUIRED_JSON_FIELDS = [
    "roi_name",
    "original_description",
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

FORBIDDEN_LABELS = [
    "AD",
    "ASD",
    "MCI",
    "HC",
    "NC",
    "depression",
    "schizophrenia",
]

GENERIC_PHRASES = [
    "functions reflected in its description",
    "broader functional systems",
    "local processing",
    "network-level coordination",
    "may provide information about dynamic fluctuations",
    "neural, cognitive, or behavioral functions reflected",
]

FUNCTIONAL_NETWORK_TERMS = [
    "default mode",
    "executive control",
    "frontoparietal",
    "salience",
    "sensorimotor network",
    "motor network",
    "visual network",
    "auditory network",
    "limbic-affective network",
    "memory network",
    "reward network",
]

ANATOMICAL_SYSTEM_TERMS = [
    "frontal cortex",
    "superior frontal cortex",
    "prefrontal cortex",
    "primary motor cortex",
    "somatosensory cortex",
    "parietal cortex",
    "orbitofrontal cortex",
    "ventromedial prefrontal cortex",
    "limbic system",
    "basal ganglia",
    "thalamus",
    "cerebellum",
    "visual cortex",
    "occipital cortex",
]

AAL_ABBREVIATIONS = {
    "sup": "superior",
    "inf": "inferior",
    "mid": "middle",
    "med": "medial",
    "orb": "orbital",
    "oper": "opercular",
    "tri": "triangular",
    "temp": "temporal",
    "front": "frontal",
    "occip": "occipital",
    "pariet": "parietal",
    "cingul": "cingulate",
    "para": "parahippocampal",
}

ROI_SIDE_MARKERS = {"l", "r", "left", "right"}

ANCHOR_STOPWORDS = {
    "the",
    "left",
    "right",
    "bilateral",
    "brain",
    "roi",
    "area",
    "region",
}

EQUIVALENT_TERMS = {
    "cerebelum": ["cerebellum", "cerebellar", "cerebellar cortex", "cerebellar system"],
    "cerebellum": ["cerebelum", "cerebellar", "cerebellar cortex", "cerebellar system"],
    "cerebellar": ["cerebelum", "cerebellum", "cerebellar cortex", "cerebellar system"],
    "crus1": ["crus i", "crus 1", "crus-i", "crus"],
    "crus2": ["crus ii", "crus 2", "crus-ii", "crus"],
    "vermis": ["cerebellar vermis", "vermis"],
}

CONTRADICTORY_LABEL_TERMS = [
    ("precentral", "postcentral"),
    ("postcentral", "precentral"),
    ("superior", "inferior"),
    ("superior", "middle"),
    ("inferior", "superior"),
    ("inferior", "middle"),
    ("middle", "inferior"),
    ("middle", "superior"),
    ("frontal", "occipital"),
    ("frontal", "temporal"),
    ("frontal", "parietal"),
    ("occipital", "frontal"),
    ("temporal", "frontal"),
    ("parietal", "frontal"),
    ("orbital", "precentral"),
    ("orbital", "postcentral"),
]

ANATOMY_ANCHOR_TERMS = [
    "gyrus",
    "cortex",
    "lobe",
    "nucleus",
    "sulcus",
    "thalamus",
    "cerebellum",
    "amygdala",
    "hippocampus",
    "putamen",
    "caudate",
    "pallidum",
]


def read_roi_descriptions(path):
    roi_items = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            if ":" not in line:
                raise ValueError("Line {} does not match 'ROI_NAME: ROI_DESCRIPTION'".format(line_no))
            roi_name, roi_description = line.split(":", 1)
            roi_name = roi_name.strip()
            roi_description = roi_description.strip()
            roi_items.append({
                "roi_name": roi_name,
                "original_description": roi_description,
                "atlas_anchor": extract_atlas_anchor(roi_name, roi_description)
            })
    return roi_items


def extract_atlas_anchor(roi_name, roi_description):
    text = roi_description.strip()
    if "," in text:
        text = text.split(",", 1)[0]
    text = text.strip().rstrip(".")
    if text:
        return text
    return roi_name.replace("_", " ")


def build_cot_prompt(roi_name, roi_description):
    atlas_anchor = extract_atlas_anchor(roi_name, roi_description)
    return COT_PROMPT_TEMPLATE.format(
        roi_name=roi_name,
        roi_description=roi_description,
        atlas_anchor=atlas_anchor
    )


def generate_with_template(roi_name, roi_description):
    atlas_anchor = extract_atlas_anchor(roi_name, roi_description)
    template_json = {
        "roi_name": roi_name,
        "original_description": roi_description,
        "atlas_anchor": atlas_anchor,
        "reasoning_chain": [
            "Step 1: Anatomical localization. {} corresponds to {} and should be localized according to this atlas anchor.".format(roi_name, atlas_anchor),
            "Step 2: Functional interpretation. Its main functions are inferred from the ROI description and canonical neuroanatomy.",
            "Step 3: Network-level association. Its network role is inferred conservatively from its anatomical system.",
            "Step 4: Relevance to fMRI dynamics. Temporal BOLD fluctuations in {} should be interpreted in relation to its described functional role.".format(roi_name),
            "Step 5: Edge-level interpretation. Dynamic ROI-ROI edges involving {} should be interpreted through its plausible interacting systems.".format(roi_name),
        ],
        "anatomical_location": roi_description,
        "anatomical_system": ["anatomical system inferred from ROI name"],
        "primary_functions": ["function inferred from ROI description"],
        "functional_networks": ["functional network inferred from ROI name"],
        "cognitive_behavioral_keywords": ["anatomy", "function", "BOLD dynamics"],
        "likely_related_systems": ["related cortical or subcortical ROI groups"],
        "fmri_dynamic_relevance": "Temporal BOLD changes in this ROI should be interpreted according to the concrete anatomical-functional description of {}.".format(roi_name),
        "edge_interpretation": "Dynamic edges involving {} should be interpreted in relation to its named anatomical system and plausible interacting ROI groups.".format(roi_name),
        "semantic_prior_summary": "{} carries a semantic prior grounded in: {}".format(roi_name, roi_description),
    }
    return json.dumps(template_json, ensure_ascii=False, indent=2)


def load_hf_causal_lm(model_path, local_files_only=True):
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        local_files_only=local_files_only,
        trust_remote_code=True
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=local_files_only,
        trust_remote_code=True,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None
    )
    model.eval()
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer, model


def generate_with_hf_causal_lm(prompt, tokenizer, model, max_new_tokens=512, temperature=0.2, top_p=0.9):
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template is not None:
        messages = [{"role": "user", "content": prompt}]
        inputs = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True
        )
    else:
        inputs = tokenizer(prompt, return_tensors="pt")
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            temperature=temperature,
            top_p=top_p,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id
        )

    generated_ids = output_ids[0, inputs["input_ids"].size(1):]
    return tokenizer.decode(generated_ids, skip_special_tokens=True).strip()


def extract_first_json_block(text):
    start = text.find("{")
    if start == -1:
        return None

    depth = 0
    in_string = False
    escaped = False
    for idx in range(start, len(text)):
        char = text[idx]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue

        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start:idx + 1]
    return None


def parse_generated_json(text):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        block = extract_first_json_block(text)
        if block is None:
            raise
        return json.loads(block)


def text_contains_forbidden_label(text, label):
    lower_text = text.lower()
    if label.isupper():
        tokens = lower_text.replace("-", " ").replace("_", " ").replace("/", " ").split()
        return label.lower() in tokens
    return label.lower() in lower_text


def as_lower_text(value):
    if isinstance(value, list):
        return " ".join(str(v) for v in value).lower()
    return str(value).lower()


def contains_any(text, terms):
    lower_text = text.lower()
    return any(term.lower() in lower_text for term in terms)


def contains_all(text, terms):
    lower_text = text.lower()
    return all(term.lower() in lower_text for term in terms)


def check_reasoning_chain(cot_json, roi_name, roi_description):
    warnings = []
    chain = cot_json.get("reasoning_chain")
    if not isinstance(chain, list):
        return ["reasoning_chain must be a list"]
    if len(chain) != 5:
        warnings.append("reasoning_chain must contain exactly 5 steps")

    combined_chain = " ".join(str(step) for step in chain)
    for idx in range(1, 6):
        if idx > len(chain) or "Step {}".format(idx) not in str(chain[idx - 1]):
            warnings.append("reasoning_chain step {} must contain 'Step {}'".format(idx, idx))

    for phrase in GENERIC_PHRASES:
        if phrase.lower() in combined_chain.lower():
            warnings.append("reasoning_chain contains generic phrase: {}".format(phrase))

    roi_tokens = [
        token.lower()
        for token in roi_name.replace("_", " ").split()
        if len(token) >= 4
    ]
    desc_tokens = [
        token.strip(".,;:()").lower()
        for token in roi_description.replace("-", " ").split()
        if len(token.strip(".,;:()")) >= 6
    ]
    specific_terms = set(roi_tokens + desc_tokens[:8])
    if specific_terms and not any(term in combined_chain.lower() for term in specific_terms):
        warnings.append("reasoning_chain does not include concrete ROI function/anatomy terms")

    return warnings


def check_system_network_separation(cot_json):
    warnings = []
    anatomical_system = as_lower_text(cot_json.get("anatomical_system", []))
    functional_networks = as_lower_text(cot_json.get("functional_networks", []))

    for term in [
        "default mode",
        "cognitive control network",
        "executive control",
        "executive function network",
        "salience network",
        "frontoparietal",
        "sensorimotor network",
        "visual network",
        "auditory network",
    ]:
        if term in anatomical_system:
            warnings.append("anatomical_system contains functional network term: {}".format(term))

    if functional_networks:
        if not contains_any(functional_networks, ["network", "circuit", "system", "pathway", "loop"]):
            warnings.append("functional_networks should use functional network/circuit/system terms")

    return warnings


def get_aal_label_terms(roi_name):
    terms = []
    for token in roi_name.replace("-", "_").split("_"):
        token = token.strip().lower()
        if not token or token in ROI_SIDE_MARKERS:
            continue
        expanded = AAL_ABBREVIATIONS.get(token, token)
        if len(expanded) >= 4:
            terms.append(expanded)
    return list(dict.fromkeys(terms))


def normalize_anchor_text(text):
    return (
        str(text)
        .lower()
        .replace("-", " ")
        .replace("_", " ")
        .replace(",", " ")
        .replace(".", " ")
        .replace("(", " ")
        .replace(")", " ")
    )


def term_present(text, term):
    lower_text = normalize_anchor_text(text)
    term = normalize_anchor_text(term).strip()
    if term and term in lower_text:
        return True
    for equivalent in EQUIVALENT_TERMS.get(term, []):
        if normalize_anchor_text(equivalent).strip() in lower_text:
            return True
    return False


def get_anchor_core_terms(atlas_anchor):
    terms = []
    for token in normalize_anchor_text(atlas_anchor).split():
        token = AAL_ABBREVIATIONS.get(token, token)
        if token in ANCHOR_STOPWORDS:
            continue
        if len(token) >= 4 or token in ANATOMY_ANCHOR_TERMS:
            terms.append(token)
    return list(dict.fromkeys(terms))


def missing_terms(text, terms):
    return [term for term in terms if not term_present(text, term)]


def check_atlas_anchor_consistency(cot_json, expected_atlas_anchor=None):
    warnings = []
    atlas_anchor = str(cot_json.get("atlas_anchor", "")).strip()
    if not atlas_anchor:
        return ["atlas_anchor is missing or empty"]

    if expected_atlas_anchor is not None:
        expected = str(expected_atlas_anchor).strip()
        if normalize_anchor_text(atlas_anchor) != normalize_anchor_text(expected):
            warnings.append(
                "atlas_anchor must exactly preserve expected anchor '{}', got '{}'".format(
                    expected,
                    atlas_anchor
                )
            )
            atlas_anchor = expected

    core_terms = get_anchor_core_terms(atlas_anchor)
    if not core_terms:
        return ["atlas_anchor does not contain usable core anatomy terms"]

    anatomical_location = cot_json.get("anatomical_location", "")
    chain = cot_json.get("reasoning_chain", [])
    step1 = str(chain[0]) if isinstance(chain, list) and chain else ""

    missing_location = missing_terms(anatomical_location, core_terms)
    if missing_location:
        warnings.append(
            "anatomical_location must preserve atlas_anchor '{}' core terms; missing: {}".format(
                atlas_anchor,
                ", ".join(missing_location)
            )
        )

    missing_step1 = missing_terms(step1, core_terms)
    if missing_step1:
        warnings.append(
            "reasoning_chain Step 1 must preserve atlas_anchor '{}' core terms; missing: {}".format(
                atlas_anchor,
                ", ".join(missing_step1)
            )
        )

    anchor_lower = normalize_anchor_text(atlas_anchor)
    location_lower = normalize_anchor_text(anatomical_location)
    step1_lower = normalize_anchor_text(step1)
    for expected, contradictory in CONTRADICTORY_LABEL_TERMS:
        if expected in anchor_lower and contradictory in location_lower:
            warnings.append(
                "anatomical_location changed atlas_anchor '{}' by mentioning contradictory term '{}'".format(
                    atlas_anchor,
                    contradictory
                )
            )
        if expected in anchor_lower and contradictory in step1_lower:
            warnings.append(
                "reasoning_chain Step 1 changed atlas_anchor '{}' by mentioning contradictory term '{}'".format(
                    atlas_anchor,
                    contradictory
                )
            )

    if "gyrus" in anchor_lower and "sulcus" in location_lower and "sulcus" not in anchor_lower:
        warnings.append("anatomical_location may replace atlas_anchor gyrus with sulcus")
    if "gyrus" in anchor_lower and "sulcus" in step1_lower and "sulcus" not in anchor_lower:
        warnings.append("reasoning_chain Step 1 may replace atlas_anchor gyrus with sulcus")

    if "orbital" in anchor_lower and not contains_any(location_lower + " " + step1_lower, ["orbital", "orbitofrontal"]):
        warnings.append("orbital atlas_anchor lost orbital/orbitofrontal meaning in anatomical localization")

    return warnings


def check_aal_label_consistency(cot_json, roi_name, roi_description):
    warnings = []
    label_terms = get_aal_label_terms(roi_name)
    location = as_lower_text(cot_json.get("anatomical_location", ""))
    anatomical_system = as_lower_text(cot_json.get("anatomical_system", []))
    functional_networks = as_lower_text(cot_json.get("functional_networks", []))
    all_text = json.dumps(cot_json, ensure_ascii=False).lower()
    label_text = " ".join(label_terms)
    desc_lower = roi_description.lower()

    if label_terms:
        location_hits = [term for term in label_terms if term_present(location, term)]
        all_text_hits = [term for term in label_terms if term_present(all_text, term)]
        if not location_hits:
            warnings.append("anatomical_location does not reflect AAL label terms: {}".format(", ".join(label_terms)))
        if not all_text_hits:
            warnings.append("generated rationale does not reflect AAL label terms: {}".format(", ".join(label_terms)))

    for expected, contradictory in CONTRADICTORY_LABEL_TERMS:
        if expected in label_text and contradictory in location:
            warnings.append("anatomical_location may contradict AAL label: label has '{}', location mentions '{}'".format(expected, contradictory))

    for anchor in ANATOMY_ANCHOR_TERMS:
        if anchor in desc_lower and anchor not in location:
            warnings.append("anatomical_location misses anatomical anchor from original description: {}".format(anchor))

    for directional_term in ["superior", "middle", "inferior", "medial", "orbital"]:
        if directional_term in label_text and directional_term not in location:
            warnings.append("anatomical_location misses directional/anatomical modifier from AAL label: {}".format(directional_term))

    if "gyrus" in desc_lower and "sulcus" in location and "sulcus" not in desc_lower:
        warnings.append("anatomical_location may confuse gyrus with sulcus")

    networks = cot_json.get("functional_networks", [])
    if "orbital" in label_text and isinstance(networks, list) and networks:
        first_network = str(networks[0]).lower()
        if "default mode" in first_network:
            warnings.append("orbital frontal ROI should not use default mode network as the main functional network")

    if "network" in anatomical_system:
        warnings.append("anatomical_system should not contain network-level labels")

    if anatomical_system and not contains_any(anatomical_system, [
        "cortex", "gyrus", "lobe", "system", "nucleus", "ganglia", "thalamus",
        "cerebellum", "cerebellar", "hippocampus", "amygdala", "cingulate",
        "supramarginal", "angular", "lobule", "pallidum", "putamen", "caudate",
        "insula", "striatum", "vermis"
    ]):
        warnings.append("anatomical_system may not describe an anatomical category")

    if functional_networks and not contains_any(functional_networks, ["network", "system", "circuit", "pathway", "loop"]):
        warnings.append("functional_networks may not describe a functional network/system/circuit")

    return warnings


def quality_check(cot_json, raw_text, expected_atlas_anchor=None):
    warnings = []
    if not isinstance(cot_json, dict):
        return False, ["parsed output is not a JSON object"]

    for field in REQUIRED_JSON_FIELDS:
        if field not in cot_json:
            warnings.append("missing field: {}".format(field))

    for field in ["primary_functions", "functional_networks", "cognitive_behavioral_keywords"]:
        value = cot_json.get(field)
        if not isinstance(value, list) or len(value) == 0:
            warnings.append("{} must be a non-empty list".format(field))

    warnings.extend(check_reasoning_chain(
        cot_json,
        str(cot_json.get("roi_name", "")),
        str(cot_json.get("original_description", ""))
    ))
    warnings.extend(check_atlas_anchor_consistency(cot_json, expected_atlas_anchor))
    warnings.extend(check_system_network_separation(cot_json))
    warnings.extend(check_aal_label_consistency(
        cot_json,
        str(cot_json.get("roi_name", "")),
        str(cot_json.get("original_description", ""))
    ))

    combined_text = json.dumps(cot_json, ensure_ascii=False)
    combined_lower = combined_text.lower()
    for phrase in GENERIC_PHRASES:
        if phrase.lower() in combined_lower:
            warnings.append("generic phrase detected: {}".format(phrase))

    for field in ["fmri_dynamic_relevance", "edge_interpretation"]:
        value = cot_json.get(field, "")
        if not isinstance(value, str) or not value.strip():
            warnings.append("{} must be a non-empty string".format(field))
            continue
        value_lower = value.lower()
        for phrase in GENERIC_PHRASES:
            if phrase.lower() in value_lower:
                warnings.append("{} contains generic phrase: {}".format(field, phrase))

    for label in FORBIDDEN_LABELS:
        if text_contains_forbidden_label(combined_text, label):
            warnings.append("forbidden disease/label term detected: {}".format(label))

    return len(warnings) == 0, warnings


def generate_and_parse_json(prompt, generator_fn, max_retries, expected_atlas_anchor=None):
    raw_text = ""
    last_error = None
    last_warnings = []
    for attempt in range(max_retries + 1):
        raw_text = generator_fn(prompt, attempt, last_warnings)
        try:
            cot_json = parse_generated_json(raw_text)
            quality_pass, quality_warnings = quality_check(cot_json, raw_text, expected_atlas_anchor)
            if quality_pass or attempt == max_retries:
                if quality_pass:
                    return raw_text, cot_json, True, quality_warnings, False
                return raw_text, cot_json, False, quality_warnings, True
            last_warnings = quality_warnings
        except Exception as exc:
            last_error = exc
            last_warnings = ["JSON parse failed: {}".format(exc)]

    if last_error is not None:
        return raw_text, None, False, ["JSON parse failed after retries: {}".format(last_error)], True
    return raw_text, None, False, last_warnings, True


def build_retry_guidance(warnings):
    guidance = []
    warning_text = " ".join(warnings).lower()
    if "gyrus" in warning_text and "sulcus" in warning_text:
        guidance.append("The previous output confused gyrus and sulcus. Preserve the atlas anchor gyrus in anatomical_location and Step 1; do not rewrite it as sulcus.")
    if any(term in warning_text for term in ["superior", "middle", "inferior"]):
        guidance.append("The previous output changed a directional term. Preserve superior/middle/inferior exactly as implied by the atlas anchor; do not replace it with another directional term.")
    if "angular" in warning_text:
        guidance.append("The previous output missed angular gyrus. anatomical_location and Step 1 must explicitly contain angular gyrus when the atlas anchor contains angular gyrus.")
    if "temporal pole" in warning_text or "middle temporal pole" in warning_text:
        guidance.append("The previous output changed middle temporal pole. Preserve middle temporal pole or middle temporal gyrus pole semantics; do not rewrite it as superior or inferior temporal region.")
    if "heschl" in warning_text or "functional_networks" in warning_text:
        guidance.append("If the ROI is Heschl or auditory cortex, use functional_networks such as auditory network, auditory processing network, or temporal auditory network.")
    if "cerebelum" in warning_text or "cerebell" in warning_text:
        guidance.append("For Cerebelum_* labels, cerebellum/cerebellar/cerebellar cortex are valid spellings. Keep anatomical_system anatomical, such as cerebellum, cerebellar cortex, or cerebellar system.")
    return guidance


def generate_cot_texts(args):
    roi_items = read_roi_descriptions(args.roi_description_path)
    previous_results = None
    old_failed_names = set()
    recheck_fixed_names = []
    if args.only_failed_from is not None:
        with open(args.only_failed_from, "r", encoding="utf-8") as f:
            previous_results = json.load(f)
        old_failed_names = {
            item["roi_name"]
            for item in previous_results
            if (not item.get("quality_pass", False)) or item.get("needs_manual_review", False)
        }
        roi_items = [item for item in roi_items if item["roi_name"] in old_failed_names]

    if args.max_rois is not None:
        roi_items = roi_items[:args.max_rois]
    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    previous_by_name = {}
    if previous_results is not None:
        previous_by_name = {item["roi_name"]: item for item in previous_results}

    items_to_generate = []
    for item in roi_items:
        previous_item = previous_by_name.get(item["roi_name"])
        if previous_item is None:
            items_to_generate.append(item)
            continue
        cot_json = previous_item.get("cot_json")
        quality_pass, quality_warnings = quality_check(
            cot_json,
            previous_item.get("cot_text_raw", ""),
            item["atlas_anchor"]
        )
        previous_item["quality_pass"] = quality_pass
        previous_item["quality_warnings"] = quality_warnings
        previous_item["needs_manual_review"] = not quality_pass
        previous_item["atlas_anchor"] = item["atlas_anchor"]
        if quality_pass:
            recheck_fixed_names.append(item["roi_name"])
        else:
            items_to_generate.append(item)

    if previous_results is not None:
        roi_items = items_to_generate
        print("Loaded previous full JSON: {}".format(args.only_failed_from))
        print("Old failed/manual ROI count: {}".format(len(old_failed_names)))
        print("Fixed by checker re-evaluation without regeneration: {}".format(len(recheck_fixed_names)))
        print("ROI count to regenerate: {}".format(len(roi_items)))

    tokenizer = None
    model = None
    if args.generator == "hf-causal-lm" and roi_items:
        tokenizer, model = load_hf_causal_lm(
            args.qwen_model_path,
            local_files_only=not args.allow_download
        )

    results = []
    for idx, item in enumerate(roi_items, start=1):
        prompt = build_cot_prompt(item["roi_name"], item["original_description"])
        expected_atlas_anchor = item["atlas_anchor"]
        cot_text_raw = ""
        cot_json = None
        quality_pass = False
        quality_warnings = []
        needs_manual_review = False
        if args.generator == "template":
            cot_text_raw = generate_with_template(item["roi_name"], item["original_description"])
            cot_json = parse_generated_json(cot_text_raw)
            quality_pass, quality_warnings = quality_check(cot_json, cot_text_raw, expected_atlas_anchor)
            needs_manual_review = not quality_pass
        elif args.generator == "hf-causal-lm":
            def generator_fn(current_prompt, attempt, warnings):
                retry_prompt = current_prompt
                if attempt > 0:
                    warning_text = "\n".join("- {}".format(warning) for warning in warnings)
                    retry_guidance = "\n".join("- {}".format(line) for line in build_retry_guidance(warnings))
                    retry_prompt = current_prompt + (
                        "\n\nYour previous output was invalid or too generic. "
                        "Fix these quality warnings:\n{}"
                        "\n"
                        "Additional targeted repair instructions:\n{}"
                        "\n"
                        "Most importantly, preserve the Atlas anchor exactly in the atlas_anchor field, "
                        "and preserve its core anatomy terms in both anatomical_location and reasoning_chain Step 1. "
                        "If a warning says the output changed or missed the Atlas anchor, regenerate the JSON while keeping the original atlas phrase. "
                        "Do not replace a gyrus with a sulcus, superior with middle/inferior, precentral with postcentral, or orbital with a non-orbital frontal area. "
                        "Return only one valid JSON object with all required fields. "
                        "Use concrete neuroanatomical and functional-network terms. "
                        "Preserve the requested ROI name and original description."
                    ).format(warning_text, retry_guidance)
                return generate_with_hf_causal_lm(
                    retry_prompt,
                    tokenizer,
                    model,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    top_p=args.top_p
                )

            (
                cot_text_raw,
                cot_json,
                quality_pass,
                quality_warnings,
                needs_manual_review,
            ) = generate_and_parse_json(
                prompt,
                generator_fn,
                args.max_retries,
                expected_atlas_anchor
            )
        else:
            raise ValueError("Unsupported generator: {}".format(args.generator))

        results.append({
            "roi_name": item["roi_name"],
            "original_description": item["original_description"],
            "atlas_anchor": expected_atlas_anchor,
            "cot_prompt": prompt,
            "cot_text_raw": cot_text_raw,
            "cot_json": cot_json,
            "quality_pass": quality_pass,
            "quality_warnings": quality_warnings,
            "needs_manual_review": needs_manual_review,
        })
        print("[{}/{}] {} | quality_pass={} | needs_manual_review={}".format(
            idx,
            len(roi_items),
            item["roi_name"],
            quality_pass,
            needs_manual_review
        ))
        if quality_warnings:
            print("  warnings: {}".format("; ".join(quality_warnings)))

    if previous_results is not None:
        generated_by_name = {item["roi_name"]: item for item in results}
        merged_results = []
        for item in previous_results:
            merged_results.append(generated_by_name.get(item["roi_name"], item))
        results = merged_results

    if args.output_format == "jsonl":
        with open(output_path, "w", encoding="utf-8") as f:
            for item in results:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
    else:
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

    print("Saved COT texts to {}".format(output_path))
    print("ROI count: {}".format(len(results)))
    if previous_results is not None:
        print("Recheck fixed ROI count: {}".format(len(recheck_fixed_names)))
        if recheck_fixed_names:
            print("Recheck fixed ROIs: {}".format(", ".join(recheck_fixed_names)))


def main():
    parser = argparse.ArgumentParser(description="Generate COT-enhanced ROI semantic texts offline.")
    parser.add_argument("--roi_description_path", required=True,
                        help="Input txt file. Each line: ROI_NAME: ROI_DESCRIPTION")
    parser.add_argument("--output_path", required=True,
                        help="Output json/jsonl path.")
    parser.add_argument("--output_format", choices=["json", "jsonl"], default="json")
    parser.add_argument("--generator", choices=["template", "hf-causal-lm"], default="hf-causal-lm",
                        help="Use Qwen2.5-7B-Instruct by default, or template for a smoke test.")
    parser.add_argument("--qwen_model_path", "--llama_model_path", dest="qwen_model_path",
                        default="Qwen/Qwen2.5-7B-Instruct",
                        help="Local model directory or Hugging Face ID (default: %(default)s).")
    parser.add_argument("--allow_download", action="store_true",
                        help="Allow Hugging Face to download missing model files.")
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--max_retries", type=int, default=2,
                        help="Retry count when generated JSON cannot be parsed.")
    parser.add_argument("--max_rois", type=int, default=None,
                        help="Optionally process only the first N ROIs.")
    parser.add_argument("--only_failed_from", default=None,
                        help="Path to a previous full JSON. Recheck old failed/manual ROIs, regenerate only those still failing, and merge back into a full output.")
    args = parser.parse_args()
    generate_cot_texts(args)


if __name__ == "__main__":
    main()
