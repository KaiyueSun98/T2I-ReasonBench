import argparse
import base64
import concurrent.futures
import csv
import json
import mimetypes
import os
import re

from openai import OpenAI

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DIMENSIONS = {
    "idiom": {
        "prompt_json": "prompts/idiom_interpretation.json",
        "qs_json": "evaluation_qs/evaluation_idiom.json",
        "output_path": "csv_result/idiom",
        "criteria": [
            ("reason_evaluation", "answer_2", "score_acc", "score_a_avg"),
            ("quality_evaluation", "answer_3", "score_qual", "score_q_avg"),
        ],
        "weights": [0.9, 0.1],
        "header": ["id", "prompt", "answer_1", "answer_2", "score_acc", "answer_3",
                   "score_qual", "score_a_avg", "score_q_avg", "score_avg"],
    },
    "textual_image": {
        "prompt_json": "prompts/textual_image_design.json",
        "qs_json": "evaluation_qs/evaluation_textual_image.json",
        "output_path": "csv_result/textual_image",
        "criteria": [
            ("reason_evaluation", "answer_2", "score_reason", "score_reason_avg"),
            ("quality_evaluation", "answer_3", "score_quality", "score_quality_avg"),
            ("text_rendering_evaluation", "answer_4", "score_text_rendering", "score_text_rendering_avg"),
        ],
        "weights": [0.7, 0.1, 0.2],
        "header": ["id", "prompt", "answer_1", "answer_2", "score_reason", "answer_3",
                   "score_quality", "answer_4", "score_text_rendering", "score_reason_avg",
                   "score_quality_avg", "score_text_rendering_avg", "score_avg"],
    },
    "entity": {
        "prompt_json": "prompts/entity_reasoning.json",
        "qs_json": "evaluation_qs/evaluation_entity.json",
        "output_path": "csv_result/entity",
        "criteria": [
            ("entity_evaluation", "answer_2", "score_entity", "score_e_avg"),
            ("other_details_evaluation", "answer_3", "score_detail", "score_d_avg"),
            ("quality_evaluation", "answer_4", "score_quality", "score_q_avg"),
        ],
        "weights": [0.7, 0.2, 0.1],
        "header": ["id", "prompt", "answer_1", "answer_2", "score_entity", "answer_3",
                   "score_detail", "answer_4", "score_quality", "score_e_avg",
                   "score_d_avg", "score_q_avg", "score_avg"],
    },
    "scientific": {
        "prompt_json": "prompts/scientific_reasoning.json",
        "qs_json": "evaluation_qs/evaluation_scientific.json",
        "output_path": "csv_result/scientific",
        "criteria": [
            ("scientific_evaluation", "answer_2", "score_scientific", "score_s_avg"),
            ("other_details_evaluation", "answer_3", "score_detail", "score_d_avg"),
            ("quality_evaluation", "answer_4", "score_qual", "score_q_avg"),
        ],
        "weights": [0.7, 0.2, 0.1],
        "header": ["id", "prompt", "answer_1", "answer_2", "score_scientific", "answer_3",
                   "score_detail", "answer_4", "score_qual", "score_s_avg",
                   "score_d_avg", "score_q_avg", "score_avg"],
    },
}


def _lenient_loads(s):
    for fix in (lambda x: x,
                lambda x: re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f]', ' ', x),
                lambda x: re.sub(r',\s*([}\]])', r'\1', re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f]', ' ', x))):
        try:
            return json.loads(fix(s), strict=False)
        except Exception:
            continue
    return None


def extract_json(text):
    if not text:
        return None
    candidates = []
    for m in re.finditer(r'```(?:json)?\s*(\{.*?\})\s*```', text, re.DOTALL):
        candidates.append(m.group(1))
    depth = 0
    start = None
    for i, ch in enumerate(text):
        if ch == '{':
            if depth == 0:
                start = i
            depth += 1
        elif ch == '}':
            depth -= 1
            if depth == 0 and start is not None:
                candidates.append(text[start:i + 1])
                start = None
    m = re.search(r'\{.*\}', text, re.DOTALL)
    if m:
        candidates.append(m.group(0))
    for c in candidates:
        j = _lenient_loads(c)
        if isinstance(j, dict) and 'score' in j:
            return j
    sc = re.findall(r'(?:score|s)\s*[:=]?\s*(0\.5|0|1)(?![0-9.])', text, re.IGNORECASE)
    if len(sc) >= 2:
        return {"score": [float(x) for x in sc]}
    return None


def encode_image(image_path):
    with open(image_path, "rb") as image_file:
        mime = mimetypes.guess_type(image_path)[0] or "image/jpeg"
        return f"data:{mime};base64,{base64.b64encode(image_file.read()).decode('utf-8')}"


def strip_thinking(text):
    if text is None:
        return ""
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[-1]
    elif "<think>" in text:
        raise ValueError("Thinking block has no final answer")
    text = text.strip()
    if not text:
        raise ValueError("Empty final answer after thinking")
    return text


def openai_ask(client, messages, judge_model, max_tokens):
    model_lower = judge_model.lower()
    kwargs = {
        "model": judge_model,
        "messages": messages,
        "temperature": 0,
        "stream": False,
        "max_tokens": max_tokens,
        "timeout": 600 if ("qwen3-vl" in model_lower or "qwen3_vl" in model_lower) else 180,
    }
    if "gemini" in model_lower:
        kwargs["extra_body"] = {
            "google": {
                "thinking_config": {"include_thoughts": False, "thinking_budget": -1}
            }
        }
    elif "qwen3.5" in model_lower or "qwen3_5" in model_lower:
        kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
    completion = client.chat.completions.create(**kwargs)
    choice = completion.choices[0]
    if choice.finish_reason != "stop" and ("qwen" in model_lower or choice.finish_reason is not None):
        raise ValueError(f"Incomplete judge answer: {choice.finish_reason}")
    return strip_thinking(choice.message.content)


def score_question(generate, messages, description, question_criteria):
    q = f"""\
Based on the image and your previous description, answer the following questions: q1, q2, ...
For each question, assign a score of 1, 0.5 or 0 according to the corresponding scoring criteria: c1, c2, ...
Here are the questions and criteria: {question_criteria}
Carefully consider the image and each question before responding, then provide your answer in json format:
{{"reason": [your detailed reasoning], "score": [s1,s2, ...]"}}"""
    new_messages = messages + [
        {"role": "assistant", "content": description},
        {"role": "user", "content": [{"type": "text", "text": q}]},
    ]
    answer = generate(new_messages)
    data = extract_json(answer)
    if data is None or 'score' not in data:
        raise ValueError(f"Could not parse score JSON from: {answer}")
    scores = [float(x) for x in data['score']]
    if isinstance(question_criteria, dict):
        expected = sum(
            isinstance(k, str) and k.startswith("q") and k[1:].isdigit()
            for k in question_criteria
        )
        if len(scores) != expected:
            raise ValueError(f"Score count {len(scores)} != expected question count {expected}")
    if any(x not in (0, 0.5, 1) for x in scores):
        raise ValueError(f"Invalid question scores: {scores}")
    return answer, scores, sum(scores) / len(scores)


def eval_item(generate, item, config, image_content):
    messages = [{
        "role": "user",
        "content": [
            image_content(item["image_path"]),
            {"type": "text", "text": "Describe this image."},
        ],
    }]
    description = generate(messages)
    row = [item["image_name"], item["prompt"], description]
    avgs = []
    weighted = 0.0
    for (key, answer_col, score_col, avg_col), weight in zip(config["criteria"], config["weights"]):
        answer, scores, avg = score_question(
            generate, messages, description, item["qs"][key]
        )
        row.extend([answer, scores])
        avgs.append(avg)
        weighted += weight * avg
    row.extend(avgs)
    row.append(weighted)
    return row


def build_parser(dimension, default_base_url, default_judge_model, default_api_key):
    config = DIMENSIONS[dimension]
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_folder", type=str, required=True, help="path to generated images")
    parser.add_argument("--output_path", type=str, default=config["output_path"], help="folder for csv results")
    parser.add_argument("--prompt_json", type=str, default=os.path.join(ROOT, config["prompt_json"]))
    parser.add_argument("--qs_json", type=str, default=os.path.join(ROOT, config["qs_json"]))
    parser.add_argument("--model_name", type=str, required=True, help="name of the T2I model to be evaluated")
    parser.add_argument("--judge_model", type=str, default=default_judge_model, help="MLLM evaluator model")
    parser.add_argument("--base_url", type=str, default=default_base_url, help="OpenAI-compatible API base url")
    parser.add_argument("--api_key", type=str, default=default_api_key)
    parser.add_argument("--max_workers", type=int, default=5)
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=None,
        help="maximum tokens per generation (default: 4096 for Qwen3.5, 8192 otherwise)",
    )
    return parser


def evaluate(args, dimension, config, generate, image_content):
    with open(args.prompt_json, 'r', encoding='utf-8') as f:
        prompts = json.load(f)
    with open(args.qs_json, 'r', encoding='utf-8') as f:
        qs = json.load(f)

    os.makedirs(args.output_path, exist_ok=True)
    csv_path = os.path.join(args.output_path, f"{args.model_name}.csv")
    evaluated = set()
    if os.path.exists(csv_path):
        with open(csv_path, 'r', newline='', encoding='utf-8') as f:
            reader = csv.reader(f)
            next(reader, None)
            evaluated = {row[0] for row in reader if row and row[0].split('.')[0].isdigit()}

    all_images = sorted(f for f in os.listdir(args.image_folder)
                        if f[0].isdigit() and (f.endswith('.png') or f.endswith('.jpg')))
    left = []
    for image_name in all_images:
        if image_name in evaluated:
            continue
        num = int(image_name[:4]) - 1
        assert qs[num]["id"] == num + 1, f"Image {image_name} does not match qs id {num + 1}."
        left.append({
            "image_name": image_name,
            "prompt": qs[num].get("prompt", prompts[num]["prompt"]),
            "image_path": os.path.join(args.image_folder, image_name),
            "qs": qs[num],
        })

    with open(csv_path, 'a', newline='', encoding='utf-8') as csvfile:
        writer = csv.writer(csvfile)
        if not evaluated and os.path.getsize(csv_path) == 0:
            writer.writerow(config["header"])
            csvfile.flush()
        max_workers = getattr(args, "max_workers", 1)
        if max_workers > 1:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = [executor.submit(eval_item, generate, item, config, image_content)
                           for item in left]
                for future in concurrent.futures.as_completed(futures):
                    try:
                        writer.writerow(future.result())
                        csvfile.flush()
                    except Exception as e:
                        print(f"An error occurred: {e}")
        else:
            for item in left:
                try:
                    writer.writerow(eval_item(generate, item, config, image_content))
                    csvfile.flush()
                except Exception as e:
                    print(f"An error occurred: {e}")

    with open(csv_path, 'r', newline='', encoding='utf-8') as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = sorted((row for row in reader if row and row[0].split('.')[0].isdigit()),
                      key=lambda row: int(row[0].split('.')[0]))
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)

    n = len(rows)
    if n:
        cols = [c[3] for c in config["criteria"]] + ["score_avg"]
        avgs = [sum(float(row[header.index(col)]) for row in rows) / n for col in cols]
        summary = ["scores (%):"] + [round(x * 100, 2) for x in avgs]
        print("number of images evaluated:", n, summary)
        with open(csv_path, 'a', newline='', encoding='utf-8') as f:
            csv.writer(f).writerow(summary)
    print(csv_path)


def run(dimension, default_base_url, default_judge_model, default_api_key):
    args = build_parser(dimension, default_base_url, default_judge_model, default_api_key).parse_args()
    if args.max_tokens is None:
        model_lower = args.judge_model.lower()
        args.max_tokens = 4096 if ("qwen3.5" in model_lower or "qwen3_5" in model_lower) else 8192
    config = DIMENSIONS[dimension]
    client = OpenAI(base_url=args.base_url, api_key=args.api_key)

    def generate(messages):
        return openai_ask(client, messages, args.judge_model, args.max_tokens)

    def image_content(image_path):
        return {"type": "image_url", "image_url": {"url": encode_image(image_path)}}

    evaluate(args, dimension, config, generate, image_content)
