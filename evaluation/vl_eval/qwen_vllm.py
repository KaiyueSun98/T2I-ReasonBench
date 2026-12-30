import argparse
import os
import sys

EVAL_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if EVAL_ROOT not in sys.path:
    sys.path.insert(0, EVAL_ROOT)

from common import DIMENSIONS, ROOT, OpenAI, encode_image, evaluate, strip_thinking

QWEN_MODELS = {
    "Qwen3-VL-32B-Thinking": {
        "max_tokens": 8192,
        "timeout": 600,
        "max_workers": 4,
        "enable_thinking": None,
    },
    "Qwen3.5-35B-A3B": {
        "max_tokens": 4096,
        "timeout": 180,
        "max_workers": 6,
        "enable_thinking": False,
    },
}


def default_base_url():
    return (
        os.environ.get("REASONBENCH_JUDGE_URL")
        or os.environ.get("JUDGE_URL")
        or "http://127.0.0.1:8000/v1"
    )


def model_config(model_name):
    lower = model_name.lower()
    if "qwen3.5" in lower or "qwen3_5" in lower:
        return QWEN_MODELS["Qwen3.5-35B-A3B"]
    return QWEN_MODELS["Qwen3-VL-32B-Thinking"]


def ask_qwen(client, messages, model_name, max_tokens, timeout, enable_thinking):
    kwargs = {
        "model": model_name,
        "messages": messages,
        "temperature": 0,
        "stream": False,
        "max_tokens": max_tokens,
        "timeout": timeout,
    }
    if enable_thinking is not None:
        kwargs["extra_body"] = {
            "chat_template_kwargs": {"enable_thinking": enable_thinking}
        }
    completion = client.chat.completions.create(**kwargs)
    choice = completion.choices[0]
    if choice.finish_reason != "stop":
        raise ValueError(f"Incomplete judge answer: {choice.finish_reason}")
    return strip_thinking(choice.message.content)


def build_parser(dimension):
    config = DIMENSIONS[dimension]
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_folder", type=str, required=True, help="path to generated images")
    parser.add_argument("--output_path", type=str, default=config["output_path"], help="folder for csv results")
    parser.add_argument("--prompt_json", type=str, default=os.path.join(ROOT, config["prompt_json"]))
    parser.add_argument("--qs_json", type=str, default=os.path.join(ROOT, config["qs_json"]))
    parser.add_argument("--model_name", type=str, required=True, help="name of the T2I model to be evaluated")
    parser.add_argument(
        "--judge_model",
        type=str,
        default=os.environ.get("JUDGE_MODEL", "Qwen3-VL-32B-Thinking"),
        help="served model name on the vLLM OpenAI-compatible server",
    )
    parser.add_argument(
        "--base_url",
        type=str,
        default=default_base_url(),
        help="OpenAI-compatible vLLM server base url (default: $REASONBENCH_JUDGE_URL, $JUDGE_URL, or http://127.0.0.1:8000/v1)",
    )
    parser.add_argument(
        "--api_key",
        type=str,
        default=os.environ.get("JUDGE_API_KEY", "EMPTY"),
    )
    parser.add_argument(
        "--max_workers",
        type=int,
        default=None,
        help="concurrent requests (default: $MAX_THREADS, or 4 for Qwen3-VL-32B-Thinking and 6 for Qwen3.5-35B-A3B)",
    )
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=None,
        help="maximum tokens per generation (default: 8192 for Qwen3-VL-32B-Thinking, 4096 for Qwen3.5-35B-A3B)",
    )
    return parser


def run_vl(dimension):
    args = build_parser(dimension).parse_args()
    config = DIMENSIONS[dimension]
    defaults = model_config(args.judge_model)
    if args.max_tokens is None:
        args.max_tokens = defaults["max_tokens"]
    if args.max_workers is None:
        env_threads = os.environ.get("MAX_THREADS")
        args.max_workers = int(env_threads) if env_threads else defaults["max_workers"]

    client = OpenAI(
        base_url=args.base_url,
        api_key=args.api_key,
        timeout=defaults["timeout"],
        max_retries=2,
    )

    def generate(messages):
        return ask_qwen(
            client,
            messages,
            args.judge_model,
            args.max_tokens,
            defaults["timeout"],
            defaults["enable_thinking"],
        )

    def image_content(image_path):
        return {"type": "image_url", "image_url": {"url": encode_image(image_path)}}

    evaluate(args, dimension, config, generate, image_content)
