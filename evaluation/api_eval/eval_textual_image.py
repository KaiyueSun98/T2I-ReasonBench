import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import run

if __name__ == "__main__":
    run(
        "textual_image",
        default_base_url=os.environ.get("EVAL_API_BASE", "https://api.openai.com/v1"),
        default_judge_model=os.environ.get("EVAL_API_MODEL", "gemini-2.5-pro"),
        default_api_key=os.environ.get("EVAL_API_KEY", "EMPTY"),
    )
