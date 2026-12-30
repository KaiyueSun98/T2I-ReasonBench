import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qwen_vllm import run_vl

if __name__ == "__main__":
    run_vl("textual_image")
