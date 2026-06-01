"""Usage examples:
python run_gpt.py --image_folder /path/to/images/ --output_file /path/to/save/file_input.json --name dataset
python run_gpt.py --output_file /path/to/save/file_input.json --name dataset
"""

import argparse
import json
import os
from openai import OpenAI
from tqdm import tqdm
import time
from ..utils import PROMPT, save_requests

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_folder", type=str)
    parser.add_argument("--output_file", type=str)
    parser.add_argument("--name", type=str)
    return parser.parse_args()


class GPTTableExtract:
    def __init__(
        self,
        image_folder: str,
        output_file: str,
        name: str,
        CHUNK_SIZE: int = 10000,
    ):
        self.client = OpenAI()
        self.image_folder = image_folder
        self.output_file = output_file
        self.CHUNK_SIZE = CHUNK_SIZE
        self.name = name
        self.chunk_jsonl_path = None
        self.prompt = PROMPT
        if self.name == "brgm":
            with open("../name_mapping.json", "r") as f:
                self.mapping = json.load(f)

    def input(self, image_name: str) -> dict:
        if self.name == "brgm":
            safe_name = image_name.encode("ascii", "ignore").decode("ascii")
            assert self.mapping[safe_name] == image_name, f"{safe_name} != {image_name}"
        else:
            safe_name = image_name

        url = f"https://dataset-tab.s3.eu-west-3.amazonaws.com/{self.name}/images/{safe_name}"
        call = {
            "custom_id": safe_name,
            "method": "POST",
            "url": "/v1/responses",
            "body": {
                "model": "gpt-4.1",
                "input": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": self.prompt},
                            {"type": "input_image", "image_url": url},
                        ],
                    }
                ],
            },
        }

        return call

    def upload_chunk_concurrently(self, current_chunk_paths):
        requests_data = []
        for image_name in tqdm(current_chunk_paths):
            call = self.input(image_name)
            requests_data.append(call)
        return requests_data

    def chunk_inf(self):
        """If the image folder is provided, this will read all images, prepare the corresponding JSONL request data, and save it to a file for later uploading."""
        self.all_image_names = [
            img
            for img in os.listdir(self.image_folder)
            if img.lower().endswith((".jpg"))
        ]
        current_chunk_paths = self.all_image_names  # [i : i + self.CHUNK_SIZE]
        json_file_path = f"{self.output_file}.jsonl"

        requests_data = self.upload_chunk_concurrently(current_chunk_paths)
        print("Save.", json_file_path)
        save_requests(json_file_path, requests_data)

    def load_json(self, json_file_path, batch_name="my-batch-requests"):
        """If the JSONL file is already prepared, this will upload it to OpenAI and create a batch job for processing.
        The `batch_name` can be used to identify the job later when polling for results."""

        batch_input_file = self.client.files.create(
            file=open(json_file_path, "rb"), purpose="batch"
        )

        print(batch_input_file)

        batch_input_file_id = batch_input_file.id
        print(f"Creating batch job from file ID: {batch_input_file_id}")
        self.client.batches.create(
            input_file_id=batch_input_file_id,
            endpoint="/v1/responses",
            completion_window="24h",
            metadata={"description": f"inf_{json_file_path[-10:-6]}"},
        )
        # print(self.client.batches.list())

    def job(self, file_batch_job):
        batch_job = self.client.batches.get(name=file_batch_job)

        completed_states = set(
            [
                "JOB_STATE_SUCCEEDED",
                "JOB_STATE_FAILED",
                "JOB_STATE_CANCELLED",
                "JOB_STATE_EXPIRED",
            ]
        )

        print(f"Polling status for job: {file_batch_job}")
        batch_job = self.client.batches.get(name=file_batch_job)  # Initial get
        while batch_job.state.name not in completed_states:
            print(f"Current state: {batch_job.state.name}")
            time.sleep(30)  # Wait for 30 seconds before polling again
            batch_job = self.client.batches.get(name=file_batch_job)
        print(f"Job finished with state: {batch_job.state.name}")
        if batch_job.state.name == "JOB_STATE_FAILED":
            print(f"Error: {batch_job.error}")

    def res(self):
        job_name = self.name
        batch_job = self.client.batches.get(name=job_name)

        if batch_job.state.name == "JOB_STATE_SUCCEEDED":

            result_file_name = batch_job.dest.file_name

            print(f"Results are in file: {result_file_name}")
            local_output_path = f"{self.output_file}.jsonl"

            file_content = self.client.files.download(file=result_file_name)
            with open(local_output_path, "wb") as f:
                f.write(file_content)
            print(f"Successfully saved results to: {local_output_path}")

            # Optional: Print the first few lines to confirm format
            print("\nFirst 3 lines of output:")
            for line in file_content.decode("utf-8").splitlines()[:3]:
                print(line)
        else:
            print(f"Job did not succeed. Final state: {batch_job.state.name}")
            if batch_job.error:
                print(f"Error: {batch_job.error}")


if __name__ == "__main__":
    args = get_args()
    model = GPTTableExtract(
        image_folder=args.image_folder,
        output_file=args.output_file,
        name=args.name,
    )
    if args.image_folder:
        model.chunk_inf()
    else:
        model.load_json(args.output_file)
