"""Usage:
python run_gemini.py --image_folder /path/to/images --output_file /path/to/gemini_icdar_input.json --name dataset
"""

import argparse
import os
from google import genai
from google.genai import types
from tqdm import tqdm
import time
from .utils import PROMPT, save_requests


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_folder", type=str)
    parser.add_argument("--output_file", type=str)
    parser.add_argument("--name", type=str)
    return parser.parse_args()


class GeminiTableExtract:
    def __init__(
        self, image_folder: str, output_file: str, name: str, CHUNK_SIZE: int = 10000
    ):
        self.client = genai.Client()
        self.image_folder = image_folder
        self.output_file = output_file
        self.CHUNK_SIZE = CHUNK_SIZE
        self.name = name
        self.chunk_jsonl_path = None
        self.all_image_names = [
            img
            for img in os.listdir(self.image_folder)
            if img.lower().endswith((".jpg"))
        ]
        self.prompt = PROMPT

    def input(self, image_name, image_file):
        call = {
            "key": image_name,
            "request": {
                "contents": [
                    {
                        "parts": [
                            {"text": self.prompt},
                            {
                                "file_data": {
                                    "file_uri": image_file.uri,
                                    "mime_type": image_file.mime_type,
                                }
                            },
                        ]
                    }
                ],
                "generation_config": {"temperature": 1.0},
            },
        }
        return call

    def upload_chunk_concurrently(self, current_chunk_paths):
        requests_data = []
        for image_name in tqdm(current_chunk_paths):
            image_path = os.path.join(self.image_folder, image_name)
            image_file = self.client.files.upload(
                file=image_path,
            )
            call = self.input(image_name, image_file)
            requests_data.append(call)

        return requests_data

    def chunk_inf(self):
        for i in tqdm(range(0, len(self.all_image_names), self.CHUNK_SIZE)):
            current_chunk_paths = self.all_image_names[i : i + self.CHUNK_SIZE]
            json_file_path = f"{self.output_file}_part_{i//self.CHUNK_SIZE}.jsonl"

            requests_data = self.upload_chunk_concurrently(current_chunk_paths)
            print("Save.", json_file_path)
            save_requests(json_file_path, requests_data)
            file_batch_job = self.load_json(
                json_file_path,
                batch_name=f"{self.output_file}_part_{i//self.CHUNK_SIZE}",
            )
            print("Created batch job:", file_batch_job)

    def load_json(self, json_file_path, batch_name="my-batch-requests"):

        uploaded_file = self.client.files.upload(
            file=json_file_path,
            config=types.UploadFileConfig(display_name=batch_name, mime_type="jsonl"),
        )
        print(f"Uploaded file: {uploaded_file.name}")
        file_batch_job = self.client.batches.create(
            model="gemini-2.5-pro",
            src=uploaded_file.name,
            config={
                "display_name": f"inf_{self.name}",
            },
        )

        print(f"Created batch job: {file_batch_job.name}")
        return file_batch_job.name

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


def main():
    args = get_args()
    model = GeminiTableExtract(
        image_folder=args.image_folder,
        output_file=args.output_file,
        name=args.name,
        CHUNK_SIZE=10000,
    )
    model.chunk_inf()


if __name__ == "__main__":
    main()
