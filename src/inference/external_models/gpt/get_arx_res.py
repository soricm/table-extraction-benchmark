"""Usage:
python get_arx_res.py --output_dir /path/to/save/batch_outputs/
"""

import os
from openai import OpenAI

client = OpenAI()

out_dir = input("Enter the output path for batch outputs: ")
os.makedirs(out_dir + "/batch_outputs", exist_ok=True)

batches = client.batches.list()

all_batches = []

page = client.batches.list()
all_batches.extend(page.data)

while page.has_more:
    page = client.batches.list(after=page.last_id)
    all_batches.extend(page.data)

print(f"Found {len(all_batches)} batches")


for batch in all_batches:
    batch_id = batch.id
    status = batch.status
    output_file_id = batch.output_file_id

    if status != "completed":
        print(f"Skipping {batch_id} (status={status})")
        continue

    if not output_file_id:
        print(f"No output file for {batch_id}")
        continue

    print(f"Downloading output for {batch_id}")
    try:
        content = client.files.content(output_file_id)
    except Exception as e:
        print(f"Failed to download output for {batch_id}: {e}")
        continue

    out_path = f"{out_dir}/batch_outputs/{batch_id}.jsonl"
    with open(out_path, "wb") as f:
        f.write(content.read())

print("Done.")
