from pdf2image import pdfinfo_from_path, convert_from_path
from tqdm import tqdm
import os, json, argparse


def generate_images(file_path):
    w, h = 771, 1000

    base_dir = os.path.dirname(file_path)
    file_name = os.path.splitext(os.path.basename(file_path))[0]
    output_folder = os.path.join(base_dir, file_name)
    os.makedirs(output_folder, exist_ok=True)

    maxPages = pdfinfo_from_path(file_path)["Pages"]
    images = []
    for page in range(1, maxPages + 1, 50):
        images = images + convert_from_path(
            pdf_path=file_path,
            # dpi=300,
            size=(w, h),
            first_page=page,
            last_page=min(page + 50 - 1, maxPages),
        )
    # images = convert_from_path(
    #     pdf_path=file_path,
    #     dpi=300,
    # )

    print("=============done================")

    size = []
    for i, image in enumerate(images):

        name = file_name + f"_{i}.jpg"
        dir = os.path.join(output_folder, name)
        image.save(dir, "JPEG")

        size.append({"file_name": name, "size": tuple(image.size)})

    out_file = os.path.join(output_folder, file_name + "_size.json")
    with open(out_file, "w", encoding="utf-8") as json_file:
        json.dump(size, json_file, ensure_ascii=False, indent=4)


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--file_path", help="file_path of the .pdf file")
    return parser.parse_args()


def main():
    args = get_args()
    print(args.__dict__)
    generate_images(args.file_path)


if __name__ == "__main__":
    main()
