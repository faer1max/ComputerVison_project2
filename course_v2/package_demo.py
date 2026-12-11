"""Package actual command-line demo runs and their representative outputs."""
import argparse
import csv
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image, ImageDraw, ImageFont

from forward import ROOT, common


def slide(command, output, prediction):
    screen = Image.new("RGB", (1344, 784), "#111b2b")
    draw = ImageDraw.Draw(screen)
    title = ImageFont.load_default(size=34)
    label = ImageFont.load_default(size=23)
    terminal = ImageFont.load_default(size=20)
    draw.text((36, 27), "VisA product inspection", font=title, fill="white")
    draw.text((36, 75), "AnomalyDINO ViT-S/14  |  Seed 0, two normal references",
              font=label, fill="#b8cee4")
    draw.rounded_rectangle((36, 128, 1308, 243), radius=14, fill="#24334a")
    draw.text((55, 143), command, font=terminal, fill="white", spacing=5)
    draw.text((55, 211), output, font=terminal, fill="#8be0bd")
    if prediction:
        with Image.open(prediction) as panel:
            screen.paste(panel, (0, 272))
    return screen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluations", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--category", default="candle", choices=common.REQUIRED_CATEGORIES)
    options = parser.parse_args()
    folder = options.evaluations / "full" / options.category
    run = json.loads((folder / "dino_0_2.json").read_text(encoding="utf-8"))
    cutoff = run["metrics"][0]["image_q95"]
    with (folder / "dino_0_2_scores.csv").open(encoding="utf-8", newline="") as stream:
        scored = [row for row in csv.DictReader(stream) if row["split"] == "test"]
    examples = (
        next(row for row in scored if row["label"] == "normal" and float(row["dino"]) < cutoff),
        next(row for row in scored if row["label"] == "anomaly" and float(row["dino"]) > cutoff),
    )
    with tempfile.TemporaryDirectory() as tmp:
        staging = Path(tmp)
        for number, example in enumerate(examples):
            name = example["label"]
            source = staging / "examples" / f"{name}.jpg"
            source.parent.mkdir(exist_ok=True)
            shutil.copyfile(common.DATA_ROOT / example["image"], source)
            output = staging / "results" / name
            command = [sys.executable, "-B", str(ROOT / "course_v2/inspect_image.py"),
                       "--category", options.category, "--image", str(source), "--output", str(output)]
            reply = subprocess.run(command, check=True, capture_output=True, text=True)
            record = json.loads((output / "prediction.json").read_text(encoding="utf-8"))
            if abs(record["image_q95"] - cutoff) > 2e-6 or abs(record["score"] - float(example["dino"])) > 2e-6:
                raise ValueError("Demo predictions differ from the recorded evaluation")
            shown = (f"> python course_v2/inspect_image.py --category {options.category}\n"
                     f"    --image examples/{name}.jpg --output results/{name}")
            slide(shown, "Running checkpoint inference and applying the normal Q95 threshold...", None).save(
                staging / f"frame-{2*number}.png")
            slide(shown, reply.stdout.strip().splitlines()[-1], output / "prediction.png").save(
                staging / f"frame-{2*number+1}.png")
        concat = staging / "frames.txt"
        concat.write_text(
            "".join(f"file 'frame-{i}.png'\nduration {3 if i % 2 == 0 else 6}\n" for i in range(4))
            + "file 'frame-3.png'\n",
            encoding="utf-8",
        )
        subprocess.run([options.ffmpeg, "-v", "error", "-f", "concat", "-safe", "0",
                        "-i", concat.name, "-vf", "fps=25", "-an", "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", "-movflags", "+faststart", "inspection.mp4"],
                       cwd=staging, check=True)
        (staging / "README.txt").write_text(
            "Course inspection demo with frozen AnomalyDINO ViT-S/14.\n"
            "The video shows the actual inference commands and results from the bundled examples.\n"
            "Each example includes its image, score, Q95, decision, heatmap and pixel mask.\n"
            "Use the repository README to prepare VisA and the checkpoint.\n"
            + "\n".join(f"{row['label']}: VisA {row['image']}" for row in examples)
            + "\nVisA: Zou et al., ECCV 2022, https://github.com/amazon-science/spot-diff (CC BY 4.0).\n",
            encoding="utf-8",
        )
        archive = options.archive.resolve()
        temporary = archive.with_suffix(".tmp")
        with ZipFile(temporary, "w", ZIP_DEFLATED) as bundle:
            for file in sorted(staging.rglob("*")):
                if file.is_file() and not (file.name.startswith("frame-") or file == concat):
                    bundle.write(file, file.relative_to(staging).as_posix())
        temporary.replace(archive)
        print(archive)


if __name__ == "__main__":
    main()
