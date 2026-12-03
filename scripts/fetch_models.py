"""Install pinned model inputs and create a local inference configuration."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import urllib.request
from huggingface_hub import hf_hub_download, snapshot_download

REVISIONS = {
    "nemotron": (
        "nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B",
        "c421d6acdb436edd7ae00565f6414631fb9bd56d",
    ),
    "ears": (
        "laion/humaneness-ears-base-medium",
        "818506970d93c809a3295a0a02c40dee8ff2bfc3",
    ),
    "moss": (
        "OpenMOSS-Team/MOSS-Audio-8B-Instruct",
        "d4dc5a6d8cd79b43dcd82884c75e303b1ecd016d",
    ),
    "full": (
        "laion/moss-audio-8b-instruct-voice-caption-director-vocal-bursts",
        "94739d397a220552b2e3d6f316401e64d5b93d14",
    ),
    "director": (
        "laion/moss-audio-director-caption-dual-gemini",
        "42670457f83483296d3c5cc88619ff7c5bd25131",
    ),
    "burst": (
        "laion/moss-audio-burst-caption-dual-gemini",
        "66310672b3b9c1d1eb7a7584a4d5aadcaa6d6e1b",
    ),
}
ONNX = {
    "r34": (
        "Wespeaker/wespeaker-voxceleb-resnet34-LM",
        "f0c48c298fd835726c27956a5d617bad7115627e",
        "voxceleb_resnet34_LM.onnx",
        "7bb2f06e9df17cdf1ef14ee8a15ab08ed28e8d0ef5054ee135741560df2ec068",
    ),
    "r293": (
        "Wespeaker/wespeaker-voxceleb-resnet293-LM",
        "6e6bffe5bf3d772a1f143dc6dbfea58a0799ea83",
        "voxceleb_resnet293_LM.onnx",
        "dbb1ccc7754caff552ebc46347a51aaee2669bb24efc740e665d1a1133d20e98",
    ),
}
WES_REV = "9fecd6cb4f47475d01761d87c826298dff4ef18c"
EXTERNAL = {
    "sim100.onnx": (
        "voxblink2_samresnet100_ft.onnx",
        "c745571610ae105494a122e0597e5806e3f2e5de5a77e9ba91c915572e41861a",
    ),
    "w2v.tar.gz": (
        "voxceleb_voxblink2_w2v_bert2_lora_adapterMFA_lm.tar.gz",
        "4118823fd3b09e66c9e28b06e1ff11f81f3f6a2a989175e00da55c644eb893fe",
    ),
}
FILTERS = {
    "nemotron": [
        "*.json",
        "*.jinja",
        "model.safetensors",
        "LICENSE*",
        "THIRD_PARTY*",
        "licenses/*",
    ],
    "ears": [
        "inference.py",
        "model.py",
        "classes.json",
        "*normalization.json",
        "medium/config.json",
        "medium/model.safetensors",
        "medium/preprocessor_config.json",
        "LICENSE*",
        "NOTICE*",
    ],
    "moss": ["*.json", "*.py", "*.jinja", "*.safetensors", "*.txt", "LICENSE*"],
    "full": [
        "inference.py",
        "moss_compat.py",
        "adapter_config.json",
        "adapter_model.safetensors",
        "upstream/*",
        "recipe/*.py",
        "LICENSE*",
    ],
    "director": [
        "inference.py",
        "moss_compat.py",
        "adapter_config.json",
        "adapter_model.safetensors",
        "LICENSE*",
    ],
    "burst": [
        "inference.py",
        "moss_compat.py",
        "adapter_config.json",
        "adapter_model.safetensors",
        "LICENSE*",
    ],
}


def verify(path, expected):
    h = sha256()
    with path.open("rb") as f:
        while buf := f.read(4 << 20):
            h.update(buf)
    if h.hexdigest() != expected:
        raise ValueError("Unexpected upstream content for " + path.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    root = args.directory.resolve()
    root.mkdir(parents=True, exist_ok=True)
    cfg = {}
    for key, (repo, rev) in REVISIONS.items():
        dest = root / key
        snapshot_download(
            repo, revision=rev, local_dir=dest, allow_patterns=FILTERS[key]
        )
        cfg[key] = str(dest)
    speakers = root / "speakers"
    speakers.mkdir(exist_ok=True)
    for k, (repo, rev, name, digest) in ONNX.items():
        src = Path(hf_hub_download(repo, name, revision=rev))
        verify(src, digest)
        dst = speakers / (k + ".onnx")
        if not dst.exists():
            shutil.copyfile(src, dst)
        verify(dst, digest)
    for name, (origin, digest) in EXTERNAL.items():
        dst = speakers / name
        if not dst.exists():
            tmp = dst.with_suffix(".partial")
            url = (
                "https://www.modelscope.cn/datasets/wenet/wespeaker_pretrained_models/resolve/master/"
                + origin
            )
            with urllib.request.urlopen(url, timeout=120) as src, tmp.open("wb") as out:
                shutil.copyfileobj(src, out)
            verify(tmp, digest)
            tmp.replace(dst)
        else:
            verify(dst, digest)
    w2v = speakers / "w2v"
    w2v.mkdir(exist_ok=True)
    with tarfile.open(speakers / "w2v.tar.gz", "r|gz") as archive:
        found = set()
        for member in archive:
            name = Path(member.name).name
            if name in ("config.yaml", "avg_model.pt") and member.isfile():
                if name in found:
                    raise ValueError("Ambiguous tar member " + name)
                found.add(name)
                dst = w2v / name
                tmp = dst.with_suffix(".partial")
                with tmp.open("wb") as out:
                    shutil.copyfileobj(archive.extractfile(member), out)
                tmp.replace(dst)
        if found != {"config.yaml", "avg_model.pt"}:
            raise ValueError("Missing checkpoint members")
    snapshot_download(
        "facebook/w2v-bert-2.0",
        revision="da985ba0987f70aaeb84a80f2851cfac8c697a7b",
        local_dir=speakers / "bert",
        allow_patterns=[
            "config.json",
            "model.safetensors",
            "preprocessor_config.json",
            "LICENSE*",
        ],
    )
    verify(
        speakers / "bert/model.safetensors",
        "eb890c9660ed6e3414b6812e27257b8ce5454365d5490d3ad581ea60b93be043",
    )
    source = root / "wespeaker-source"
    if not source.exists():
        subprocess.run(
            ["git", "clone", "https://github.com/wenet-e2e/wespeaker.git", str(source)],
            check=True,
        )
    subprocess.run(
        ["git", "-C", str(source), "checkout", "--detach", WES_REV], check=True
    )
    cfg.update(speaker_models=str(speakers), wespeaker_source=str(source))
    dest = root / "models.json"
    dest.write_text(json.dumps(cfg, indent=2) + "\n")
    print(dest)


if __name__ == "__main__":
    main()
