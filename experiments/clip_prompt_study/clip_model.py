"""AnomalyCLIP encoders and hard-prompt arms for VisA."""

from pathlib import Path
import sys

import torch
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = ROOT / "external" / "AnomalyCLIP"
LOCAL_DEPS = ROOT / "part2" / ".deps"
BACKBONE = ROOT / "weights" / "ViT-L-14-336px.pt"
# The checkpoint directory identifies the evaluation dataset, VisA. See train.sh.
CHECKPOINT = UPSTREAM / "checkpoints" / "9_12_4_multiscale_visa" / "epoch_15.pth"
IMAGE_SIZE = 448
DESIGN = {
    "Prompt_length": 12,
    "learnabel_text_embedding_depth": 9,
    "learnabel_text_embedding_length": 4,
}
ANOMALY_PHRASES = (
    "damaged object",
    "defective object",
    "object with a missing piece",
    "object with a scratched surface",
)
ARMS = ("P0", "P1", "P2", "P3")


@torch.no_grad()
def load_model(device):
    """Load the frozen backbone and the float32 MVTec-trained prompt learner."""
    for directory in (LOCAL_DEPS, UPSTREAM):
        if directory.is_dir() and str(directory) not in sys.path:
            sys.path.insert(0, str(directory))
    from AnomalyCLIP_lib import load
    from prompt_ensemble import AnomalyCLIP_PromptLearner, tokenize

    for path in (BACKBONE, CHECKPOINT):
        if not path.is_file():
            raise FileNotFoundError(path)
    model, _ = load(str(BACKBONE), device="cpu", design_details=DESIGN)
    learner = AnomalyCLIP_PromptLearner(model, DESIGN)
    state = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    learner.load_state_dict(state["prompt_learner"])

    # Use the checkpoint's original tokens and embeddings for damaged object.
    prefix = " ".join(["X"] * learner.n_ctx_neg)
    extra_tokens = tokenize([f"{prefix} {phrase}." for phrase in ANOMALY_PHRASES[1:]])
    extra_suffixes = model.token_embedding(extra_tokens)[:, 1 + learner.n_ctx_neg :]
    learner.register_buffer("extra_anomaly_tokens", extra_tokens, persistent=False)
    learner.register_buffer("extra_anomaly_suffixes", extra_suffixes, persistent=False)

    model.to(device).eval()
    model.visual.DAPM_replace(DPAM_layer=20)
    model.requires_grad_(False)
    learner.to(device=device, dtype=torch.float32).eval().requires_grad_(False)
    return model, learner


@torch.no_grad()
def image_features(model, batch):
    """Encode preprocessed 448px images to unit global and final DPAM patch features."""
    if batch.ndim != 4 or batch.shape[1:] != (3, IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError(f"Expected [B, 3, {IMAGE_SIZE}, {IMAGE_SIZE}], got {tuple(batch.shape)}")
    batch = batch.to(device=model.visual.conv1.weight.device)
    global_features, (patch_features,) = model.encode_image(
        batch, feature_list=[24], DPAM_layer=20
    )
    return F.normalize(global_features.float(), dim=-1), F.normalize(
        patch_features[:, 1:].float(), dim=-1
    )


def text_features(model, learner, arm="P0"):
    """Return unit normal and anomaly text vectors with gradients to unlocked prompts."""
    if arm not in ARMS:
        raise ValueError(f"Unknown prompt arm {arm!r}; expected one of {ARMS}")
    prompts, tokens, compounds = learner(cls_id=None)
    encoded = F.normalize(model.encode_text_learn(prompts, tokens, compounds).float(), dim=-1)
    if arm == "P0":
        return encoded

    # Encode just the added phrase to reuse the exact P0 normal and damaged vectors.
    index = ARMS.index(arm) - 1
    extra_slice = slice(index, index + 1)
    extra_prompt = torch.cat(
        (prompts[1:, : 1 + learner.n_ctx_neg], learner.extra_anomaly_suffixes[extra_slice]),
        dim=1,
    )
    extra = model.encode_text_learn(extra_prompt, learner.extra_anomaly_tokens[extra_slice], compounds)
    extra = F.normalize(extra.float(), dim=-1)
    anomaly = F.normalize((encoded[1:] + extra) / 2, dim=-1)
    return torch.cat((encoded[:1], anomaly), dim=0)
