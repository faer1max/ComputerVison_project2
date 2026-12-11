"""Checkpoint-only model loading for the current course protocol."""
import sys

import numpy as np
import torch


def load_dino(assets):
    sys.path.insert(0, str(assets / "external/AnomalyDINO"))
    from src.backbones import DINOv2Wrapper

    class LocalDINO(DINOv2Wrapper):
        def load_model(self):
            model = torch.hub.load(
                str(assets / "external/dinov2"),
                "dinov2_vits14", source="local", pretrained=False,
            )
            weights = assets / "weights/dinov2_vits14_pretrain.pth"
            model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
            return model.eval().cuda()

    return LocalDINO("dinov2_vits14", "cuda", 448)


@torch.inference_mode()
def load_clip(assets):
    checkout = assets / "external/AnomalyCLIP"
    sys.path[:0] = [str(checkout), str(assets / "part2/.deps")]
    import AnomalyCLIP_lib as lib
    from prompt_ensemble import AnomalyCLIP_PromptLearner

    params = {
        "Prompt_length": 12,
        "learnabel_text_embedding_depth": 9,
        "learnabel_text_embedding_length": 4,
    }
    model, _ = lib.load("ViT-L/14@336px", device="cpu", design_details=params,
                        download_root=str(assets / "weights"))
    prompt = checkout / "checkpoints/9_12_4_multiscale_visa/epoch_15.pth"
    learner = AnomalyCLIP_PromptLearner(model, params)
    state = torch.load(prompt, map_location="cpu", weights_only=True)
    learner.load_state_dict(state["prompt_learner"])
    model = model.cuda().eval()
    learner = learner.cuda().eval()
    model.visual.DAPM_replace(DPAM_layer=20)
    prompts, tokens, compound = learner(cls_id=None)
    text = model.encode_text_learn(prompts, tokens, compound).float()
    text = torch.nn.functional.normalize(torch.stack(torch.chunk(text, 2), dim=1), dim=-1)
    return model, text


def foreground_masks(model, features):
    """Use the upstream agnostic PCA mask with a fixed per-image RNG seed."""
    masks = []
    for feature in features:
        np.random.seed(0)
        masks.append(model.compute_background_mask(feature, (32, 32), threshold=10, masking_type=True))
    return np.stack(masks)
