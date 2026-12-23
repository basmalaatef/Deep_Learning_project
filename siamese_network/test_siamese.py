import os
import tempfile
import torch
import torch.nn.functional as F
from torchvision import models

from siamese_net import (
    ResNet18,
    SiameseNetwork,
    save_checkpoint,
    load_checkpoint
)


# ==================================================
# Setup
# ==================================================

torch.manual_seed(42)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Starting Siamese Network Tests...")
print("Device:", device)


# ==================================================
# Test 1: ResNet18 Architecture
# ==================================================

print("\n========== Test 1: ResNet18 Architecture ==========")

manual_model = ResNet18(num_classes=1000).to(device)

x = torch.randn(2, 3, 224, 224).to(device)

manual_model.eval()

with torch.inference_mode():
    output = manual_model(x)

assert output.shape == (2, 1000)

print("Architecture output shape:", output.shape)
print("ResNet18 architecture test passed!")


# ==================================================
# Test 2: Numerical Equivalence with Torchvision
# ==================================================

print("\n========== Test 2: Numerical Equivalence ==========")

torchvision_model = models.resnet18(weights=None).to(device)

# Copy the same weights to both architectures
torchvision_model.load_state_dict(
    manual_model.state_dict(),
    strict=True
)

torchvision_model.eval()

with torch.inference_mode():

    manual_output = manual_model(x)

    torchvision_output = torchvision_model(x)

max_difference = torch.max(
    torch.abs(manual_output - torchvision_output)
).item()

print("Maximum difference:", max_difference)

torch.testing.assert_close(
    manual_output,
    torchvision_output,
    rtol=1e-5,
    atol=1e-6
)

print("Numerical equivalence test passed!")


# ==================================================
# Test 3: Pretrained Weights Loading
# ==================================================

print("\n========== Test 3: Pretrained Weights ==========")

model = SiameseNetwork(
    embedding_dim=128,
    pretrained=True
).to(device)

print("Pretrained weights loaded successfully!")

print("Embedding dimension:", model.embedding_dim)


# ==================================================
# Test 4: Siamese Forward Pass
# ==================================================

print("\n========== Test 4: Siamese Forward Pass ==========")

model.eval()

img1 = torch.randn(2, 3, 224, 224).to(device)
img2 = torch.randn(2, 3, 224, 224).to(device)

with torch.inference_mode():

    embedding1, embedding2 = model(img1, img2)

print("Embedding 1 shape:", embedding1.shape)
print("Embedding 2 shape:", embedding2.shape)

assert embedding1.shape == (2, 128)
assert embedding2.shape == (2, 128)

print("Siamese forward test passed!")


# ==================================================
# Test 5: L2 Normalization
# ==================================================

print("\n========== Test 5: L2 Normalization ==========")

norms1 = torch.norm(
    embedding1,
    p=2,
    dim=1
)

norms2 = torch.norm(
    embedding2,
    p=2,
    dim=1
)

print("Embedding 1 norms:", norms1)
print("Embedding 2 norms:", norms2)

torch.testing.assert_close(
    norms1,
    torch.ones_like(norms1),
    rtol=1e-5,
    atol=1e-5
)

torch.testing.assert_close(
    norms2,
    torch.ones_like(norms2),
    rtol=1e-5,
    atol=1e-5
)

print("L2 normalization test passed!")


# ==================================================
# Test 6: Embedding Extraction
# ==================================================

print("\n========== Test 6: Embedding Extraction ==========")

model.train()

images = torch.randn(4, 3, 224, 224).to(device)

extracted_embeddings = model.get_embedding(images)

print("Extracted embeddings shape:", extracted_embeddings.shape)

assert extracted_embeddings.shape == (4, 128)

assert not extracted_embeddings.requires_grad

# Check that the original training mode is restored
assert model.training is True

print("Embedding extraction test passed!")


# ==================================================
# Test 7: Backpropagation and Fine-tuning
# ==================================================

print("\n========== Test 7: Backpropagation ==========")

model.train()

img1 = torch.randn(2, 3, 224, 224).to(device)
img2 = torch.randn(2, 3, 224, 224).to(device)

# Clear old gradients
model.zero_grad(set_to_none=True)

# Forward Pass
embedding1, embedding2 = model(img1, img2)

# Temporary test loss only
loss = F.mse_loss(embedding1, embedding2)

# Backward Pass
loss.backward()

# Check gradients in the embedding head
head_has_gradient = any(
    parameter.grad is not None
    for parameter in model.embedding_head.parameters()
)

# Check gradients in the backbone
backbone_has_gradient = any(
    parameter.grad is not None
    for parameter in model.backbone.parameters()
)

print("Temporary test loss:", loss.item())
print("Embedding head gradients:", head_has_gradient)
print("Backbone gradients:", backbone_has_gradient)

assert head_has_gradient
assert backbone_has_gradient

# Check that parameters are trainable
assert all(
    parameter.requires_grad
    for parameter in model.parameters()
)

print("Backpropagation test passed!")


# ==================================================
# Test 8: Checkpoint Save and Load
# ==================================================

print("\n========== Test 8: Checkpoint Save/Load ==========")

model.eval()

with tempfile.TemporaryDirectory() as temp_dir:

    checkpoint_path = os.path.join(
        temp_dir,
        "test_checkpoint.pth"
    )

    # Save
    save_checkpoint(
        model,
        checkpoint_path
    )

    assert os.path.exists(checkpoint_path)

    # Load
    loaded_model = load_checkpoint(
        checkpoint_path,
        device=device
    )

    loaded_model.eval()

    test_images = torch.randn(2, 3, 224, 224).to(device)

    with torch.inference_mode():

        original_embeddings = model.get_embedding(test_images)

        loaded_embeddings = loaded_model.get_embedding(test_images)

    torch.testing.assert_close(
        original_embeddings,
        loaded_embeddings,
        rtol=1e-5,
        atol=1e-6
    )

    assert loaded_model.embedding_dim == 128

    print("Checkpoint saved and loaded successfully!")
    print("Loaded embedding dimension:", loaded_model.embedding_dim)

print("Checkpoint test passed!")


# ==================================================
# Final Result
# ==================================================

print("\n==========================================")
print("ALL TESTS PASSED SUCCESSFULLY!")
print("==========================================")
