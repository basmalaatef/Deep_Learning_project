import torch
import tempfile
import os

from siamese_network import SiameseNetwork
from siamese_network import save_checkpoint, load_checkpoint


def test_siamese_network():

    print("Starting Siamese Network Tests...")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Using device:", device)

    # Create the model with pretrained weights
    model = SiameseNetwork(
        embedding_dim=128,
        pretrained=True
    ).to(device)

    print("Model created successfully!")

    # Dummy images for testing only
    img1 = torch.randn(2, 3, 224, 224).to(device)
    img2 = torch.randn(2, 3, 224, 224).to(device)

    # Test forward pass
    model.train()

    embedding1, embedding2 = model(img1, img2)

    assert embedding1.shape == (2, 128)
    assert embedding2.shape == (2, 128)

    print("Forward pass test passed!")

    # Test embedding extraction
    model.train()

    single_embedding = model.get_embedding(img1[0:1])

    assert single_embedding.shape == (1, 128)

    # Check that get_embedding restores training mode
    assert model.training is True

    print("Embedding extraction test passed!")

    # Check L2 normalization
    norms = torch.norm(single_embedding, p=2, dim=1)

    assert torch.allclose(
        norms,
        torch.ones_like(norms),
        atol=1e-6
    )

    print("L2 normalization test passed!")

    # Test checkpoint saving and loading
    with tempfile.TemporaryDirectory() as temp_dir:

        checkpoint_path = os.path.join(
            temp_dir,
            "test_checkpoint.pth"
        )

        model.eval()

        save_checkpoint(model, checkpoint_path)

        loaded_model = load_checkpoint(
            checkpoint_path,
            device=device
        )

        loaded_model.eval()

        original_embedding = model.get_embedding(img1[0:1])
        loaded_embedding = loaded_model.get_embedding(img1[0:1])

        assert torch.allclose(
            original_embedding,
            loaded_embedding,
            atol=1e-6
        )

    print("Checkpoint save/load test passed!")

    print("\nAll tests passed successfully!")


if __name__ == "__main__":
    test_siamese_network()