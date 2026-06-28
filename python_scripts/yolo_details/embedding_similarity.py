import torch
from ultralytics import YOLOE

model = YOLOE("yoloe-26n-seg.pt")

# Choose two highly similar words and one unrelated word
classes = ["Dog", "puppy", "bag"]
embeddings = model.get_text_pe(classes).squeeze(0)  # Shape: [3, 512]

# Ensure they are L2 Normalized
embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=-1)

print(f"Embeddings Shape: {embeddings.shape}")  # Should be [3, 512]
print(f"Embeddings:\n{embeddings}\n")  # Display the embeddings for inspection

# Calculate Cosine Similarities via Dot Product
sim_dog_puppy = torch.dot(embeddings[0], embeddings[1]).item()
sim_dog_forklift = torch.dot(embeddings[0], embeddings[2]).item()

print(f"Similarity ('Dog' vs 'puppy'): {sim_dog_puppy:.4f}")
print(f"Similarity ('Dog' vs 'bag'): {sim_dog_forklift:.4f}")