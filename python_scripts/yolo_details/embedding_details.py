import torch
from ultralytics import YOLOE
from ultralytics.nn.text_model import MobileCLIP

# 1. Initialize the base YOLOE structure
model = YOLOE("yoloe-26n-seg.pt")
prompts = ["person", "backpack", "red coffee mug"]

print("--- Instantiating Pure Python Text Module ---")
# Bypass the hardcoded .ts wrapper by creating the underlying MobileCLIP module natively on CPU
text_encoder = MobileCLIP(size="b", device=torch.device("cpu"))

# 2. Extract Token IDs 
tokens = text_encoder.tokenize(prompts)
print(f"Token Tensor Shape: {tokens.shape}") 
print(f"Raw Matrix Tokens:\n{tokens[:, :10]} ... (showing first 10 columns)")

# 3. Extract Dense Vector Embeddings
with torch.no_grad():
    # This runs the transformer layers inside YOLOE's text mechanism
    raw_embeddings = text_encoder.encode_text(tokens)

print("\n--- Shared Semantic Space ---")
print(f"Raw Text Embeddings Shape: {raw_embeddings.shape}") # [3, 512]

# 4. Replicate the Exact Tensor Passed to the Vision Architecture
# YOLO takes these features and packages them into a static context tensor
yolo_class_embeddings = raw_embeddings.unsqueeze(0) 
print(f"Final Class Space Alignment Shape: {yolo_class_embeddings.shape}") # [1, 3, 512]