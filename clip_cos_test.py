import torch
import clip
from PIL import Image

device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load("ViT-B/32", device=device)

image = preprocess(Image.open("Untitled 2.jpg")).unsqueeze(0).to(device)
image = preprocess(Image.open("Untitled.jpg")).unsqueeze(0).to(device)

texts = [
    "a photo of a cat",
    "a photo of a dog",
    "a photo of a car",
]
text = clip.tokenize(texts).to(device)

with torch.no_grad():
    img_f = model.encode_image(image)
    txt_f = model.encode_text(text)

# cosine similarity = dot product after normalization
img_f = img_f / img_f.norm(dim=-1, keepdim=True)
txt_f = txt_f / txt_f.norm(dim=-1, keepdim=True)
cos = (img_f @ txt_f.T).squeeze(0)

print("Cosine similiarity score:")
for t, s in zip(texts, cos.tolist()):
    print(f"{s: .4f} | {t}")

print("\nSoftmax probabilities (optional):")
probs = cos.softmax(dim=0)
for t, p in zip(texts, probs. tolist()):
    print(f"{p: .3f} | {t}")
