from PIL import Image

# Open PNG image
img = Image.open("woman.png")

# Resize to specific width and height
resized_img = img.resize((1632, 806))

# Save resized image
resized_img.save("output.png")

print("Image resized successfully!")