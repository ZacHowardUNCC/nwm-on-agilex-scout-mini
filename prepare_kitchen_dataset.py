import os
from PIL import Image

def convert_png_to_jpg(root_dir):
    for subdir, dirs, files in os.walk(root_dir):
        for file in files:
            if file.endswith('.png'):
                png_path = os.path.join(subdir, file)
                jpg_path = os.path.splitext(png_path)[0] + '.jpg'
                try:
                    with Image.open(png_path) as im:
                        rgb_im = im.convert('RGB')
                        rgb_im.save(jpg_path, 'JPEG', quality=95)
                    print(f"Converted {png_path} -> {jpg_path}")
                except Exception as e:
                    print(f"Failed to convert {png_path}: {e}")

if __name__ == "__main__":
    kitchen_dir = "data/kitchen"
    convert_png_to_jpg(kitchen_dir)
    print("Done converting all PNGs to JPGs in data/kitchen.")
