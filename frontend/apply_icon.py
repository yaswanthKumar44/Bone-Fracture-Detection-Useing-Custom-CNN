import cv2
import os

def create_icons(source_image, base_path):
    sizes = {
        'mipmap-mdpi': 48,
        'mipmap-hdpi': 72,
        'mipmap-xhdpi': 96,
        'mipmap-xxhdpi': 144,
        'mipmap-xxxhdpi': 192
    }
    
    img = cv2.imread(source_image)
    if img is None:
        print(f"Error: Could not read {source_image}")
        return

    for folder, size in sizes.items():
        folder_path = os.path.join(base_path, folder)
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)
        
        resized = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
        output_path = os.path.join(folder_path, 'ic_launcher.png')
        cv2.imwrite(output_path, resized)
        print(f"Created {output_path}")

        # Also create round icon for modern Android
        output_path_round = os.path.join(folder_path, 'ic_launcher_round.png')
        cv2.imwrite(output_path_round, resized)

if __name__ == "__main__":
    SOURCE = "icon_source.png" 
    BASE = "frontend/android/app/src/main/res"
    create_icons(SOURCE, BASE)
