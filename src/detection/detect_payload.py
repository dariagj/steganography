#main writter:  Jimena
from PIL import Image
from src.detection.chi_square_spatial import chi_square_spatial_score

def scan_image_for_payload(image_path: str):
   
    image_sus = Image.open(image_path) #we want to check if an image has a payload
    
    stego_score = chi_square_spatial_score(image_sus)
     
    
    if stego_score > 0.80:
         print(f"Most likely has a hidden payload: {image_path}, score: {stego_score}")
    elif stego_score < 0.05:
         print(f"Most likely doesnt have a payload: {image_path}, score: {stego_score}")
    else:
         print(f"Not clear if there is a payload: {image_path}, score: {stego_score}")