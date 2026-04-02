import torch
import cv2
import argparse
import numpy as np
from torchvision import transforms
from model import CrashDetectionModel
from PIL import Image

def predict_video(video_path, model_path, output_path='output.mp4', input_size=224):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load Model
    # Assuming 2 classes: 0: crash, 1: no_crash (or vice versa depending on folder order)
    # We need to know the class mapping. For now, we'll assume alphabetical order:
    # crash, no_crash. So 0=crash, 1=no_crash.
    class_names = ['crash', 'no_crash'] 
    model = CrashDetectionModel(num_classes=len(class_names))
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()

    # Preprocessing
    transform = transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # Video Capture
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error opening video file {video_path}")
        return

    # Video Writer
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    frame_count = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Convert BGR to RGB for PIL
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb_frame)
        
        # Preprocess
        input_tensor = transform(pil_image)
        input_batch = input_tensor.unsqueeze(0).to(device)

        # Inference
        with torch.no_grad():
            outputs = model(input_batch)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            prob, preds = torch.max(probabilities, 1)
            
            prediction = class_names[preds.item()]
            confidence = prob.item()

        # Annotation
        color = (0, 0, 255) if prediction == 'crash' else (0, 255, 0)
        label = f"{prediction}: {confidence:.2f}"
        
        cv2.putText(frame, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        
        out.write(frame)
        
        frame_count += 1
        if frame_count % 30 == 0:
            print(f"Processed {frame_count} frames")

    cap.release()
    out.release()
    print(f"Inference complete. Output saved to {output_path}")

def main():
    parser = argparse.ArgumentParser(description='Run inference on video')
    parser.add_argument('--video', type=str, required=True, help='Path to input video')
    parser.add_argument('--model', type=str, default='best_model.pth', help='Path to trained model')
    parser.add_argument('--output', type=str, default='output.mp4', help='Path to output video')
    args = parser.parse_args()

    predict_video(args.video, args.model, args.output)

if __name__ == '__main__':
    main()
