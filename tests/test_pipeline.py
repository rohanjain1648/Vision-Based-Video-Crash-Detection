import unittest
import torch
import os
import shutil
import cv2
import numpy as np
from PIL import Image
import sys

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '../src'))

from dataset import get_dataloaders
from model import CrashDetectionModel
from train import train_model
from inference import predict_video

class TestPipeline(unittest.TestCase):
    def setUp(self):
        self.test_dir = 'test_data'
        self.train_dir = os.path.join(self.test_dir, 'train')
        self.val_dir = os.path.join(self.test_dir, 'val')
        self.classes = ['crash', 'no_crash']
        
        # Create dummy directories
        for cls in self.classes:
            os.makedirs(os.path.join(self.train_dir, cls), exist_ok=True)
            os.makedirs(os.path.join(self.val_dir, cls), exist_ok=True)
            
        # Create dummy images
        for cls in self.classes:
            for i in range(5):
                img = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))
                img.save(os.path.join(self.train_dir, cls, f'{i}.jpg'))
                img.save(os.path.join(self.val_dir, cls, f'{i}.jpg'))
                
        # Create dummy video
        self.video_path = 'test_video.mp4'
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(self.video_path, fourcc, 20.0, (224, 224))
        for _ in range(10):
            frame = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
            out.write(frame)
        out.release()

    def tearDown(self):
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir)
        if os.path.exists(self.video_path):
            os.remove(self.video_path)
        if os.path.exists('test_output.mp4'):
            os.remove('test_output.mp4')
        if os.path.exists('test_model.pth'):
            os.remove('test_model.pth')

    def test_pipeline(self):
        print("Testing Data Loading...")
        dataloaders, sizes, classes = get_dataloaders(self.test_dir, batch_size=2)
        self.assertEqual(len(classes), 2)
        self.assertEqual(sizes['train'], 10)
        
        print("Testing Model Initialization...")
        model = CrashDetectionModel(num_classes=2)
        
        print("Testing Training Loop...")
        criterion = torch.nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        # Run for 1 epoch on CPU for speed
        model = train_model(model, dataloaders, sizes, criterion, optimizer, num_epochs=1, device='cpu')
        
        print("Saving Model...")
        torch.save(model.state_dict(), 'test_model.pth')
        self.assertTrue(os.path.exists('test_model.pth'))
        
        print("Testing Inference...")
        predict_video(self.video_path, 'test_model.pth', 'test_output.mp4')
        self.assertTrue(os.path.exists('test_output.mp4'))

if __name__ == '__main__':
    unittest.main()
