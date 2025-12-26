import torch
import torch.nn as nn


NUM_EPOCHS=40
class GazeModel(nn.Module):

    def __init__(self, head_pose_dim=3, gaze_dim=2):
        super().__init__()
        
        # Convolutional feature extractor
        self.features = nn.Sequential(
            nn.Conv2d(in_channels=1,
                      out_channels=32,
                      kernel_size=5,
                      padding=2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2,
                         stride=2),
             
            nn.Conv2d(in_channels=32,
                      out_channels=32,
                      kernel_size=5,
                      padding=2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2,
                         stride=2),
            
            nn.Conv2d(in_channels=32,
                      out_channels=64,
                      kernel_size=5,
                      padding=2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2,
                         stride=2),
            
            nn.Conv2d(in_channels=64, 
                      out_channels=64,
                      kernel_size=3,
                      padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2,
                         stride=2),
            
            nn.Flatten()
        )
        
        # Fully connected layers
        self.fc = nn.Sequential(
            nn.Linear(64 * 2 * 3 + head_pose_dim, 500),
            nn.ReLU(),
            nn.Linear(500, gaze_dim)
        )
        
    def forward(self, x_eye, x_head):
        # Extract features from eye image
        x = self.features(x_eye)
        
        # Concatenate with 3D head pose (yaw, pitch, roll)
        x = torch.cat((x, x_head), dim=1)
        
        # Predict gaze
        gaze = self.fc(x)
        
        return gaze

class HeadPoseModel(nn.Module):

    def __init__(self, feat_dim=128, output_head_dim=3):
        super().__init__()

        # 1. Feature Extractor (Matches the architecture of your GazeModel)
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(in_channels=64,
                      out_channels=128
                      ,kernel_size=3,
                      padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),

            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten()
        )

        self.regressor = nn.Sequential(
            nn.Linear(128 * 4 * 4, feat_dim),
            nn.ReLU(),
            nn.Dropout(),
            nn.Linear(feat_dim, output_head_dim)
        )

    def forward(self, x_eye):
        x = self.features(x_eye)
        head_pose_output = self.regressor(x)
        return head_pose_output


