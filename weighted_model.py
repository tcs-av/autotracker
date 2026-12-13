from ultralytics.nn.tasks import DetectionModel
import torch.nn as nn

#class WeightedDetectionModel(nn.Module):
#   pass

class WeightedDetectionModel(DetectionModel):
    def forward(self, x, *args, **kwargs):
        return super().forward(x, *args, **kwargs)