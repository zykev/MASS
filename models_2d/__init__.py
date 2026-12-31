"""2D adaptation of MASS/Iris for 2D RGB intraoral images."""

from .iris_2d import Iris2D
from .encoder_2d import UNet_Encoder2D
from .decoder_2d import UNet_Decoder2D

__all__ = ["Iris2D", "UNet_Encoder2D", "UNet_Decoder2D"]
