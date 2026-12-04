from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class WineSample(BaseModel):
    model_config = ConfigDict(extra="forbid")

    wine_type: Literal["red", "white"]
    alcohol: float = Field(ge=0, le=25)
    citric_acid: float = Field(ge=0, le=2)
    density: float = Field(ge=0.9, le=1.1)
    ph: float = Field(gt=0, le=14)
    residual_sugar: float = Field(ge=0, le=100)
    total_sulfur_dioxide: float = Field(ge=0, le=1000)
    fixed_acidity: float = Field(ge=0, le=20)
