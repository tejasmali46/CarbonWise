"""Pydantic request and response schemas matching the 19 Carbon Emission dataset features."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

BodyTypeLiteral = Literal["normal", "obese", "overweight", "underweight"]
SexLiteral = Literal["female", "male"]
DietLiteral = Literal["omnivore", "pescatarian", "vegan", "vegetarian"]
ShowerLiteral = Literal["daily", "less frequently", "more frequently", "twice a day"]
HeatingLiteral = Literal["coal", "electricity", "natural gas", "wood"]
TransportLiteral = Literal["private", "public", "walk/bicycle"]
VehicleTypeLiteral = Literal["diesel", "electric", "hybrid", "lpg", "petrol", "Not Applicable"]
SocialLiteral = Literal["never", "often", "sometimes"]
AirTravelLiteral = Literal["frequently", "never", "rarely", "very frequently"]
WasteBagSizeLiteral = Literal["extra large", "large", "medium", "small"]
EnergyEfficiencyLiteral = Literal["No", "Sometimes", "Yes"]
RecyclingItemLiteral = Literal["Paper", "Plastic", "Glass", "Metal"]
CookingItemLiteral = Literal["Stove", "Oven", "Microwave", "Grill", "Airfryer"]


class CarbonPredictionRequest(BaseModel):
    """Input payload representing all 19 lifestyle features from the Carbon Emission dataset."""

    model_config = ConfigDict(populate_by_name=True, str_strip_whitespace=True)

    body_type: BodyTypeLiteral = Field(..., alias="Body Type")
    sex: SexLiteral = Field(..., alias="Sex")
    diet: DietLiteral = Field(..., alias="Diet")
    how_often_shower: ShowerLiteral = Field(..., alias="How Often Shower")
    heating_energy_source: HeatingLiteral = Field(..., alias="Heating Energy Source")
    transport: TransportLiteral = Field(..., alias="Transport")
    vehicle_type: VehicleTypeLiteral | None = Field(default="Not Applicable", alias="Vehicle Type")
    social_activity: SocialLiteral = Field(..., alias="Social Activity")
    monthly_grocery_bill: float = Field(..., alias="Monthly Grocery Bill", ge=0, le=5000)
    frequency_of_traveling_by_air: AirTravelLiteral = Field(
        ..., alias="Frequency of Traveling by Air"
    )
    vehicle_monthly_distance_km: float = Field(
        ..., alias="Vehicle Monthly Distance Km", ge=0, le=50000
    )
    waste_bag_size: WasteBagSizeLiteral = Field(..., alias="Waste Bag Size")
    waste_bag_weekly_count: float = Field(..., alias="Waste Bag Weekly Count", ge=0, le=100)
    how_long_tv_pc_daily_hour: float = Field(
        ..., alias="How Long TV PC Daily Hour", ge=0, le=24
    )
    how_many_new_clothes_monthly: float = Field(
        ..., alias="How Many New Clothes Monthly", ge=0, le=200
    )
    how_long_internet_daily_hour: float = Field(
        ..., alias="How Long Internet Daily Hour", ge=0, le=24
    )
    energy_efficiency: EnergyEfficiencyLiteral = Field(..., alias="Energy efficiency")
    recycling: list[RecyclingItemLiteral] = Field(default_factory=list, alias="Recycling")
    cooking_with: list[CookingItemLiteral] = Field(default_factory=list, alias="Cooking_With")

    @model_validator(mode="after")
    def normalize_and_validate_vehicle(self) -> "CarbonPredictionRequest":
        """Normalize Vehicle Type for non-private transport and require valid fuel type for private."""
        if self.transport != "private":
            self.vehicle_type = "Not Applicable"
        elif self.vehicle_type is None or self.vehicle_type == "Not Applicable":
            raise ValueError(
                "Vehicle Type is required when Transport is 'private' "
                "(choose one of: diesel, electric, hybrid, lpg, petrol)."
            )
        # Deduplicate list inputs while preserving order
        self.recycling = list(dict.fromkeys(self.recycling))
        self.cooking_with = list(dict.fromkeys(self.cooking_with))
        return self

    def to_model_row(self) -> dict[str, Any]:
        """Convert validated payload to a dictionary keyed by exact CSV column names."""
        return {
            "Body Type": self.body_type,
            "Sex": self.sex,
            "Diet": self.diet,
            "How Often Shower": self.how_often_shower,
            "Heating Energy Source": self.heating_energy_source,
            "Transport": self.transport,
            "Vehicle Type": self.vehicle_type or "Not Applicable",
            "Social Activity": self.social_activity,
            "Monthly Grocery Bill": self.monthly_grocery_bill,
            "Frequency of Traveling by Air": self.frequency_of_traveling_by_air,
            "Vehicle Monthly Distance Km": self.vehicle_monthly_distance_km,
            "Waste Bag Size": self.waste_bag_size,
            "Waste Bag Weekly Count": self.waste_bag_weekly_count,
            "How Long TV PC Daily Hour": self.how_long_tv_pc_daily_hour,
            "How Many New Clothes Monthly": self.how_many_new_clothes_monthly,
            "How Long Internet Daily Hour": self.how_long_internet_daily_hour,
            "Energy efficiency": self.energy_efficiency,
            "Recycling": str(self.recycling),
            "Cooking_With": str(self.cooking_with),
        }


class FeatureContributionItem(BaseModel):
    """Exact model-supported contribution of a single input feature relative to training baseline."""

    feature: str
    submitted_value: str
    contribution: float
    direction: Literal["increases", "decreases", "neutral"]


class DatasetReferenceContext(BaseModel):
    """Dataset reference statistics clearly separated from personal population norms."""

    dataset_mean: float
    dataset_median: float
    dataset_min: float
    dataset_max: float
    dataset_q1: float
    dataset_q3: float
    difference_from_dataset_mean: float
    percentile_in_dataset: float
    note: str


class RegressionSummary(BaseModel):
    """Structured continuous regression prediction summary."""

    carbon_emission: float
    unit: str = "units"
    selected_model: str


class ClassificationPrediction(BaseModel):
    """Independent supervised emission category prediction and training-percentile context."""

    category: str
    probabilities: dict[str, float] | None = None
    classifier_model: str
    thresholds: dict[str, Any]
    regression_implied_category: str
    agrees_with_regression: bool
    agreement_note: str
    threshold_note: str


class ClusteringPrediction(BaseModel):
    """Unsupervised K-Means lifestyle profile assignment (derived without CarbonEmission)."""

    cluster_id: int
    cluster_name: str
    description: str
    population_percentage: float
    average_emission: float
    distinguishing_characteristics: list[str] = Field(default_factory=list)
    pca_coordinates: dict[str, float] | None = None
    user_vs_cluster: list[dict[str, str]] = Field(default_factory=list)
    cluster_distribution: list[dict[str, Any]] = Field(default_factory=list)


class PredictionResponse(BaseModel):
    """Prediction response returned by POST /api/predict."""

    predicted_carbon_emission: float
    selected_model: str
    model_version: str
    prediction_status: Literal["success"]
    prediction: RegressionSummary
    classification: ClassificationPrediction | None = None
    clustering: ClusteringPrediction | None = None
    submitted_summary: dict[str, Any]
    dataset_reference: DatasetReferenceContext
    contribution_method: str
    contribution_note: str
    feature_contributions: list[FeatureContributionItem]
    recommendations: list[str]
    disclaimer: str
