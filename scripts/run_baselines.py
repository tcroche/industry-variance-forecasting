"""Fit HAR on training dates and score both forecasts on validation dates."""

from src.baselines import validation_scores
from src.data import ROOT, load_development_data, save_bytes


def main():
    daily, calendar = load_development_data()
    sectors = daily.drop(columns="market")
    scores = validation_scores(sectors, calendar)
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    save_bytes(results / "validation_baselines.csv", scores.to_csv().encode())
    blocks = calendar["split"].eq("validation").sum()
    print(f"Validation: {blocks} blocks x {sectors.shape[1]} sectors")
    print(scores.to_string(float_format="{:.6f}".format))


if __name__ == "__main__":
    main()
