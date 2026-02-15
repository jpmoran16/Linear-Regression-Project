"""
Generate synthetic house price dataset for linear regression.
Features: square footage, bedrooms, age
Target: price
"""

import numpy as np
import pandas as pd
from pathlib import Path

# Set seed for reproducibility
np.random.seed(42)

# Number of samples
n_samples = 500

# Generate features
square_footage = np.random.randint(800, 4500, size=n_samples)
bedrooms = np.random.randint(1, 7, size=n_samples)
age = np.random.randint(0, 50, size=n_samples)

# Synthetic price formula (with noise)
# Base: ~$100/sqft, $30k per bedroom, -$2k per year of age
base_price = 80
price_per_sqft = 120
price_per_bedroom = 35000
price_per_year_age = -2000

noise = np.random.normal(0, 15000, size=n_samples)
price = (
    base_price * 1000
    + price_per_sqft * square_footage
    + price_per_bedroom * bedrooms
    + price_per_year_age * age
    + noise
)
price = np.maximum(price, 80000)  # Floor at $80k

# Create DataFrame
df = pd.DataFrame(
    {
        "square_footage": square_footage,
        "bedrooms": bedrooms,
        "age": age,
        "price": price.astype(int),
    }
)

# Save to CSV
output_path = Path(__file__).parent / "house_data.csv"
df.to_csv(output_path, index=False)
print(f"Dataset saved to: {output_path}")
print(f"Shape: {df.shape}")
print(df.head(10))
