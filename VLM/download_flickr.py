"""
Download Flickr8k dataset from Kaggle.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load API token from .env file
load_dotenv()


def main():
    print("\nDownloading Flickr8k dataset...")

    # Import Kaggle API
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError:
        print("Error: kaggle package not found")
        print("Install it with: pip install kaggle")
        return

    # Authenticate with Kaggle
    try:
        api = KaggleApi()
        api.authenticate()
        print("Connected to Kaggle")
    except Exception as e:
        print(f"Authentication failed: {e}")
        print("\nMake sure your .env file contains:")
        print("KAGGLE_API_TOKEN=your_token_here")
        return

    # Download the dataset
    dataset = "adityajn105/flickr8k"
    data_path = "./data"

    print(f"\nDownloading {dataset}...")
    print("This might take a few minutes depending on your connection.")

    try:
        api.dataset_download_files(dataset, path=data_path, unzip=True)
        print(f"\nDataset saved to {data_path}")
    except Exception as e:
        print(f"Download failed: {e}")
        return

    # Quick check
    images = Path(data_path) / "Images"
    if images.exists():
        image_count = len(list(images.glob("*.jpg")))
        print(f"Found {image_count} images")

        captions = list(Path(data_path).glob("*.txt")) + list(
            Path(data_path).glob("*.csv")
        )
        if captions:
            print(f"Caption files: {', '.join(f.name for f in captions)}")

        print("\nAll set! You can now use the dataset.")
    else:
        print("\nWarning: Images directory not found")


if __name__ == "__main__":
    main()
