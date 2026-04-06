import argparse
from src.core.pipeline_runner import run_pipeline

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Chemin du fichier YAML")
    args = parser.parse_args()

    run_pipeline(args.config)

if __name__ == "__main__":
    main()