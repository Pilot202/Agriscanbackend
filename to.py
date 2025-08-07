import json
with open("maize_plant_diseases_info.json") as f:
    try:
        disease_info = json.load(f)
        print("Successfully loaded disease info")
        print("Available diseases:", list(disease_info.keys()))
    except json.JSONDecodeError as e:
        print("Error loading JSON:", e)
