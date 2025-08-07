import requests


def test_predict_endpoint():
    url = "http://localhost:8000/predict"

    # Replace with path to a test image
    image_path = "test_images/Corn_Health (19).jpg"

    with open(image_path, "rb") as image_file:
        files = {"file": ("test_image.jpg", image_file, "image/jpeg")}
        response = requests.post(url, files=files)

    print("Status Code:", response.status_code)
    print("Response:", response.json())


if __name__ == "__main__":
    test_predict_endpoint()