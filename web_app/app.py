from pathlib import Path
from uuid import uuid4

from flask import Flask, render_template, request
from PIL import Image, UnidentifiedImageError

from web_app.inference import predict_image


# --------------------------------------------------
# Application configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

UPLOAD_FOLDER = BASE_DIR / "static" / "uploads"
UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}
MAX_FILE_SIZE = 8 * 1024 * 1024

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_SIZE
app.config["UPLOAD_FOLDER"] = str(UPLOAD_FOLDER)


# --------------------------------------------------
# Helper functions
# --------------------------------------------------

def allowed_file(filename):

    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


# --------------------------------------------------
# Home page
# --------------------------------------------------

@app.route("/", methods=["GET"])
def index():

    return render_template("index.html")


# --------------------------------------------------
# Prediction endpoint
# --------------------------------------------------

@app.route("/predict", methods=["POST"])
def predict():

    if "image" not in request.files:
        return render_template(
            "index.html",
            error="Please select an image."
        )

    file = request.files["image"]

    if not file or file.filename == "":
        return render_template(
            "index.html",
            error="No image was selected."
        )

    if not allowed_file(file.filename):
        return render_template(
            "index.html",
            error="Only JPG, JPEG and PNG images are supported."
        )

    try:
        image = Image.open(file.stream)
        image.verify()

        file.stream.seek(0)
        image = Image.open(file.stream).convert("RGB")

    except (UnidentifiedImageError, OSError, ValueError):
        return render_template(
            "index.html",
            error="The uploaded file is not a valid image."
        )

    # Generate a unique filename to avoid overwriting uploads.
    extension = file.filename.rsplit(".", 1)[1].lower()
    saved_filename = f"{uuid4().hex}.{extension}"

    upload_path = UPLOAD_FOLDER / saved_filename

    image.save(upload_path)

    try:
        results = predict_image(image)

    except Exception:
        # Remove uploaded file if prediction fails.
        upload_path.unlink(missing_ok=True)
        app.logger.exception("Prediction failed")

        return render_template(
            "index.html",
            error="Prediction failed. Please try another image."
        )

    image_url = f"/static/uploads/{saved_filename}"

    return render_template(
        "index.html",
        results=results,
        image_url=image_url
    )


# --------------------------------------------------
# Upload size error
# --------------------------------------------------

@app.errorhandler(413)
def file_too_large(error):

    return render_template(
        "index.html",
        error="Image size must not exceed 8 MB."
    ), 413


# --------------------------------------------------
# Run application
# --------------------------------------------------

if __name__ == "__main__":

    print("Starting Plant Leaf Disease Detection System...")
    print("Open http://127.0.0.1:5000 in your browser.")

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )
